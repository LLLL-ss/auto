"""Offline stop-line regression for the Town10HD_Opt road 675 → 2 approach."""
import io
import struct
import threading
import time
from types import SimpleNamespace as NS

import pytest

from vserver.carla_adapter import CarlaSerialDevice, ProtocolState, _FrameHub
from vserver.carla_obstacles import LaneSignals


def point(road, s, x, y=0., lane=-1, *, junction=False, section=0, yaw=0.):
    return NS(road_id=road, lane_id=lane, section_id=section, s=s, is_junction=junction,
              transform=NS(location=NS(x=x, y=y, z=0.), rotation=NS(yaw=yaw)))


def lamp(stop, color='Red', actor=13):
    return NS(id=actor, get_stop_waypoints=lambda: [stop], get_state=lambda: color)


def scene(*lights):
    world = NS(get_actors=lambda: NS(filter=lambda kind: lights))
    vehicle = NS(bounding_box=NS(location=NS(x=-.006293), extent=NS(x=2.446191)),
                 get_traffic_light=lambda: None)
    return LaneSignals(world, vehicle)


def plan(*points):
    return [(p, None) for p in points]


@pytest.fixture
def crossing():
    # The car is still in junction 675. Its next planned sample is on road 2.
    # At 5 m/s there is insufficient stopping room (3.999 m) to keep driving.
    lane = point(675, 28.049, 28.049, junction=True)
    own = lamp(point(2, 4.817472, 34.487472))
    queue = [(point(2, x - 29.67, x), NS(name='LANEFOLLOW')) for x in range(33, 65)]
    planner = NS(get_plan=lambda: queue, get_incoming_waypoint_and_direction=lambda steps: queue[steps])
    device = object.__new__(CarlaSerialDevice)
    device._lane_signals = scene(own)
    device.vehicle = device._lane_signals.vehicle
    device.vehicle.get_velocity = lambda: NS(x=5., y=0., z=0.)
    device.vehicle.get_location = lambda: lane.transform.location
    device.map = NS(get_waypoint=lambda location, project_to_road: lane)
    device._agent = NS(get_local_planner=lambda: planner, set_target_speed=lambda speed: None,
                       run_step=lambda: NS(throttle=.25, brake=0., steer=0.), _last_traffic_light=None)
    device.state = ProtocolState(gear='D', throttle=150, brake=0)
    device._target_speed = 0.
    device._route_error = ''
    device._route_block = 'none'
    device._route = NS(history=[])
    return device, own


@pytest.mark.parametrize('color', ['Red', 'Yellow'])
def test_offline_navigation_brakes_before_the_road_id_changes_and_releases_on_green(crossing, color):
    device, own = crossing
    own.get_state = lambda: color
    control = device._navigation_control()
    assert control.throttle == 0. and control.brake >= .6 and device._route_block == color.lower()
    assert device._signal_debug['gap_m'] == pytest.approx(3.998574)
    own.get_state = lambda: 'Green'
    control = device._navigation_control()
    assert control.throttle > 0. and control.brake == 0. and device._route_block == 'none'


def test_offline_lamp_annotation_reports_the_stop_distance_while_still_in_junction(crossing):
    device, _ = crossing
    lane = device.map.get_waypoint(device.vehicle.get_location(), project_to_road=False)
    signal = device._lane_signals.read(lane, device._agent.get_local_planner().get_plan())
    annotated = LaneSignals.annotate(b'\xff\xd8\xff\xd9', signal)
    assert b'CARLA-LAMP-2' + struct.pack('>BH', 1, 400) in annotated


@pytest.fixture(params=[True, False], ids=['route-preview', 'camera-only'])
def camera_crossing(crossing, request):
    device, own = crossing
    device.route_enabled, device.local_lane = request.param, not request.param
    device.state.vision_tl14 = True

    def unexpected(*args, **kwargs):
        pytest.fail('The camera stream and actuator must not query the simulator route or signals')

    device.map.get_waypoint = unexpected
    device._agent.run_step = unexpected
    device._lane_signals.read = unexpected
    device._parked_cars = NS(annotate=unexpected)
    device.vehicle.get_traffic_light = lambda: own
    return device, own


def test_camera_publishes_untagged_pixels_despite_upcoming_stop(camera_crossing):
    from PIL import Image, JpegImagePlugin

    device, _ = camera_crossing
    device.image_module = Image
    device._frames = _FrameHub()
    device.capture_dir = None
    device._on_image(NS(width=4, height=4, raw_data=bytes(64)))
    jpeg = device._frames.jpeg
    assert b'CARLA-' not in jpeg
    with Image.open(io.BytesIO(jpeg)) as frame:
        assert frame.size == (4, 4) and JpegImagePlugin.get_sampling(frame) == 0
        frame.load()


@pytest.mark.parametrize('brake, throttle', [(200, 0.), (0, .40)])
def test_only_client_commands_set_brake_and_throttle_across_lamp_changes(camera_crossing, brake, throttle):
    device, own = camera_crossing
    device.state.brake, device.state.throttle = brake, 200
    device.vehicle.get_velocity = lambda: NS(x=0., y=0., z=0.)
    device._telemetry_path = None
    device._lock = threading.RLock()
    device.health_error = lambda: ''
    device._last_activity, device.watchdog_s = time.monotonic(), 10.
    device.carla = NS(VehicleControl=NS)
    applied = []
    device.vehicle.apply_control = applied.append
    for color in ('Red', 'Yellow', 'Green'):
        own.get_state = lambda color=color: color
        device._stop = NS(wait=lambda timeout, steps=iter([False, True]): next(steps))
        device._control_loop()
        assert device._route_block == 'none'
        assert device._last_control['brake'] == pytest.approx(brake / 254)
        assert applied[-1].brake == pytest.approx(brake / 254)
        assert applied[-1].throttle == pytest.approx(throttle)
    assert len(applied) == 3


@pytest.mark.parametrize(('s', 'start', 'gap'), [
    (15.854, 20, 16.193574), (28.049, 33, 3.998574), (29.65, 35, 2.397574),
])
def test_town10_junction_sees_next_stop_even_when_planner_purged_the_first_five_metres(s, start, gap):
    # Road 675 ends at 29.67 m, then road 2's own stop is at 4.817472 m.
    # Bumper offset is 2.439898 m. The adjacent lane has an earlier green.
    lane = point(675, s, s, junction=True)
    own = lamp(point(2, 4.817472, 34.487472))
    signals = scene(lamp(point(2, 3., 32.67, lane=-2), 'Green', 14), own)
    route = plan(*(point(675, x, x, junction=True) if x < 29.67 else point(2, x - 29.67, x)
                   for x in range(start, 40)))
    assert signals.read(lane) == ('none', 0.)
    assert signals.read(lane, route) == ('red', pytest.approx(gap), 13)
    own.get_state = lambda: 'Green'
    assert signals.read(lane, route) == ('green', pytest.approx(gap), 13)


def test_route_distance_follows_turn_and_decreasing_positive_lane_station():
    lane = point(1, 0., 0.)
    route = plan(point(1, 2., 2.), point(1, 4., 4.), point(7, 20., 4., 1., 1, yaw=90.),
                 point(7, 18., 4., 3., 1, yaw=90.), point(7, 16., 4., 5., 1, yaw=90.))
    signals = scene(lamp(point(7, 17.5, 4., 3.5, 1), 'Yellow'))
    assert signals.read(lane, route) == ('yellow', pytest.approx(5.060102), 13)


@pytest.mark.parametrize('route', [
    plan(point(2, 0., 15.), point(2, 1., 16.)),  # stale plan
    plan(point(1, 2., 2.), point(2, 0., 7.), point(2, 1., 8.)),  # gap mid-route
    plan(point(2, 0., 4., lane=-2), point(2, 1., 5., lane=-2)),
    plan(point(2, 0., 4., section=1), point(2, 1., 5., section=1)),
    plan(point(2, 0., 4.), point(3, 0., 5.)),  # leaves before stop
    plan(point(2, 2., 4.), point(2, 1., 5.)),  # driving the wrong way
    plan(point(2, 0., 4., 3.5), point(2, 1., 5., 3.5)),  # adjacent queue
])
def test_only_a_continuous_forward_route_crossing_the_exact_lane_stop_counts(route):
    assert scene(lamp(point(2, .5, 4.5))).read(point(1, 0., 0.), route) == ('none', 0.)


def test_immediate_trigger_still_stops_before_distant_green():
    green = lamp(point(2, .5, 4.5), 'Green')
    signals = scene(green)
    signals.vehicle.is_at_traffic_light = lambda: True
    signals.vehicle.get_traffic_light = lambda: lamp(point(1, 1., 1.), 'Red', 55)
    assert signals.read(point(1, 0., 0.), plan(point(2, 0., 4.), point(2, 1., 5.))) == ('red', 0.)


def test_explicit_false_snapshot_skips_actor_lookup_but_still_previews_upcoming_stop():
    signals = scene(lamp(point(2, .5, 4.5)))
    signals.vehicle.is_at_traffic_light = lambda: False
    signals.vehicle.get_traffic_light = lambda: pytest.fail('unnecessary actor lookup')
    lane = point(1, 0., 0.)
    assert signals.read(lane) == ('none', 0.)
    assert signals.read(lane, plan(point(2, 0., 4.), point(2, 1., 5.))) == (
        'red', pytest.approx(2.060102), 13)


def test_missing_actor_for_confirmed_trigger_never_permits_green_release():
    signals = scene(lamp(point(2, .5, 4.5), 'Green'))
    signals.vehicle.is_at_traffic_light = lambda: True
    assert signals.read(point(1, 0., 0.), plan(point(2, 0., 4.), point(2, 1., 5.))) == ('unknown', 0.)


def test_unavailable_trigger_snapshot_falls_back_to_the_actual_affected_light():
    def unavailable():
        raise RuntimeError('snapshot unavailable')

    signals = scene(lamp(point(2, .5, 4.5), 'Green'))
    signals.vehicle.is_at_traffic_light = unavailable
    signals.vehicle.get_traffic_light = lambda: lamp(point(1, 1., 1.), 'Off', 55)
    assert signals.read(point(1, 0., 0.), plan(point(2, 0., 4.), point(2, 1., 5.))) == ('unknown', 0.)


def test_a_distant_light_on_the_lane_left_behind_does_not_override_the_planned_stop():
    # LaneRoute._blend gives intermediate samples geometry only.
    blend = [NS(transform=point(1, x, x, y).transform, is_junction=False)
             for x, y in [(5., .2), (6., 1.), (7., 2.), (8., 3.)]]
    route = plan(point(1, 4., 4.), *blend,
                 point(1, 9., 9., 3.5, lane=-2), point(1, 10., 10., 3.5, lane=-2))
    lane = point(1, 0., 0.)
    old = lamp(point(1, 22., 22.), 'Green', 48)
    new = lamp(point(1, 9.5, 9.5, 3.5, lane=-2))
    state, gap, actor = scene(old, new).read(lane, route)
    assert state == 'red' and actor == 13 and 8. < gap < 8.5
    old.get_state = lambda: 'Red'
    assert scene(old).read(lane, route) == ('none', 0.)


def test_conflicting_lights_at_the_same_upcoming_stop_fail_closed():
    signals = scene(lamp(point(2, .5, 4.5)), lamp(point(2, .6, 4.6), 'Green', 99))
    assert signals.read(point(1, 0., 0.), plan(point(2, 0., 4.), point(2, 1., 5.))) == (
        'unknown', pytest.approx(2.060102), 13)


def test_a_stop_on_a_route_sample_reads_one_color_per_tick_even_when_bracketed_twice():
    upcoming = lamp(point(2, 1., 5.))
    upcoming.get_state = iter(['Red', 'Green']).__next__
    signals = scene(upcoming)
    route = plan(point(2, 0., 4.), point(2, 1., 5.), point(2, 2., 6.))
    lane = point(1, 0., 0.)
    assert signals.read(lane, route) == ('red', pytest.approx(2.560102), 13)
    assert signals.read(lane, route) == ('green', pytest.approx(2.560102), 13)


def test_the_furthest_stop_is_capped_at_64_metres_from_the_bumper():
    route = plan(point(1, 4., 4.), *(point(2, x-6., x) for x in range(6, 70, 2)))
    lane = point(1, 0., 0.)
    assert scene(lamp(point(2, 60.439898, 66.439898))).read(lane, route) == (
        'red', pytest.approx(64.), 13)
    assert scene(lamp(point(2, 60.45, 66.45))).read(lane, route) == ('none', 0.)
