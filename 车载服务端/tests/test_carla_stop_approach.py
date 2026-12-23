"""CARLA route mode. A known ego-lane stop may be approached, never overrun."""
from types import SimpleNamespace as NS

import pytest

from vserver.carla_adapter import CarlaSerialDevice, ProtocolState
from vserver.carla_obstacles import LaneSignals


def scenario(distance, speed=1., color='Red', lane_id=2):
    stop = NS(road_id=9, lane_id=lane_id, s=50.)
    lane = NS(road_id=9, section_id=0, lane_id=lane_id, is_junction=False,
              s=50. + (distance+2.5)*(1 if lane_id > 0 else -1))
    light = NS(id=91, get_stop_waypoints=lambda: [stop], get_state=lambda: color)
    world = NS(get_actors=lambda: NS(filter=lambda kind: [light]))
    device = object.__new__(CarlaSerialDevice)
    device.vehicle = NS(get_location=lambda: None, get_traffic_light=lambda: None,
                        get_velocity=lambda: NS(x=speed, y=0., z=0.),
                        bounding_box=NS(location=NS(x=.12), extent=NS(x=2.38)))
    device._lane_signals = LaneSignals(world, device.vehicle)
    device.map = NS(get_waypoint=lambda location, project_to_road: lane)
    device.state = ProtocolState(gear='D', throttle=150, brake=0)
    device._target_speed = 0.
    device._route_error = ''
    device._route = NS(history=[])
    device._route_visited_segments = set()
    queue = [(lane, NS(name='LANEFOLLOW'))]*32
    planner = NS(get_plan=lambda: queue, get_incoming_waypoint_and_direction=lambda steps: queue[steps])
    device._agent = NS(get_local_planner=lambda: planner, set_target_speed=lambda speed: None,
                       run_step=lambda: NS(throttle=.3, brake=0., steer=.1), _last_traffic_light=None)
    return device, lane, light


def neighbor_control(gap, side_gap, other_speed, lateral_speed=0., brake=0., *, speed_kmh=19.46, history=True,
                     planner_delay=0.):
    # Replay the closing speeds at frame 2762, including a scripted actor
    # whose reported velocity is zero even when its position changes.
    speed = speed_kmh / 3.6
    device, _, _ = scenario(39., speed=speed, color='Green')
    device._agent.run_step = lambda: NS(throttle=.75, brake=brake, steer=0.)
    def vertices(tf):
        return [NS(x=tf.location.x+x, y=tf.location.y+y, z=z)
                for x in (-2.45, 2.45) for y in (-.92, .92) for z in (0., 1.5)]
    box = NS(get_world_vertices=vertices)
    device._ego_shape = NS(id=1, bounding_box=box)
    device._shapes = (NS(id=2, bounding_box=box, car=True),)
    def snapshot(t):
        def actor(x, y):
            return NS(get_transform=lambda: NS(location=NS(x=x, y=y, z=0.), rotation=NS(yaw=0.)),
                      get_velocity=lambda: NS(x=0., y=0., z=0.))
        actors = {1: actor(t*speed, 0.), 2: actor(4.9+gap+t*other_speed, 1.84+side_gap+t*lateral_speed)}
        return NS(timestamp=NS(elapsed_seconds=10.+t), find=actors.get)
    device._scene_history = [snapshot(-.20), snapshot(0.)] if history else [snapshot(0.)]
    if planner_delay:
        live = [snapshot(0.)]
        device.world = NS(get_snapshot=lambda: live[0])

        def delayed_plan():
            # The on_tick queue is behind the live snapshot when planning returns.
            live[0] = snapshot(planner_delay)
            return NS(throttle=.75, brake=brake, steer=0.)

        device._agent.run_step = delayed_plan
    return device._navigation_control()


@pytest.mark.parametrize('history', [True, False])
def test_town01_stationary_lead_still_limits_acceleration_during_tick_gaps(history):
    # Replay Town01 before a delayed control update, then at the last 11.4 m.
    approaching = neighbor_control(15., -1.84, 0., speed_kmh=20.7, history=history)
    assert approaching.throttle == 0. and approaching.brake > 0.
    urgent = neighbor_control(11.4, -1.84, 0., speed_kmh=29.2, history=history)
    assert urgent.throttle == 0. and urgent.brake >= .85


def test_newer_world_snapshot_after_planning_can_only_strengthen_braking():
    for brake in (0., .97):
        control = neighbor_control(19., -1.84, 0., speed_kmh=32.4, brake=brake, planner_delay=.55)
        assert control.throttle == 0. and control.brake >= max(.85, brake)


def test_stationary_lead_outside_braking_horizon_does_not_block_motion():
    control = neighbor_control(25., -1.84, 0., speed_kmh=10., history=False)
    assert control.throttle > 0. and control.brake == 0.


def test_slow_adjacent_car_ahead_limits_closing_speed_before_merge():
    control = neighbor_control(3.39, 1.06, 2.)
    assert control.throttle == 0. and control.brake > 0.


def test_parallel_overtake_with_one_metre_clearance_keeps_moving():
    for gap in (-6., -2., 0., 2., 5.):
        control = neighbor_control(gap, 1., 10.)
        assert control.throttle > 0. and control.brake == 0.


def test_moving_into_lane_brakes_early_and_preserves_stronger_brake():
    for brake in (0., .97):
        control = neighbor_control(3., .85, 1., -1.4, brake)
        assert control.throttle == 0. and control.brake >= max(.6, brake)


@pytest.mark.parametrize('color', ['Red', 'Yellow'])
@pytest.mark.parametrize('lane_id', [-1, 2])
def test_braking_profile_and_frame_distance_use_front_bumper_in_both_lane_directions(color, lane_id):
    targets = []
    for gap in (20., 8., 4., 2.5, 1.5, 1., .75, 0., -.5):
        device, lane, light = scenario(gap, speed=.6, lane_id=lane_id, color=color)
        signal = device._lane_signals.read(lane)
        assert signal[0] == color.lower() and signal[1] == pytest.approx(max(0., gap))
        assert b'CARLA-LAMP-2' in LaneSignals.annotate(b'abcd', signal)
        control = device._navigation_control()
        targets.append(device._target_speed)
        if gap > .75:
            assert control.brake == 0 and device._route_block == 'none'
        else:
            assert control.throttle == 0 and control.brake >= .6 and device._route_block == color.lower()
    assert targets[0] > targets[1] > targets[2] > targets[3] > targets[4] > targets[5] > targets[6] == 0


def test_early_hard_brake_for_excess_speed_and_preserve_agent_obstacle_stop():
    fast, _, _ = scenario(6., speed=9.)
    assert fast._navigation_control().brake >= .6
    slow, _, _ = scenario(6., speed=1.)
    slow._agent.run_step = lambda: NS(throttle=0., brake=.85, steer=.2)
    control = slow._navigation_control()
    assert control.throttle == 0 and control.brake == .85 and slow._route_block == 'obstacle'


def test_unverified_trigger_only_and_unavailable_speed_cannot_release_brake():
    device, lane, lamp = scenario(6.)
    lane.lane_id = 1
    device.vehicle.get_traffic_light = lambda: lamp
    signal = device._lane_signals.read(lane)
    assert signal == ('red', 0.) and b'CARLA-LAMP-1' in LaneSignals.annotate(b'abcd', signal)
    assert device._navigation_control().brake >= .6
    device, _, _ = scenario(6., speed=float('nan'))
    assert device._navigation_control().brake >= .6


def test_route_signal_creeps_to_the_stop_line_with_a_075m_bumper_reserve():
    device, _, lamp = scenario(1., speed=.3, color='Red')
    target, stop = device._signal_speed(18., ('red', 1., lamp.id))
    assert 0. < target <= 2.7 and not stop
    assert device._signal_speed(18., ('red', .74, lamp.id)) == (0., True)


@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_final_braking_does_not_restart_the_car_before_the_same_light_turns_green(color):
    # Reproduce redCrossResumeC. At 0.88 m a brake brought the car to a
    # standstill, then a shrinking braking distance caused repeated restarts.
    device, _, lamp = scenario(.88, speed=.48)
    assert device._signal_speed(18., (color, .88, lamp.id)) == (0., True)
    device.vehicle.get_velocity = lambda: NS(x=.001, y=0., z=0.)
    for gap in (.873, .872, .871):
        assert device._signal_speed(18., (color, gap, lamp.id)) == (0., True)
    assert device._signal_speed(18., ('green', .87, lamp.id)) == (18., False)
    assert device._signal_speed(18., (color, .87, lamp.id))[0] > 0.


@pytest.mark.parametrize('missing', [None, ('none', 0.), ('unknown', .87, 91), ('red', 0.)])
def test_final_stop_survives_incomplete_lane_signal_until_a_confirmed_release(missing):
    device, _, lamp = scenario(.88, speed=.48)
    assert device._signal_speed(18., ('yellow', .88, lamp.id)) == (0., True)
    device.vehicle.get_velocity = lambda: NS(x=.001, y=0., z=0.)
    assert device._signal_speed(18., missing) == (0., True)
    assert device._signal_speed(18., ('red', .873, lamp.id)) == (0., True)
    assert device._signal_speed(18., ('green', .873, lamp.id)) == (18., False)
    assert device._signal_speed(18., None) == (18., False)


@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_final_braking_can_start_one_sample_outside_the_last_metre(color):
    device, _, lamp = scenario(1.01, speed=.8)
    assert device._signal_speed(18., (color, 1.01, lamp.id)) == (0., True)
    device.vehicle.get_velocity = lambda: NS(x=.001, y=0., z=0.)
    assert device._signal_speed(18., (color, .96, lamp.id)) == (0., True)
    assert device._signal_speed(18., (color, .96, lamp.id)) == (0., True)
    assert device._signal_speed(18., ('green', .96, lamp.id)) == (18., False)


def test_an_unmatched_green_cannot_release_the_final_latch():
    device, _, lamp = scenario(.88, speed=.48)
    assert device._signal_speed(18., ('red', .88, lamp.id)) == (0., True)
    for green in (('green', 0.), ('green', .86, lamp.id + 1)):
        assert device._signal_speed(18., green) == (0., True)
    assert device._signal_speed(18., ('green', .86, lamp.id)) == (18., False)


def test_missing_read_while_finishing_a_stop_must_not_restart_crawl():
    device, _, lamp = scenario(1.01, speed=.8)
    assert device._signal_speed(18., ('red', 1.01, lamp.id)) == (0., True)
    device.vehicle.get_velocity = lambda: NS(x=.001, y=0., z=0.)
    assert device._signal_speed(18., None) == (0., True)
    assert device._signal_speed(18., ('red', .96, lamp.id)) == (0., True)


def test_signal_debug_reports_final_control_and_absent_signal_cannot_restart_a_stopped_car():
    device, _, _ = scenario(.88, speed=.48)
    first = device._navigation_control()
    assert device._signal_debug['throttle'] == first.throttle == 0.
    assert device._signal_debug['brake'] == first.brake >= .6
    device.map.get_waypoint = lambda *args, **kwargs: None
    held = device._navigation_control()
    assert held.throttle == 0. and held.brake >= .6
    assert device._route_block == 'unknown'


def test_a_new_approach_or_an_early_speed_correction_cannot_inherit_a_stop():
    device, _, lamp = scenario(5., speed=6.)
    assert device._signal_speed(18., ('red', 5., lamp.id)) == (0., True)
    device.vehicle.get_velocity = lambda: NS(x=0., y=0., z=0.)
    assert device._signal_speed(18., ('red', 3., lamp.id))[0] > 0.
    assert device._signal_speed(18., ('red', .73, lamp.id)) == (0., True)
    assert device._signal_speed(18., ('red', .87, lamp.id + 1))[0] > 0.


def test_red_light_stop_on_a_curve_restarts_at_bounded_target_when_green():
    device, _, lamp = scenario(.5, speed=0., color='Red')
    plan = []
    for index in range(40):
        waypoint = NS(transform=NS(location=NS(x=float(index), y=0.),
                                   rotation=NS(yaw=float(index * 2))),
                      is_junction=False)
        plan.append((waypoint, NS(name='LANEFOLLOW')))
    planner = device._agent.get_local_planner()
    planner.get_plan = lambda: plan
    planner.get_incoming_waypoint_and_direction = lambda steps: plan[steps]

    stopped = device._navigation_control()
    assert device._target_speed == 0.
    assert stopped.throttle == 0. and stopped.brake >= .6

    lamp.get_state = lambda: 'Green'
    resumed = device._navigation_control()
    assert device._target_speed == 12.
    assert 0. < resumed.throttle <= .43 and resumed.brake == 0.


def test_route_signal_hard_brakes_when_speed_exceeds_the_remaining_braking_room():
    device, _, lamp = scenario(4., speed=6., color='Yellow')
    assert device._signal_speed(18., ('yellow', 4., lamp.id)) == (0., True)
    slow, _, slow_lamp = scenario(4., speed=.3, color='Yellow')
    target, stop = slow._signal_speed(18., ('yellow', 4., slow_lamp.id))
    assert target > .3 * 3.6 and not stop


def test_unknown_signal_color_fails_closed_and_green_releases_only_signal_latch():
    device, _, lamp = scenario(8., speed=.3, color='Red')
    assert device._signal_speed(18., ('unknown', 8., lamp.id)) == (0., True)
    device._agent._last_traffic_light = NS(id=lamp.id, state='Red')
    assert device._signal_speed(18., ('green', 0., lamp.id)) == (18., False)
    assert device._agent._last_traffic_light is None
    other = NS(id=lamp.id + 1, state='Red')
    device._agent._last_traffic_light = other
    device._signal_speed(18., ('green', 1., lamp.id))
    assert device._agent._last_traffic_light is other
    device._signal_speed(18., ('green', 1.))
    assert device._agent._last_traffic_light is other


def test_lane_lamp_selection_prefers_nearest_current_lane_not_adjacent_lane():
    near = NS(id=92, get_stop_waypoints=lambda: [NS(road_id=9, lane_id=1, s=49.)],
              get_state=lambda: 'Red')
    own_near = NS(id=93, get_stop_waypoints=lambda: [NS(road_id=9, lane_id=2, s=49.)],
                  get_state=lambda: 'Red')
    own_far = NS(id=94, get_stop_waypoints=lambda: [NS(road_id=9, lane_id=2, s=40.)],
                 get_state=lambda: 'Green')
    world = NS(get_actors=lambda: NS(filter=lambda kind: [near, own_far, own_near]))
    vehicle = NS(bounding_box=NS(location=NS(x=0.), extent=NS(x=2.5)), get_traffic_light=lambda: None)
    signals = LaneSignals(world, vehicle)
    state, gap, actor_id = signals.read(NS(road_id=9, lane_id=2, s=53., is_junction=False))
    assert (state, gap, actor_id) == ('red', 1.5, 93)


@pytest.mark.parametrize('color', ['Red', 'Yellow'])
@pytest.mark.parametrize('gap', [39., 64.])
def test_distant_lane_light_allows_approach_without_hard_braking(color, gap):
    device, lane, lamp = scenario(gap, speed=0.3, color=color)
    assert device._lane_signals.read(lane) == (color.lower(), pytest.approx(gap), lamp.id)
    device._agent.run_step = lambda: NS(throttle=.3, brake=0., steer=0.)
    control = device._navigation_control()
    assert control.brake == 0 and control.throttle > 0 and device._target_speed > 0
    assert device._route_block == 'none' and device._agent.approach_light_id == lamp.id


def test_lane_without_signal_keeps_route_speed_and_does_not_clear_another_light():
    device, lane, lamp = scenario(8.)
    lane.lane_id = 1
    signal = device._lane_signals.read(lane)
    assert signal == ('none', 0.)
    device._agent._last_traffic_light = lamp
    device._agent.run_step = lambda: NS(throttle=.3, brake=0., steer=0.)
    control = device._navigation_control()
    assert control.brake == 0 and control.throttle > 0 and device._target_speed > 0
    assert device._agent._last_traffic_light is lamp and device._agent.approach_light_id is None


def test_conflicting_lamps_on_same_near_stop_fail_closed():
    device, lane, light = scenario(5., speed=.5)
    conflicting = NS(id=92, get_stop_waypoints=lambda: [NS(road_id=lane.road_id, lane_id=lane.lane_id,
                                                          s=50.)], get_state=lambda: 'Green')
    world = NS(get_actors=lambda: NS(filter=lambda kind: [conflicting, light]))
    state, gap, actor_id = LaneSignals(world, device.vehicle).read(lane)
    assert (state, gap, actor_id) == ('unknown', 5.0, 92)


def test_unknown_lane_light_state_fails_closed_in_lane_signal_reader():
    device, lane, lamp = scenario(8.)
    lamp.get_state = lambda: 'Flashing'
    signal = device._lane_signals.read(lane)
    assert signal == ('unknown', 8., lamp.id)
    assert b'CARLA-LAMP-2' in LaneSignals.annotate(b'abcd', signal)
    control = device._navigation_control()
    assert control.throttle == 0 and control.brake >= .6 and device._route_block == 'unknown'
