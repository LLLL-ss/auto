"""Offline tests. The fake world deliberately has no clock, settings or global controls."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic.ambient import AmbientTraffic


def point(x=0., y=0., z=0.):
    return SimpleNamespace(x=x, y=y, z=z)


class Pose:
    def __init__(self, loc=None):
        self.location = loc or point()

    def get_forward_vector(self):
        return point(1.)


class Blueprint:
    def __init__(self, name, **attrs):
        self.id, self.attrs = name, attrs

    def has_attribute(self, name):
        return name in self.attrs

    def get_attribute(self, name):
        return self.attrs[name]

    def set_attribute(self, name, value):
        self.attrs[name] = value


class World:
    def __init__(self):
        self.frame = 500
        self.history = []
        self.live = {}
        self.points = [Pose(point(x)) for x in (-16, 0, 6, 18, 19, 22, 24, 25, 39, 60)]
        self.nav = itertools.cycle([point(-15., 2.), point(13., 4.), point(13., 5.), point(50., 4.)])
        self.get_random_location_from_navigation = Mock(side_effect=lambda: next(self.nav))
        self.bps = [Blueprint('vehicle.car', base_type='car', role_name=''),
                    Blueprint('vehicle.bike', base_type='bicycle'),
                    Blueprint('walker.pedestrian.1', is_invincible='true'),
                    Blueprint('controller.ai.walker')]
        self.unavailable = set()
        self.events = []

    def get_map(self):
        return self

    def get_spawn_points(self):
        return self.points

    def generate_waypoints(self, spacing):
        return []

    def get_waypoint(self, loc, project_to_road):
        assert not project_to_road
        return None if loc.x == 18 else SimpleNamespace(is_junction=loc.x == 19)

    def get_blueprint_library(self):
        return self

    def filter(self, pattern):
        return [bp for bp in self.bps if bp.id.startswith(pattern.rstrip('*'))]

    def find(self, name):
        return next(bp for bp in self.bps if bp.id == name)

    def try_spawn_actor(self, bp, pose, attach_to=None):
        if pose.location.x == 22 or bp.id in self.unavailable:
            return None
        aid = 100 + len(self.history)
        actor = Mock(id=aid, type_id=bp.id, is_alive=True, parent_actor=attach_to)
        actor.get_transform.return_value = pose
        actor.get_velocity.return_value = point()
        actor.destroy.side_effect = lambda: self._destroy(aid)
        actor.stop.side_effect = lambda: self.events.append(('stop', aid))
        self.live[aid] = actor
        self.history.append(actor)
        return actor

    def _destroy(self, aid):
        self.events.append(('destroy', aid))
        self.live.pop(aid).is_alive = False
        return True

    def wait_for_tick(self, seconds):
        assert 0 < seconds < 10
        self.frame += 1

    def get_snapshot(self):
        return SimpleNamespace(frame=self.frame, find=self.live.get,
                               timestamp=SimpleNamespace(elapsed_seconds=self.frame / 10.))


def scene(vehicles=1, walkers=1):
    world = World()
    client = Mock(spec=['get_trafficmanager'])
    client.get_trafficmanager.return_value = Mock(spec=['get_port', 'distance_to_leading_vehicle',
                                                       'vehicle_percentage_speed_difference', 'update_vehicle_lights'])
    client.get_trafficmanager().get_port.return_value = 8000
    client.reset_mock()
    # A read-only ego and an existing actor must never receive controls or be destroyed.
    ego = SimpleNamespace(id=4, get_transform=lambda: Pose())
    world.live[4] = ego
    world.live[7] = SimpleNamespace(id=7)
    return AmbientTraffic(client, world, ego, vehicles=vehicles, walkers=walkers, seed=42)


def test_nearby_forward_nonjunction_spawns_and_clean_shutdown():
    traffic = scene(vehicles=2, walkers=2)
    report = traffic.start()
    assert not report['warnings'] and report['frame'] == 501
    assert report['sim_s'] == 50.1
    assert report['vehicles'] == report['walkers'] == 2
    assert [a['x'] for a in report['actors']] == [24, 39, 13., 50.]
    assert [a['kind'] for a in report['actors']] == ['vehicle', 'vehicle', 'walker', 'walker']
    world = traffic.world
    tm = traffic.client.get_trafficmanager.return_value
    for vehicle in world.history[:2]:
        assert vehicle.type_id == 'vehicle.car'
        vehicle.set_autopilot.assert_called_once_with(True, 8000)
        tm.distance_to_leading_vehicle.assert_any_call(vehicle, 3.)
        tm.update_vehicle_lights.assert_any_call(vehicle, True)
    for walker, controller in zip(world.history[2::2], world.history[3::2]):
        assert controller.parent_actor is walker
        controller.start.assert_called_once_with()
        assert controller.go_to_location.call_args.args[0].x != walker.get_transform().location.x
        assert 1. <= controller.set_max_speed.call_args.args[0] <= 1.7
    assert traffic.close() == traffic.close() == []
    assert set(world.live) == {4, 7}
    assert world.events[:4] == [('stop', 103), ('destroy', 103), ('stop', 105), ('destroy', 105)]
    for actor in world.history:
        actor.destroy.assert_called_once_with()
    for vehicle in world.history[:2]:
        vehicle.set_autopilot.assert_called_with(False, 8000)


def test_measurement_is_per_frame_horizontal_independent_and_json_safe():
    traffic = scene()
    initial = traffic.start()
    world = traffic.world
    car, walker, controller = world.history
    car.get_transform.return_value = Pose(point(27., 4., -1.))
    car.get_velocity.return_value = point(3., 4., 5.)
    walker.get_transform.return_value = Pose(point(13., 5.))
    walker.get_velocity.return_value = point(0., 1.)
    assert traffic.sample() == initial
    world.frame += 1
    moved = traffic.sample()
    assert json.loads(json.dumps(moved, allow_nan=False)) == moved
    assert moved['moving_vehicles'] == moved['moving_walkers'] == 1
    assert moved['vehicle_distance_m'] == 5. and moved['walker_distance_m'] == 1.
    assert moved['actors'][0]['speed_kmh'] == 18.
    assert initial['actors'][0]['distance_m'] == initial['vehicle_distance_m'] == 0.
    moved['actors'][0]['x'] = 300.
    world.frame += 1
    car.get_transform.return_value = Pose(point(27., 7.))
    world.live.pop(walker.id)
    walker.is_alive = False
    walker.destroy.side_effect = lambda: False
    latest = traffic.sample()
    assert latest['vehicle_distance_m'] == 8. and latest['walker_distance_m'] == 1.
    assert latest['walkers'] == latest['moving_walkers'] == 0
    assert not latest['actors'][1]['alive']
    assert not traffic.close()



def test_empty_scene_and_missing_navmesh_are_bounded():
    traffic = scene(vehicles=2, walkers=10)
    traffic.world.points.clear()
    traffic.world.nav = itertools.repeat(None)
    report = traffic.start()
    assert report['vehicles'] == report['walkers'] == 0
    assert report['actors'] == [] and report['warnings']
    assert traffic.world.get_random_location_from_navigation.call_count == 8
    traffic.client.get_trafficmanager.assert_not_called()
    assert not traffic.close()


def test_navigation_owner_pumps_world_even_between_sparse_recordings():
    traffic = scene(vehicles=0, walkers=1)
    initial = traffic.start()
    world = traffic.world
    def update(seconds):
        assert 0 < seconds <= 5
        world.frame += 1
        return world.get_snapshot()
    world.wait_for_tick = Mock(side_effect=update)
    snapshots = [traffic.next_snapshot() for _ in range(5)]
    assert snapshots[-1].frame == initial['frame'] + 5
    assert world.wait_for_tick.call_count == 5
    traffic.close()
    with pytest.raises(RuntimeError):
        traffic.next_snapshot()


def test_confirm_removal_uses_new_snapshots_and_ignores_unowned_actors():
    traffic = scene(vehicles=1, walkers=1)
    traffic.start()
    world = traffic.world
    stale = dict(world.live)
    fresh = {4: world.live[4], 7:world.live[7]}
    world.wait_for_tick = Mock(side_effect=[SimpleNamespace(find=pool.get) for pool in (stale, fresh)])
    assert traffic.close_and_verify() == []
    assert world.wait_for_tick.call_count == 2
    assert set(world.live) == {4, 7}


def test_despawn_confirmed_by_snapshot_is_not_a_cleanup_leak():
    traffic = scene(vehicles=1, walkers=0)
    traffic.start()
    world = traffic.world
    actor = world.live.pop(100)
    actor.destroy.side_effect = RuntimeError('actor not found')
    world.wait_for_tick = Mock(return_value=SimpleNamespace(find=world.live.get))
    assert traffic.close_and_verify() == []
    assert traffic.warnings and 'not found' in traffic.warnings[-1]


def test_persisting_actor_cannot_pass_cleanup():
    traffic = scene(vehicles=1, walkers=0)
    traffic.start()
    world = traffic.world
    stale = dict(world.live)
    world.wait_for_tick = Mock(return_value=SimpleNamespace(find=stale.get))
    assert traffic.close_and_verify() == [100]
    assert 1 <= world.wait_for_tick.call_count <= 10


def test_sidewalk_patrol_reserves_the_whole_strip_and_turns_back():
    traffic = scene(0, 2)
    traffic.api = SimpleNamespace(Location=point, LaneType=SimpleNamespace(Sidewalk='walk'),
                                  Vector3D=point, WalkerControl=SimpleNamespace)
    world = traffic.world
    world.nav = itertools.cycle([point(14., 4.), point(17., 4.3), point(42., 7.)])

    def sidewalk(loc, project, lane_type):
        assert not project and lane_type == 'walk'
        if loc.x < 10 or loc.x > 46:
            return None
        return SimpleNamespace(is_junction=False, lane_width=3., road_id=1, lane_id=3,
                               transform=Pose(loc))

    world.get_waypoint = sidewalk
    assert traffic.start()['walkers'] == 2
    walker, other = world.history
    assert walker.get_transform().location.x == 14.
    assert other.get_transform().location.y == 7.
    control = walker.apply_control.call_args.args[0]
    assert 1.15 <= control.speed <= 1.6 and control.direction.x > .99
    walker.get_transform.return_value = Pose(point(*traffic._paths[walker.id]['goal']))
    world.frame += 1
    assert traffic.sample()['walker_retargets'] == 1
    assert walker.apply_control.call_args.args[0].direction.x < -.99
    assert not traffic.close()


def test_map_without_markers_falls_back_to_driving_lane_centres():
    traffic = scene(vehicles=1, walkers=0)
    world = traffic.world
    world.points.clear()
    world.generate_waypoints = lambda spacing: [SimpleNamespace(is_junction=True, transform=Pose(point(32.))),
                                                 SimpleNamespace(is_junction=False, transform=Pose(point(45.)))]
    report = traffic.start()
    assert report['vehicles'] == 1
    assert report['actors'][0]['x'] == 45. and report['actors'][0]['z'] == .35
    assert not traffic.close()


def test_navigation_error_does_not_disable_other_traffic():
    traffic = scene()
    traffic.world.get_random_location_from_navigation.side_effect = RuntimeError('failed to load navigation')
    report = traffic.start()
    assert report['vehicles'] == 1 and report['walkers'] == 0
    assert 'failed to load navigation' in report['warnings'][0]
    assert not traffic.close()


def test_missing_controller_removes_unpaired_walkers_immediately():
    traffic = scene(0, 2)
    traffic.world.unavailable.add('controller.ai.walker')
    report = traffic.start()
    assert not report['walkers'] and report['warnings']
    assert set(traffic.world.live) == {4, 7}
    assert not traffic.close()


@pytest.mark.parametrize('error', [KeyboardInterrupt(), RuntimeError('TM stopped')])
def test_partial_start_cleanup_on_interrupt_or_error(error):
    traffic = scene()
    traffic.world.wait_for_tick = Mock(side_effect=error)
    with pytest.raises(type(error)):
        traffic.start()
    assert set(traffic.world.live) == {4, 7}
    assert not traffic.close()


@pytest.mark.parametrize('failure', ['snapshot', 'clock', 'nonfinite'])
def test_sample_failure_releases_resources(failure):
    traffic = scene()
    traffic.start()
    if failure == 'snapshot':
        traffic.world.get_snapshot = Mock(side_effect=TimeoutError())
    elif failure == 'clock':
        traffic.world.frame -= 1
    else:
        traffic.world.history[0].get_velocity.return_value = point(float('nan'))
        traffic.world.frame += 1
    with pytest.raises((RuntimeError, TimeoutError, ValueError)):
        traffic.sample()
    assert set(traffic.world.live) == {4, 7}


def test_transient_and_persistent_removal_failures_are_reported_and_retryable():
    traffic = scene()
    traffic.start()
    car, walker, controller = traffic.world.history
    original = car.destroy.side_effect
    car.destroy.side_effect = TimeoutError()
    controller.stop.side_effect = RuntimeError()
    assert traffic.close() == [car.id]
    assert set(traffic.world.live) == {4, 7, car.id}
    car.destroy.side_effect = original
    assert traffic.close() == []
    assert set(traffic.world.live) == {4, 7}


def test_lifecycle_guard_and_zero_requested():
    traffic = scene(0, 0)
    with pytest.raises(RuntimeError):
        traffic.sample()
    assert traffic.start()['actors'] == []
    with pytest.raises(RuntimeError):
        traffic.start()
    assert not traffic.close()
    with pytest.raises(RuntimeError):
        traffic.sample()
    with pytest.raises(ValueError):
        scene(1, -1)


def test_arriving_walkers_receive_fresh_goals_without_navmesh_polling():
    traffic = scene(0, 1)
    start = traffic.start()
    world = traffic.world
    actor, controller = world.history
    nav_calls = world.get_random_location_from_navigation.call_count
    for goal in range(1, 101):
        destination = controller.go_to_location.call_args.args[0]
        actor.get_transform.return_value = Pose(destination)
        world.frame += 350
        row = traffic.sample()
        assert row == traffic.sample()
        assert controller.go_to_location.call_count == goal + 1
        assert controller.go_to_location.call_args.args[0] != destination
        assert row['walker_retargets'] == goal
        assert row['actors'][0]['stall_retargets'] == 0
    assert row['sim_s'] - start['sim_s'] == pytest.approx(3500.)
    assert row['walker_distance_m'] >= 1800.
    assert world.get_random_location_from_navigation.call_count == nav_calls
    assert not traffic.close()


def test_stalled_walker_retries_only_after_sufficient_simulated_time():
    traffic = scene(0, 1)
    traffic.start()
    world = traffic.world
    walker, controller = world.history
    previous = controller.go_to_location.call_args.args[0]
    # A slow walk, briefly stationary, should not be interrupted.
    for _ in range(3):
        world.frame += 100
        walker.get_transform().location.x += .6
        traffic.sample()
    assert controller.go_to_location.call_count == 1
    for _ in range(149):
        world.frame += 1
        traffic.sample()
    assert controller.go_to_location.call_count == 1
    world.frame += 2
    row = traffic.sample()
    assert row['actors'][0]['stall_retargets'] == 1
    assert controller.go_to_location.call_count == 2
    assert controller.go_to_location.call_args.args[0] != previous
    assert not traffic.close()


def test_sparse_navigation_limited_retries_and_later_recovery():
    traffic = scene(0, 1)
    world = traffic.world
    world.nav = itertools.cycle([point(14., 5.), point(44., 5.)])
    traffic.start()
    walker, controller = world.history
    nav = world.get_random_location_from_navigation
    nav.reset_mock()
    world.nav = itertools.repeat(None)
    for _ in range(295):
        world.frame += 1
        traffic.sample()
    assert controller.go_to_location.call_count == 1
    assert 0 < nav.call_count <= 4
    world.nav = itertools.repeat(point(-27., 4.))
    world.frame += 10
    assert traffic.sample()['walker_retargets'] == 1
    assert controller.go_to_location.call_count == 2
    assert controller.go_to_location.call_args.args[0].x == -27.
    assert not traffic.close()


def test_failed_renewal_is_rate_limited_and_does_not_drop_other_actors():
    traffic = scene()
    traffic.start()
    world = traffic.world
    car, walker, controller = world.history
    walker.get_transform.return_value = Pose(controller.go_to_location.call_args.args[0])
    controller.go_to_location.side_effect = RuntimeError('busy')
    world.frame += 350
    report = traffic.sample()
    assert report['vehicles'] == report['walkers'] == 1
    assert len(report['warnings']) == 1 and report['walker_retargets'] == 0
    for _ in range(120):
        world.frame += 1
        traffic.sample()
    assert controller.go_to_location.call_count == 2
    controller.go_to_location.side_effect = None
    world.frame += 40
    assert traffic.sample()['walker_retargets'] == 1
    assert not traffic.close()


def test_same_frame_and_paused_clock_do_not_repeat_new_goals():
    traffic = scene(0, 2)
    traffic.start()
    world = traffic.world
    for walker, controller in zip(world.history[::2], world.history[1::2]):
        walker.get_transform.return_value = Pose(controller.go_to_location.call_args.args[0])
    world.frame += 360
    snapshot = world.get_snapshot()
    world.get_snapshot = lambda: snapshot
    for _ in range(30):
        snapshot.frame += 1
        assert traffic.sample()['walker_retargets'] == 1
    snapshot.timestamp.elapsed_seconds += .6
    snapshot.frame += 1
    assert traffic.sample()['walker_retargets'] == 2
    assert not traffic.close()


def test_many_stationary_walkers_all_get_a_turn_before_any_gets_a_second_one():
    traffic = scene(0, 40)
    world = traffic.world
    world.nav = itertools.cycle([point(10. + 3. * x, 4. + 3. * y) for x in range(15) for y in range(5)])
    assert traffic.start()['walkers'] == 40
    world.frame += 151
    for _ in range(40):
        report = traffic.sample()
        world.frame += 5
    assert report['walker_retargets'] == 40
    assert all(row['stall_retargets'] == 1 for row in report['actors'])
    assert not traffic.close()
