"""Exercise the interaction fixtures without importing the CARLA runtime or connecting."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic import interaction as traffic


def row(t, **changes):
    return {**dict(wall=t, sim_s=t, gap_m=5., speed_kmh=0., actor_speed_kmh=0.,
                   ego_travel_m=14., actor_travel_m=8.35, cross_offset_m=-2.85), **changes}


def test_moving_lead_phase_requires_actual_motion_and_both_stopped():
    state = traffic.Sequence('moving_lead')
    assert state.advance(row(0)) == 'waiting'
    assert state.advance(row(1, speed_kmh=2., ego_travel_m=0.)) == 'waiting'
    assert state.advance(row(2, speed_kmh=3., actor_travel_m=0.)) == 'moving'
    assert state.advance(row(3, speed_kmh=7., actor_travel_m=7.9)) == 'moving'
    assert state.advance(row(4, speed_kmh=9., actor_speed_kmh=7.)) == 'braking'
    assert state.advance(row(4.5, speed_kmh=10., actor_speed_kmh=.2)) == 'braking'
    assert state.advance(row(5, speed_kmh=6.)) == 'stopped'
    assert state.advance(row(5.5, gap_m=11.)) == 'stopped'
    for i in range(8):
        assert state.advance(row(6 + i / 2)) == 'stopped'
    assert state.advance(row(10, speed_kmh=.2)) == 'stopped'
    for i in range(8):
        assert state.advance(row(10.5 + i / 2)) == 'stopped'
    assert state.advance(row(14.5)) == 'departing'
    assert state.advance(row(16, actor_travel_m=17., gap_m=9.)) == 'departing'
    assert state.advance(row(17, actor_travel_m=15., gap_m=12.)) == 'departing'
    assert state.advance(row(18, actor_travel_m=17., gap_m=12.)) == 'clear'


def test_data_gap_and_slow_simulation_cannot_fake_hold():
    seq = traffic.Sequence('moving_lead', 'stopped')
    assert seq.advance(row(0)) == 'stopped'
    for i in range(16):
        assert seq.advance(row(10 + i / 2, sim_s=7 + i / 4)) == 'stopped'
    assert seq.advance(row(18, sim_s=11)) == 'departing'


@pytest.mark.parametrize('speed', [6., 8., 10., 12., 15.])
def test_crossing_timing_and_closed_loop_clearance(speed):
    seq = traffic.Sequence('crossing')
    assert seq.advance(row(0, speed_kmh=0., gap_m=10.)) == 'waiting'
    assert seq.advance(row(.1, speed_kmh=speed, gap_m=22.)) == 'waiting'
    for step in range(1, 100):
        gap = 22. - speed / 3.6 * step / 10
        if seq.advance(row(.1 + step / 10, speed_kmh=speed, gap_m=gap)) == 'crossing':
            break
    assert seq.phase == 'crossing'
    assert gap - speed / 3.6 * abs(traffic.START_OFFSET_M) / traffic.WALK_MPS > 4.5
    assert seq.advance(row(20., cross_offset_m=0.)) == 'crossing'
    assert seq.advance(row(21., cross_offset_m=2.45)) == 'crossing'
    assert seq.advance(row(22., cross_offset_m=2.7)) == 'clear'
    assert seq.advance(row(23., cross_offset_m=2.6)) == 'clear'


def test_late_crossing_does_not_start():
    assert traffic.Sequence('crossing').advance(row(1, speed_kmh=10., gap_m=7.)) == 'waiting'


def test_fixture_commands_release_brake_and_stop_before_junction():
    api = NS(WalkerControl=NS, VehicleControl=NS)
    def drive(phase, distance=12.):
        return traffic.command(api, row(1, case='moving_lead', phase=phase, actor_travel_m=distance), None)
    for phase in ['waiting', 'braking', 'stopped']:
        assert drive(phase).brake == 1.
    for phase in ['moving', 'departing', 'clear']:
        assert drive(phase).throttle > 0. and drive(phase).brake == 0.
    assert drive('clear', 41.1).brake == 1.
    for phase, speed in [('waiting', 0.), ('crossing', traffic.WALK_MPS), ('clear', 0.)]:
        cmd = traffic.command(api, row(0, case='crossing', phase=phase), 'right')
        assert cmd.direction == 'right' and cmd.speed == speed


class Point:
    def __init__(self, x, y, z=0.):
        self.x, self.y, self.z = x, y, z

    def __sub__(self, other):
        return Point(self.x - other.x, self.y - other.y, self.z - other.z)


def pose(x, y):
    return NS(location=Point(x, y), get_right_vector=lambda: Point(0., 1.), get_forward_vector=lambda: Point(1., 0.),
              get_inverse_matrix=lambda: [[1, 0, 0, -x], [0, 1, 0, -y], [0, 0, 1, 0]])


def scene(target_x=22.):
    def corners(p):
        return [Point(p.location.x + x, p.location.y + y, z) for x in (-2., 2.)
                for y in (-1., 1.) for z in (0., 1.7)]
    box = NS(get_world_vertices=corners)
    ego = NS(id=31, bounding_box=box)  # Deliberately has no apply_control or destroy method.
    actor = NS(id=52, bounding_box=box, type_id='vehicle.test', apply_control=Mock(), destroy=Mock(return_value=True))
    states = {31: NS(get_transform=lambda: pose(4., 0.), get_velocity=lambda: NS(length=lambda: 2.)),
              52: NS(get_transform=lambda: pose(target_x, 1.), get_velocity=lambda: NS(length=lambda: 1.))}
    snapshot = NS(frame=900, timestamp=NS(elapsed_seconds=4.), find=states.get)
    return snapshot, ego, actor, pose(0., 0.), pose(20., 0.)


def test_measurement_uses_real_bumper_extents_and_projection():
    sample = traffic.measurement(*scene(), 'moving_lead', 50.)
    assert sample['gap_m'] == 14. and sample['lateral_m'] == 1.
    assert sample['actor_travel_m'] == 2. and sample['ego_travel_m'] == 4.
    assert sample['actor_speed_kmh'] == 3.6 and sample['speed_kmh'] == 7.2
    assert sample['frame'] == 900 and sample['wall'] == 50. and sample['sim_s'] == 4.
    assert sample['actor_box'] == pytest.approx([320., 233.47, 357.29, 265.17], abs=.015)
    after = traffic.measurement(*scene(1.), 'crossing', 80.)
    assert after['actor_box'] is None and after['gap_m'] < 0.


@pytest.mark.parametrize('case', traffic.CASES)
@pytest.mark.parametrize('error', [False, True])
def test_recording_and_cleanup_are_scoped_to_fixture(tmp_path, monkeypatch, case, error):
    snap, ego, actor, origin, centre = scene()
    monkeypatch.setattr(traffic, 'spawn', lambda *_: (ego, origin, centre, actor))
    def get_snapshot():
        (tmp_path / 'remove_actor').touch()
        if error:
            raise RuntimeError('Test snapshot error')
        return snap
    monkeypatch.setattr(traffic, 'time', NS(monotonic=lambda: 1., time=lambda: 2., sleep=lambda delay: None))
    api = NS(WalkerControl=NS, VehicleControl=lambda **kw: NS(**{'throttle': 0., **kw}))
    args = (api, NS(get_snapshot=get_snapshot), case, tmp_path)
    if error:
        with pytest.raises(RuntimeError, match='Test snapshot error'):
            traffic.run(*args)
    else:
        traffic.run(*args)
        result = json.loads((tmp_path / 'interaction.jsonl').read_text(encoding='utf-8'))
        assert result['actor_id'] == 52 and result['ego_id'] == 31 and result['case'] == case
        assert result['phase'] == ('moving' if case == 'moving_lead' else 'waiting')
    actor.destroy.assert_called_once()
    assert json.loads((tmp_path / 'actor_removed.json').read_text(encoding='utf-8'))['actor_id'] == 52
    with pytest.raises(RuntimeError, match='Stale test marker'):
        traffic.run(*args)
