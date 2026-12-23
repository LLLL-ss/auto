"""Acceptance tests for measured motion and isolated traffic runs."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def record(i):
    return dict(wall=i*.2, frame=100+i, sim_s=i*.2, vehicles=1, walkers=1, warnings=[], actors=[
        dict(id=2, kind='vehicle', alive=True, speed_mps=6., distance_m=i*1.2,
             x=12+i*1.2, y=0., z=.4, box=[100, 185, 210, 264]),
        dict(id=3, kind='walker', alive=True, speed_mps=1.5,
             distance_m=i*.3, x=16., y=-3.+i*.3, z=.9, box=[300, 175, 332, 264])])


def detection(i):
    return dict(wall=i*.2+.15, latency_ms=140, render_ms=10, gui_ms=0, frame=i,
                obstacles=[dict(cls='car', box=[102, 182, 200, 265], detection_source='detector', score=.8),
                           dict(cls='person', box=[305, 178, 326, 261], detection_source='detector', score=.9)])


def test_default_density_reaches_observer(tmp_path):
    from traffic.dynamic_run import DynamicScenario
    cmd = DynamicScenario('ambient').command(tmp_path)
    assert cmd[cmd.index('--vehicles') + 1] == '16'
    assert cmd[cmd.index('--walkers') + 1] == '24'


def test_activity_needs_displacement_and_camera_support():
    from traffic.dynamic_run import ambient_metrics
    report, problems = ambient_metrics([record(i) for i in range(24)], [detection(i) for i in range(24)], 1, 1)
    assert not problems
    assert report['vehicles_moved'] == report['walkers_moved'] == 1
    assert report['detected_vehicles'] == report['detected_walkers'] == 1
    assert report['vehicle_distance_m'] == 27.6
    assert report['walker_distance_m'] == 6.9


@pytest.mark.parametrize('fault', ['stationary', 'no_image', 'wrong_class', 'departed', 'wrong_time',
                                   'missing', 'no_car', 'regression', 'flow', 'teleport', 'frozen'])
def test_no_credit_for_false_traffic_evidence(fault):
    from traffic.dynamic_run import ambient_metrics
    rows, frames = [record(i) for i in range(24)], [detection(i) for i in range(24)]
    if fault == 'missing':
        rows = []
    for i, (row, frame) in enumerate(zip(rows, frames)):
        car, walker = row['actors']
        if fault == 'stationary':
            walker.update(y=2.)
        if fault == 'no_image':
            car.update(box=None)
        if fault == 'wrong_class':
            frame['obstacles'][0]['cls'] = 'person'
        if fault == 'departed':
            walker.update(alive=False)
        if fault == 'wrong_time':
            frame.update(wall=100+i)
        if fault == 'no_car':
            row['actors'].pop(0)
        if fault == 'regression' and i == 9:
            row['frame'] = 98
        if fault == 'flow':
            frame['obstacles'][1]['detection_source'] = 'optical_flow'
        if fault == 'teleport' and i == 12:
            walker.update(y=70.)
        if fault == 'frozen':
            row['sim_s'] = 1.
    assert ambient_metrics(rows, frames, 1, 1)[1]


def test_validate_lane_rejects_route_data_and_stale_state():
    from traffic.dynamic_run import lane_checks
    sta = 'STA G=D CARLA=1 LANE=1 NAV=0 SER=SIM CTRL=NET UPPER=1 HIT=0 BLOCK=none FRAME=24 V=5.1'
    frame = dict(source='steering_wheel_corridor', mode='cruise', playing=True, received_age_ms=82.)
    active = [dict(last_reply=sta)]
    assert lane_checks(active, [frame]) == []
    for append in (' NAV=1', ' HD=0', ' LAT=0', ' GUIDE=1', ' FRAME=25'):
        assert lane_checks([dict(last_reply=sta+append)], [frame])
    assert lane_checks(active, [{**frame, 'source':'route'}])
    assert lane_checks(active, [{**frame, 'received_age_ms':700.}])
    assert lane_checks([], [frame]) and lane_checks(active, [])


@pytest.mark.parametrize('phase,travel,speed,want', [
    ('waiting', 36., 5., 'overrun'), ('moving', 30., 11., None),
    ('clear', 35., .0, None), ('clear', 35., 8., 'resumed'), ('clear', 15., 10., None),
])
def test_scenario_cannot_succeed_by_driving_through_fixture(phase, travel, speed, want):
    from traffic.dynamic_run import decision
    sample = dict(phase=phase, ego_travel_m=travel)
    assert decision('crossing', sample, speed) == want


@pytest.mark.parametrize('kind,cli', [('moving_lead','interaction.py'), ('crossing','interaction.py'),
                                      ('ambient','observe.py')])
def test_fixture_cli_writes_under_this_run(tmp_path, kind, cli):
    from traffic.dynamic_run import DynamicScenario
    case = DynamicScenario(kind, 7, 9, 113)
    assert case.spawn == 152
    command = list(map(str, case.command(tmp_path)))
    assert str(tmp_path) in command and command[0].endswith('python.exe') and command[3].endswith(cli)
    if kind == 'ambient':
        assert command[command.index('--walkers')+1] == '9'
        assert command[command.index('--vehicles')+1] == '7'
    else:
        assert command[command.index('--case')+1] == kind


def test_batch_preflight_rejects_duplicate_or_unsafe_ids():
    from traffic.dynamic_run import parse_runs
    assert parse_runs(['foo=moving_lead','demo=crossing']) == [('foo','moving_lead'), ('demo','crossing')]
    for args in (['bad'],['../x=ambient'],['one=invalid'],['a=ambient','A=crossing'], ['=crossing']):
        with pytest.raises(ValueError):
            parse_runs(args)
