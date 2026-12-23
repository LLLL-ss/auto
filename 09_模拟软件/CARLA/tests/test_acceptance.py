"""Exercise acceptance without CARLA, a GPU or a vehicle link."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_acceptance as runner
import gui_run
import lane_actor
from acceptance import gui_summary, hotspot
from lane_scenarios import LaneScenario, drive_metrics


def write_records(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def status(**changes):
    row = dict(t=1., engaged=True, usable=True, connection='online', playing=True, server_control=True,
               last_reply='STA G=D CARLA=1 LANE=1 NAV=0 HIT=0 V=7.0 FRAME=20', reply_age_s=.1)
    return {**row, **changes}


def test_camera_only_metrics_allow_missing_map_lateral_and_yaw():
    rows = [dict(wall_time=t, x_m=x, y_m=0., yaw_deg='', lateral_m='', speed_kmh=speed,
                 collision_count=0, on_road='True', is_junction='False')
            for t, x, speed in ((1., 0., 0.), (2., 3., 5.))]
    metrics = drive_metrics(rows, 1.)
    assert metrics['distance_m'] == 3.
    assert metrics['rotation_deg'] == 0.
    assert metrics['lateral_max_m'] is None


def test_reconnection_does_not_erase_disengagement(tmp_path):
    log = tmp_path / 'records.jsonl'
    write_records(log, [status(), status(t=2., connection='lost', engaged=False, usable=False),
                        status(t=3., engaged=False), status(t=4., engaged=False, last_reply='STA G=N V=0')])
    result = gui_summary(log)
    assert result['fault']['t'] == 2. and result['fault']['cause'] == 'link lost'
    assert not result['reconnected']['engaged'] and result['stopped']['gear'] == 'N'


def test_only_complete_records_are_consumed(tmp_path):
    path = tmp_path / 'records.jsonl'
    path.write_bytes(b'{"frame":1}\r\n{"fra')
    rows, offset = runner.new_records(path, 0)
    assert rows == [{'frame': 1}]
    with path.open('ab') as stream:
        stream.write(b'me":2}\r\n')
    assert runner.new_records(path, offset) == ([{'frame': 2}], path.stat().st_size)


def test_state_read_retry_does_not_repeat_vehicle_commands(monkeypatch):
    calls = []
    def read():
        if len(calls) < 2:
            raise ConnectionResetError('10054')
        return {'mode': 'CARLA'}
    monkeypatch.setattr(runner, 'read_state', read)
    assert runner.state(lambda event, **data: calls.append((event, data['attempt']))) == {'mode': 'CARLA'}
    assert calls == [('state_error', 1), ('state_error', 2)]


def test_hotspot_requires_passing_through_the_correct_lane():
    rows = [dict(road_id='8', lane_id='-2', x_m=value, y_m=140.7943, wall_time=index,
                 frame=index, speed_kmh=8.) for index, value in enumerate((0., 3., 7., 10., 14.))]
    assert hotspot(rows)['passed']
    assert not hotspot(rows[:3])['passed']
    assert not hotspot(rows[:3] + rows[1::-1])['passed']
    assert not hotspot([{**row, 'lane_id': '-1'} for row in rows])['passed']
    rows[2]['brake'] = '.78'
    result = hotspot(rows)
    assert result['traversed'] and not result['passed'] and result['brake_samples'] == 1
    assert result['first_brake_frame'] == 2
    rows[2].update(brake=0., speed_kmh=0.)
    assert not hotspot(rows)['passed']


def telemetry(distance, rotation=0.):
    return [dict(x_m=value, y_m=0., speed_kmh=speed, yaw_deg=yaw, lateral_m=.05, collision_count=0,
                 on_road='True', is_junction='False', wall_time=index)
            for index, (value, speed, yaw) in enumerate(((0., 0., 0.), (distance / 2., 8., rotation / 2.),
                                                       (distance, 0., rotation)))]


def test_turn_wraps_at_180_degrees():
    rows = telemetry(20.)
    for row, angle in zip(rows, (176., -178., -170.)):
        row['yaw_deg'] = angle
    assert drive_metrics(rows)['rotation_deg'] == 14.


def test_lead_monitor_continues_after_ten_seconds_until_minimum_distance(tmp_path, monkeypatch):
    import lane_scenarios as scenarios

    scene = LaneScenario('lead')
    scene.lead = object()
    gui = tmp_path / 'guiprobe'
    capture = tmp_path / 'rgb' / 'live-probe'
    capture.mkdir(parents=True)
    gui.mkdir()
    monkeypatch.setattr(scenarios, 'BASE', tmp_path)
    monkeypatch.setattr(scenarios, 'require_running', lambda *args: None)
    monkeypatch.setattr(scenarios, 'safe_state', lambda *args: None)
    monkeypatch.setattr(scenarios, 'check_power', lambda: True)
    monkeypatch.setattr(scene, 'close', lambda record: setattr(scene, 'lead', None))
    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda delay: None)
    monkeypatch.setattr(scenarios, 'time', clock)
    # The first position is deliberately before engagement and must not count.
    path = capture / 'telemetry.csv'
    path.write_text('wall_time,x_m,y_m,on_road\n0,-20,0,True\n', encoding='utf-8')
    observed = []
    samples = iter([(1, 0, 2), (2, 12, 0), (5, 12, 0), (8, 13, 2),
                    (12, 20, 8), (16, 28, 9), (17, 30, 9)])

    def read_sample(record):
        wall, x, speed = next(samples)
        now[0] = wall
        observed.append(x)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'{wall},{x},0,True\n')
        with (gui / 'records.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(status(wall=wall)) + '\n')
        return dict(lateral_m=0., speed_kmh=speed, brake_at=200 if speed == 0 else 0)

    monkeypatch.setattr(scenarios, 'state', read_sample)
    scene.monitor(gui, (), lambda *args, **kwargs: None)
    assert observed[-2:] == [28, 30]
    assert scene.outcome == 'resumed'


@pytest.mark.parametrize('distance,rotation,expected', [(15., -90., 'insufficient progress'),
                                                        (140., 90., 'turn incomplete'),
                                                        (140., -1., 'turn incomplete')])
def test_camera_case_rejects_early_stop_or_wrong_direction(tmp_path, distance, rotation, expected):
    scene = LaneScenario('left')
    scene.outcome = 'stationary'
    rows = telemetry(distance, rotation)
    with (tmp_path / 'telemetry.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_records(tmp_path / 'records.jsonl', [status()])
    write_records(tmp_path / 'frames.jsonl', [dict(engaged=True, source='steering_wheel_corridor', mode='cruise', state='CRUISE')])
    result = scene.evaluate(tmp_path, tmp_path)
    assert any(expected in problem for problem in result['problems'])


def test_lane_evidence_serializes_missing_measurements():
    sys.path.insert(0, str(gui_run.CLIENT))
    from ruralav.types import Advisory, Obstacle
    from ruralav.perception.local_lane import LaneEstimate
    result = SimpleNamespace(obstacles=[Obstacle(3, 'car', .8, (250, 231, 390, 330))],
                             lane_estimate=LaneEstimate(valid=True, offset_m=.1), advisory=Advisory('STOP', blocker_index=0, blocker_kind='corridor'))
    event = json.loads(json.dumps(gui_run.lane_evidence(result), allow_nan=False))
    assert event['obstacles'][0]['distance_forward_m'] is None
    assert event['obstacles'][0]['box'] == [250, 231, 390, 330]
    assert event['lane']['offset_m'] == .1 and event['blocker_index'] == 0


def test_projection_uses_mounted_camera_origin():
    vertices = [SimpleNamespace(x=11.6, y=side, z=height) for side in (-1., 1.) for height in (0., 1.35)]
    matrix = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    assert lane_actor.project_lead(matrix, vertices) == pytest.approx([293.15, 240., 346.85, 276.25], abs=.01)


@pytest.mark.parametrize('reason,success', [('停止线前停车，等待人工选向', True), ('本车道前方 car 约 3.6 m', False),
                                           ('画面不连续', False)])
def test_final_stop_requires_selection_wait(tmp_path, reason, success):
    scene = LaneScenario('straight')
    scene.outcome = 'stationary'
    rows = telemetry(62.)
    with (tmp_path / 'telemetry.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_records(tmp_path / 'records.jsonl', [status()])
    write_records(tmp_path / 'frames.jsonl', [dict(engaged=True, source='steering_wheel_corridor', mode='hold',
                                                state='WAIT', reason=value, wall=index)
                                           for index, value in enumerate(('人行横道前停车，等待人工选向', reason), 1)])
    assert bool(scene.evaluate(tmp_path, tmp_path)['problems']) != success


@pytest.mark.parametrize('gap,hold,resume,success', [(3., 3., 2., True), (.1, 3., 2., False),
                                                    (12., 3., 2., False), (3., 1., 2., False),
                                                    (3., 3., None, False)])
def test_lead_gap_hold_and_recovery(tmp_path, gap, hold, resume, success):
    metrics, problems = score_lead(tmp_path, gap, hold, resume)
    assert bool(problems) != success
    assert metrics['minimum_gap_m'] == gap and metrics['resume_s'] == resume


@pytest.mark.parametrize('changes', [dict(blocker_index=1), dict(blocker_index=None), dict(wall=3.),
                                    dict(brake=0.), dict(previous_brake=.78), dict(reason='车道超出跟踪范围'),
                                    dict(mode='cruise'), dict(detection_source='optical_flow'), dict(lateral_m=3.5)])
def test_lead_requires_braking_for_detected_fixture(tmp_path, changes):
    _, problems = score_lead(tmp_path, 3., 3., 2., **changes)
    assert problems


def test_lead_accepts_braking_after_exposure_before_inference_finishes(tmp_path):
    metrics, problems = score_lead(tmp_path, 3., 3., 2., latency_ms=325., fixture_wall=.475, brake_wall=.56)
    assert not problems
    assert metrics['lead_braking']['brake_wall'] == .56


def test_lead_rejects_braking_before_matching_exposure(tmp_path):
    _, problems = score_lead(tmp_path, 3., 3., 2., latency_ms=325., fixture_wall=.475, brake_wall=.40)
    assert problems


def score_lead(tmp_path, gap, hold, resume, brake=.78, previous_brake=0., detection_source='detector',
               lateral_m=.1, latency_ms=100., fixture_wall=.7, brake_wall=.9, **changes):
    scene = LaneScenario('lead')
    scene.outcome = 'resumed'
    write_records(tmp_path / 'lead.jsonl', [dict(wall=wall, gap_m=gap, speed_kmh=speed, frame=index,
                                               lead_box=[250, 230, 390, 330], lateral_m=lateral_m)
                                           for index, (wall, speed) in enumerate(((fixture_wall, 2.), (1., 0.), (1. + hold, 0.)))])
    frame = dict(frame=4, wall=.8, latency_ms=latency_ms, engaged=True, playing=True, source='steering_wheel_corridor',
                 mode='estop', state='STOP', reason='汽车#7 在走廊内（近区）', blocker_index=0, blocker_kind='corridor',
                 blocker_distance_m=3.9, lane=dict(valid=True),
                 obstacles=[dict(cls='car', track_id=7, in_corridor=True, score=.9, detection_source=detection_source, box=box)
                            for box in ([252, 237, 388, 328], [400, 230, 545, 330])])
    write_records(tmp_path / 'frames.jsonl', [{**frame, **changes}])
    (tmp_path / 'lead_removed.json').write_text('{"wall": 5.0}', encoding='utf-8')
    metrics, problems = {}, []
    rows = [dict(wall_time=brake_wall - .1, speed_kmh=2., brake=previous_brake),
            dict(wall_time=brake_wall, speed_kmh=1., brake=brake)]
    if resume:
        rows.append(dict(wall_time=5. + resume, speed_kmh=3., brake=0.))
    scene.evaluate_lead(tmp_path, rows, metrics, problems)
    return metrics, problems
