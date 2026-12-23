"""Offline counterexamples for camera-only interaction evidence."""
from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic.scoring import score_interaction


CASES = ('moving_lead', 'crossing')


def recording(case):
    """10 Hz synthetic traces with a brake at 7.0 s and a stop at 7.4 s."""
    lead = case == 'moving_lead'
    samples, frames, telemetry = [], [], []
    for n in range(181):
        t = n / 10.
        ego = min(t, 7.) * 2.5 + min(.4, max(0., t - 7.)) * 1.25 + max(0., t - 12.) * 2.5
        speed = 9. if t < 7. or t >= 12. else max(0., 9. - (t - 7.) * 22.5)
        if lead:
            phase = ('waiting' if n < 10 else 'moving' if n < 50 else 'braking' if n < 54
                     else 'stopped' if n < 115 else 'departing' if n < 145 else 'clear')
            offset = 0.
            travel = min(8., max(0., t - 1.) * 2.) + max(0., t - 11.5) * 5.
            forward = 19. + travel
            actor_speed = 7.2 if 10 <= n <= 50 else 18. if n >= 116 else 0.
            gap = forward - ego - 4.8
        else:
            phase = 'waiting' if n < 43 else 'crossing' if n < 101 else 'clear'
            travel = min(5.51, max(0., t - 4.3) * .95)
            offset = -2.85 + travel
            forward = 26.
            actor_speed = 3.42 if phase == 'crossing' else 0.
            gap = forward - ego - 2.7
        sample = dict(wall=t, sim_s=t, frame=1000+n, ego_id=3, actor_id=4, actor_travel_m=travel,
                      ego_travel_m=ego, speed_kmh=speed, actor_speed_kmh=actor_speed,
                      actor_type='vehicle.lincoln.mkz_2020' if lead else 'walker.pedestrian.0001',
                      gap_m=gap, lateral_m=offset, cross_offset_m=offset, actor_x_m=forward, actor_y_m=offset,
                      actor_box=[290, 200, 340, 280] if gap > 0 else None, case=case, phase=phase)
        if lead:
            sample.update(actor_brake=1. if phase in ('waiting', 'braking', 'stopped') else 0.)
        samples.append(sample)
        # Keep telemetry as strings to exercise the same boundary as DictReader.
        telemetry.append(dict(wall_time=str(t), frame=str(1000+n), speed_kmh=str(speed),
                              x_m=str(ego), y_m='0.', collision_count='0', brake='.78' if 70 <= n < 119 else '0.'))
        if n % 2:
            obstacle = dict(cls='car' if lead else 'person', detection_source='detector', score=.82,
                            detector_box=[291., 201., 339., 279.], track_id=12, distance_forward_m=5.)
            braking = 69 <= n < 119
            frames.append(dict(wall=t, frame=n, engaged=True, playing=True, latency_ms=80., render_ms=20., gui_ms=0.,
                               source='steering_wheel_corridor', mode='hold' if braking else 'cruise',
                               state='WAIT' if braking else 'CRUISE', lane={'valid': True},
                               obstacles=[obstacle] if braking else [], blocker_index=0 if braking else None,
                               blocker_distance_m=5. if braking else None, blocker_kind='ahead' if braking else '',
                               reason=f"正前方{'汽车' if lead else '行人'}#12约 5.0 m：停车等待" if braking else '本车道巡航'))
    return samples, frames, telemetry


@pytest.mark.parametrize('case', CASES)
def test_synchronized_braking_hold_and_restart(case):
    records = recording(case)
    metrics, problems = score_interaction(case, *map(iter, records))
    assert problems == []
    assert metrics['minimum_gap_m'] == pytest.approx(4.2 if case == 'moving_lead' else 5.3)
    assert metrics['braking']['fixture_frame'] == 1068
    assert metrics['braking']['gui_frame'] == 69
    assert metrics['braking']['brake_frame'] == 1070
    assert metrics['braking']['box_iou'] > .9
    assert metrics['resume_s'] > 0. and metrics['resume_distance_m'] >= 10.
    assert metrics['hold_s'] >= 2.
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize('case', CASES)
def test_unique_tracked_advisory_requires_exact_id(case):
    samples, frames, rows = recording(case)
    name = '汽车' if case == 'moving_lead' else '行人'
    for frame in frames:
        if frame['state'] == 'WAIT':
            frame.update(blocker_index=None, blocker_distance_m=None, blocker_kind='', reason=f'正前方{name}#12约 5.0 m：停车等待')
    assert not score_interaction(case, samples, frames, rows)[1]
    for frame in frames:
        frame['reason'] = f'正前方{name}#123约 5.0 m：停车等待'
    assert score_interaction(case, samples, frames, rows)[1]


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('failure', [
    'wrong class', 'overlap', 'stale', 'other blocker', 'missing brake onset', 'collision', 'fake stop',
    'ego creeping', 'unsafe gap', 'wrong source', 'no detection', 'stationary actor', 'failed restart',
    'no camera restart', 'late brake', 'no phase', 'no target', 'id change', 'wrong case', 'missing telemetry',
    'no fixture', 'no GUI', 'time reversal', 'dropped data', 'nan speed', 'no projection', 'no score',
])
def test_incomplete_or_unsafe_interaction_cannot_pass(case, failure):
    samples, frames, rows = recording(case)
    trigger = next(r for r in frames if r['frame'] == 69)
    detector = trigger['obstacles'][0]
    if failure == 'wrong class':
        detector['cls'] = 'bus'
    elif failure == 'overlap':
        detector['detector_box'] = [90, 20, 120, 110]
    elif failure == 'stale':
        trigger['latency_ms'] = 800.
    elif failure == 'other blocker':
        trigger['blocker_index'] = 1
    elif failure == 'missing brake onset':
        for r in rows:
            r['brake'] = '.78'
    elif failure == 'collision':
        rows[-1]['collision_count'] = '1'
    elif failure == 'fake stop':
        for r in rows:
            r['speed_kmh'] = '1.'
    elif failure == 'ego creeping':
        rows[83]['x_m'] = '18.4'
    elif failure == 'unsafe gap':
        samples[77]['gap_m'] = .4
    elif failure == 'wrong source':
        trigger['source'] = 'map'
    elif failure == 'no detection':
        detector['detection_source'] = 'tracker'
    elif failure == 'stationary actor':
        for s in samples:
            s['actor_x_m'], s['actor_y_m'] = 0., 0.
    elif failure == 'failed restart':
        for r in rows[118:]:
            r['speed_kmh'] = '0.'
    elif failure == 'no camera restart':
        del frames[59:]
    elif failure == 'late brake':
        for r in rows[70:]:
            r['brake'] = '0.'
    elif failure == 'no phase':
        del samples[140:]
    elif failure == 'no target':
        trigger['obstacles'] = []
    elif failure == 'id change':
        samples[-1]['actor_id'] = 51
    elif failure == 'wrong case':
        samples[-1]['case'] = 'static'
    elif failure == 'missing telemetry':
        rows.clear()
    elif failure == 'no fixture':
        samples.clear()
    elif failure == 'no GUI':
        frames.clear()
    elif failure == 'time reversal':
        samples[16]['wall'] = .3
    elif failure == 'dropped data':
        del samples[73:84]
    elif failure == 'nan speed':
        samples[95]['speed_kmh'] = float('nan')
    elif failure == 'no projection':
        samples[68]['actor_box'] = None
    elif failure == 'no score':
        detector['score'] = 0.
    metrics, problems = score_interaction(case, samples, frames, rows)
    assert problems, (failure, metrics)
    json.dumps(metrics, allow_nan=False)


def test_walker_does_not_cross_even_if_the_phase_says_clear():
    samples, frames, rows = recording('crossing')
    for s in samples:
        s.update(cross_offset_m=-.5, lateral_m=-.5)
    assert score_interaction('crossing', samples, frames, rows)[1]


def test_lead_cannot_start_before_a_full_hold():
    samples, frames, rows = recording('moving_lead')
    for r in rows[91:99]:
        r['speed_kmh'] = '1.5'
    assert score_interaction('moving_lead', samples, frames, rows)[1]


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('failure, message', [
    ('teleport', 'trajectory jump'), ('other run', 'world frames'), ('frame reset', 'reversed telemetry'),
    ('replayed GUI', 'GUI frame'), ('early command', 'premature camera'), ('missing hold', 'camera decision'),
    ('late telemetry', 'incomplete'), ('fake resume', 'ego travel'), ('behind camera', 'synchronized'),
])
def test_ordered_evidence_fails_closed(case, failure, message):
    samples, frames, rows = recording(case)
    if failure == 'teleport':
        samples[65]['actor_x_m'] += 1.
    elif failure == 'other run':
        for r in rows:
            r['frame'] = str(int(r['frame']) + 9000)
    elif failure == 'frame reset':
        rows[78]['frame'] = '0'
    elif failure == 'replayed GUI':
        frames[4]['frame'] = frames[2]['frame']
    elif failure == 'early command':
        frames[42].update(mode='cruise', state='CRUISE')
    elif failure == 'missing hold':
        del frames[40:47]
    elif failure == 'late telemetry':
        del rows[:65]
    elif failure == 'fake resume':
        for r in rows[130:]:
            r['x_m'] = '18.'
    elif failure == 'behind camera':
        samples[68]['actor_box'] = [-50, 0, -20, 60]
    _, problems = score_interaction(case, samples, frames, rows)
    assert any(message in p for p in problems), problems
