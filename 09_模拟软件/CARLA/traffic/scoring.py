"""Offline scoring of the two spawn-152 fixtures, independent of vehicle control.

The input streams are the fixture's interaction.jsonl, the engaged subset of
frames.jsonl and the original DictReader rows of telemetry.csv. Times are wall
seconds unless labelled sim_s. The actor gap is longitudinal, so a walker
already beside or behind the ego must be excluded from the conflict interval.
"""
from __future__ import annotations

from bisect import bisect_left
import math
import re


PHASES = {'moving_lead': ['waiting', 'moving', 'braking', 'stopped', 'departing', 'clear'],
          'crossing': ['waiting', 'crossing', 'clear']}
# Half a 3.50 m lane plus the approximate walker half-width. Both cars and
# walkers need at least one metre of residual bumper clearance during conflict.
WALK_CLEAR_M = 2.05
STOP_KMH = .1
MOVING_KMH = 1.


def _number(value):
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError('non-finite or boolean measurement')
    return float(value)


def _validate(case, samples, frames, telemetry):
    if case not in PHASES or not samples or not telemetry or not frames:
        raise ValueError('unknown case or empty evidence stream')
    for rows, key in ((samples, 'wall'), (frames, 'wall'), (telemetry, 'wall_time')):
        times = [_number(r[key]) for r in rows]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError('non-increasing timestamps')
    actor_id, ego_id = samples[0]['actor_id'], samples[0]['ego_id']
    kind = 'vehicle.' if case == 'moving_lead' else 'walker.pedestrian.'
    if type(actor_id) is not int or type(ego_id) is not int or actor_id == ego_id:
        raise ValueError('invalid actor identities')
    for s in samples:
        if (s['case'] != case or s['actor_id'] != actor_id or s['ego_id'] != ego_id
                or not s['actor_type'].startswith(kind) or s['phase'] not in PHASES[case]):
            raise ValueError('inconsistent actor identity, type or phase')
        for key in ('sim_s', 'frame', 'speed_kmh', 'actor_speed_kmh', 'gap_m', 'lateral_m', 'cross_offset_m',
                    'ego_travel_m', 'actor_travel_m', 'actor_x_m', 'actor_y_m'):
            _number(s[key])
        if min(s['actor_speed_kmh'], s['speed_kmh']) < 0.:
            raise ValueError('negative speed')
    for a, b in zip(samples, samples[1:]):
        if b['frame'] <= a['frame'] or b['sim_s'] <= a['sim_s']:
            raise ValueError('non-increasing CARLA fixture clock')
        # Pose changes over a simulation tick must be attainable. Use the
        # observed speeds, allowing a 15 cm margin for pose quantization.
        dt = b['sim_s'] - a['sim_s']
        step = _displacement(a, b)
        limit = max(a['actor_speed_kmh'], b['actor_speed_kmh']) / 3.6 * dt + .15
        if (step > limit or abs(b['actor_travel_m'] - a['actor_travel_m']) > step + .02
                or abs(b['cross_offset_m'] - a['cross_offset_m']) > step + .02
                or abs(b['ego_travel_m'] - a['ego_travel_m']) > max(a['speed_kmh'], b['speed_kmh']) / 3.6 * dt + .15):
            raise ValueError('implausible fixture or ego trajectory jump')
    for r in telemetry:
        if not 0. <= _number(r['brake']) <= 1. or _number(r['speed_kmh']) < 0.:
            raise ValueError('invalid brake or speed')
        for key in ('collision_count', 'frame', 'x_m', 'y_m'):
            _number(r[key])
    for frame in frames:
        if (frame['engaged'] is not True or frame['playing'] is not True
                or frame['source'] != 'steering_wheel_corridor'):
            raise ValueError('inactive camera or wrong steering source')
        _number(frame['frame'])
    if any(b['frame'] <= a['frame'] for a, b in zip(frames, frames[1:])):
        raise ValueError('repeated or out-of-order GUI frame')
    if any(int(b['frame']) < int(a['frame']) for a, b in zip(telemetry, telemetry[1:])):
        raise ValueError('reversed telemetry frame')


def _motion_consistent(samples, telemetry, start):
    """Require world frames, timestamps and measured ego travel to agree."""
    times = [s['wall'] for s in samples]
    origin = None
    for row in telemetry:
        wall = float(row['wall_time'])
        if not start <= wall <= times[-1]:
            continue
        i = bisect_left(times, wall)
        near = min(samples[max(0, i-1):i+1], key=lambda s: abs(s['wall'] - wall))
        # The adapter timestamps after reading its snapshot. Bracket it with
        # fixture frames within 300 ms to reject telemetry from a different run.
        first = max(0, bisect_left(times, wall - .30) - 1)
        last = min(len(times)-1, bisect_left(times, wall + .30))
        if not samples[first]['frame'] <= int(row['frame']) <= samples[last]['frame']:
            return False
        if origin is None:
            origin = row, near['ego_travel_m']
        delta = near['ego_travel_m'] - origin[1]
        if abs(_displacement(origin[0], row, 'x_m', 'y_m') - delta) > 1.:
            return False
    return origin is not None


def _overlap(first, second):
    """Intersection-over-union within the RGB sensor's actual field of view."""
    boxes = []
    for box in (first, second):
        if not box or len(box) != 4:
            return 0.
        x1, y1, x2, y2 = map(_number, box)
        x1, y1, x2, y2 = max(0., x1), max(0., y1), min(640., x2), min(480., y2)
        if x2 <= x1 or y2 <= y1:
            return 0.
        boxes.append((x1, y1, x2, y2))
    a, b = boxes
    shared = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return shared / (sum((x2-x1)*(y2-y1) for x1, y1, x2, y2 in boxes) - shared)


def current_blocker(frame, ob, cls):
    """Require the current camera decision, never its release countdown or a nearby target."""
    reason = frame.get('reason', '')
    if '等待解除' in reason or ob.get('observation_age_s', 0.) != 0.:
        return False
    name = '汽车' if cls == 'car' else '行人'
    track = ob.get('track_id')
    label = f"{name}#{track if track is not None else '-'}"
    kind = frame.get('blocker_kind')
    if kind == 'corridor':
        return ob.get('in_corridor') is True and reason.startswith(label + ' 在走廊内')
    if kind == 'ahead':
        return (reason.startswith('正前方' + label) and
                not reason[len('正前方' + label):][:1].isdigit())
    return False


def _trigger(frame, fixture, cls):
    """Use the blocking detection, or the exact tracked object named by the advisory."""
    reason, index = frame.get('reason', ''), frame.get('blocker_index')
    choices = frame.get('obstacles') or []
    if index is not None:
        if (type(index) is not int or not 0 <= index < len(choices)
                or not current_blocker(frame, choices[index], cls)):
            return None
        estimated = _number(frame.get('blocker_distance_m') or 0.)
    else:
        name = '汽车' if cls == 'car' else '行人'
        named = re.match(r'(?:正前方)?' + name + r'#([0-9]+)(?![0-9])', reason)
        if frame.get('blocker_kind') or not named or '等待解除' in reason:
            return None
        matches = [n for n, ob in enumerate(choices) if ob.get('track_id') == int(named[1])]
        if len(matches) != 1:
            return None
        index = matches[0]
        estimated = _number(choices[index].get('distance_forward_m') or choices[index].get('distance_m') or 0.)
    ob = choices[index]
    if (ob.get('cls') != cls or ob.get('detection_source') != 'detector'
            or not 0. < _number(ob.get('score') or 0.) <= 1. or estimated <= 0.):
        return None
    iou = _overlap(ob.get('detector_box') or ob.get('box'), fixture.get('actor_box'))
    # A walker occupies only part of its enclosing 3-D box. Its silhouette also
    # moves laterally between the RGB exposure and the nearest fixture sample.
    if iou < (.5 if cls == 'car' else .25):
        return None
    return dict(blocker_index=index, track_id=ob.get('track_id'), score=ob['score'],
                estimated_m=round(estimated, 3), box_iou=round(iou, 3))


def _braking(case, samples, frames, telemetry, release):
    starts = [b for a, b in zip(telemetry, telemetry[1:])
              if float(a['brake']) <= .01 < float(b['brake']) and float(a['speed_kmh']) > MOVING_KMH
              and float(b['wall_time']) - float(a['wall_time']) <= .35]
    car = case == 'moving_lead'
    for frame in frames:
        wall = frame['wall']
        if wall >= release or (frame.get('state'), frame.get('mode')) not in (('WAIT', 'hold'), ('STOP', 'estop')):
            continue
        brake = next((r for r in starts if wall - .05 <= float(r['wall_time']) <= min(release, wall + .5)), None)
        if not brake:
            continue
        timing = [_number(frame[k]) for k in ('latency_ms', 'render_ms', 'gui_ms')]
        if min(timing) < 0. or sum(timing) > 600.:
            continue
        capture = wall - sum(timing) / 1000.
        fixture = min(samples, key=lambda s: abs(s['wall'] - capture))
        if (abs(fixture['wall'] - capture) > .2 or fixture['speed_kmh'] <= MOVING_KMH
                or not 0. < fixture['gap_m'] <= 15. or float(brake['frame']) < fixture['frame']
                or abs(fixture['lateral_m']) > (1. if car else WALK_CLEAR_M)
                or fixture['phase'] not in (('braking', 'stopped') if car else ('crossing',))):
            continue
        match = _trigger(frame, fixture, 'car' if car else 'person')
        if match:
            return dict(**match, gui_frame=frame['frame'], gui_wall=wall, fixture_frame=fixture['frame'],
                        capture_error_s=round(abs(fixture['wall'] - capture), 4), gap_m=fixture['gap_m'],
                        lateral_m=fixture['lateral_m'], speed_kmh=fixture['speed_kmh'], brake=float(brake['brake']),
                        brake_wall=float(brake['wall_time']), brake_frame=int(brake['frame']))
    return None


def _displacement(first, last, x='actor_x_m', y='actor_y_m'):
    return math.hypot(float(last[x]) - float(first[x]), float(last[y]) - float(first[y]))


def _lead(samples, metrics, problems):
    moving = [s for s in samples if s['phase'] == 'moving']
    braking = [s for s in samples if s['phase'] == 'braking']
    stopped = [s for s in samples if s['phase'] == 'stopped']
    departed = [s for s in samples if s['phase'] in ('departing', 'clear')]
    metrics['minimum_gap_m'] = min(s['gap_m'] for s in samples)
    metrics['lead_run_m'] = round(_displacement(moving[0], stopped[0]), 3)
    metrics['lead_departure_m'] = round(_displacement(stopped[-1], departed[-1]), 3)
    if (metrics['lead_run_m'] < 7. or stopped[0]['actor_travel_m'] - moving[0]['actor_travel_m'] < 7.
            or max(s['actor_speed_kmh'] for s in moving) < 3.
            or not any(s['actor_speed_kmh'] > 1. and s['actor_brake'] > .1 for s in braking)
            or max(s['actor_speed_kmh'] for s in stopped) > .5
            or max(_displacement(stopped[0], s) for s in stopped) > .2
            or metrics['lead_departure_m'] < 7.5 or departed[-1]['actor_travel_m'] - stopped[-1]['actor_travel_m'] < 7.5
            or max(s['actor_speed_kmh'] for s in departed) < 3.
            or max(abs(s['lateral_m']) for s in samples) > 1.):
        problems.append('lead motion, braking or in-lane stop not demonstrated')
    # A command to depart is insufficient. The fixture must actually pull away.
    released = next((s for s in departed if s['actor_speed_kmh'] > 1.
                     and s['actor_travel_m'] > stopped[-1]['actor_travel_m'] + .2), None)
    return released


def _crossing(samples, metrics, problems):
    walk = [s for s in samples if s['phase'] == 'crossing']
    conflict = [s for s in samples if abs(s['cross_offset_m']) <= WALK_CLEAR_M or abs(s['lateral_m']) <= 1.5]
    metrics['minimum_gap_m'] = min((s['gap_m'] for s in conflict), default=None)
    metrics['crossing_m'] = round(_displacement(walk[0], samples[-1]), 3)
    if (not conflict or walk[0]['cross_offset_m'] > -WALK_CLEAR_M or samples[-1]['cross_offset_m'] < WALK_CLEAR_M
            or not any(abs(s['cross_offset_m']) <= .35 and s['actor_speed_kmh'] > 1. for s in walk)
            or metrics['crossing_m'] < 4.1 or samples[-1]['gap_m'] > -1.):
        problems.append('walker did not traverse the lane or ego never passed the crossing')
    released = next((s for s in samples if s['cross_offset_m'] >= WALK_CLEAR_M and s['lateral_m'] > 1.5), None)
    if released and any(s['wall'] > released['wall'] for s in conflict):
        problems.append('walker re-entered the conflict area')
    return released


def _response(case, samples, frames, telemetry, release, metrics, problems):
    event = _braking(case, samples, frames, telemetry, release)
    metrics['braking'] = event
    if event is None:
        problems.append('no synchronized target detection and brake onset')
        return
    braking = event['brake_wall']
    stopped = next((r for r in telemetry if braking <= float(r['wall_time']) < release
                    and float(r['speed_kmh']) < STOP_KMH and float(r['brake']) > .01), None)
    if stopped is None or float(stopped['wall_time']) - braking > 2.:
        problems.append('no timely stop before clearance')
        return
    halt = float(stopped['wall_time'])
    metrics.update(stop_wall=halt, hold_s=round(release - halt, 3))
    held = [s for s in samples if halt <= s['wall'] <= release]
    applied = [r for r in telemetry if halt <= float(r['wall_time']) <= release]
    # Allow a sample of timing uncertainty when comparing the two independent
    # streams. More than 0.1 m of creep invalidates the observed standstill.
    if (release - halt < (3.5 if case == 'moving_lead' else .3) or len(held) < 2 or len(applied) < 2
            or not 1. <= held[0]['gap_m'] <= 10. or max(s['speed_kmh'] for s in held) > .5
            or max(float(r['speed_kmh']) for r in applied) > .5
            or max(_displacement(stopped, r, 'x_m', 'y_m') for r in applied) > .1):
        problems.append('insufficient hold or ego moved before clearance')
    resumed = next((r for r in telemetry if float(r['wall_time']) >= release
                    and float(r['speed_kmh']) > MOVING_KMH and float(r['brake']) <= .01), None)
    if not resumed:
        problems.append('no observed ego restart after clearance')
        return
    restart = float(resumed['wall_time'])
    metrics['resume_s'] = round(restart - release, 3)
    metrics['resume_distance_m'] = round(_displacement(resumed, telemetry[-1], 'x_m', 'y_m'), 3)
    restarted = [s for s in samples if s['wall'] >= restart - .2]
    # The only permissible launch in this interval is after physical clearance.
    # A delayed throttle or an unrelated pause must not hide an early command.
    drive_frames = [f for f in frames if f['mode'] in ('cruise', 'slow') and f['state'] in ('CRUISE', 'SLOW')]
    if any(halt <= f['wall'] < release - .1 for f in drive_frames):
        problems.append('premature camera restart while target still blocked the lane')
    if any(b['wall'] - a['wall'] > 1. for a, b in zip(frames, frames[1:])
           if a['wall'] <= restart and b['wall'] >= event['gui_wall']):
        problems.append('gap in camera decision evidence during interaction')
    if (not restarted or not any(s['speed_kmh'] > MOVING_KMH and abs(s['wall'] - restart) <= .35
                                 for s in restarted)
            or restarted[-1]['ego_travel_m'] - restarted[0]['ego_travel_m'] < 3.
            or metrics['resume_distance_m'] < 3.
            or not any(release - .1 <= f['wall'] <= restart + .3 for f in drive_frames)):
        problems.append('missing camera-controlled forward progress after clearance')


def score_interaction(case, samples, frames, telemetry):
    """Return JSON-safe metrics and a nonempty list of problems on any missing proof."""
    metrics = dict(minimum_gap_m=None, hold_s=None, resume_s=None, resume_distance_m=None,
                   braking=None, phase_times={}, actor_travel_m=None)
    problems = []
    try:
        samples, frames, telemetry = list(samples), list(frames), list(telemetry)
        _validate(case, samples, frames, telemetry)
        if any(int(r['collision_count']) != 0 for r in telemetry):
            problems.append('collision reported')
        phases = []
        for row in samples:
            if not phases or phases[-1] != row['phase']:
                phases.append(row['phase'])
                metrics['phase_times'].setdefault(row['phase'], row['wall'])
        metrics['actor_travel_m'] = round(max(r['actor_travel_m'] for r in samples), 3)
        if phases != PHASES[case]:
            return metrics, problems + ['missing or out-of-order fixture phases']
        start = metrics['phase_times'][phases[1]]
        if not _motion_consistent(samples, telemetry, start):
            problems.append('fixture and telemetry disagree on world frames or ego travel')
        for rows, key in ((samples, 'wall'), (telemetry, 'wall_time')):
            if (float(rows[0][key]) > start or float(rows[-1][key]) < metrics['phase_times']['clear'] - .3
                    or any(float(b[key]) - float(a[key]) > .6 for a, b in zip(rows, rows[1:])
                           if start <= float(b[key]) <= samples[-1]['wall'])):
                problems.append('incomplete or gapped motion evidence')
                break
        released = (_lead if case == 'moving_lead' else _crossing)(samples, metrics, problems)
        if metrics['minimum_gap_m'] is None or metrics['minimum_gap_m'] < 1.:
            problems.append('unsafe or unknown clearance')
        if released is None:
            problems.append('no observed target clearance')
        else:
            metrics['clearance_wall'] = released['wall']
            _response(case, samples, frames, telemetry, released['wall'], metrics, problems)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        problems.append(f'invalid interaction evidence ({exc})')
    return metrics, problems
