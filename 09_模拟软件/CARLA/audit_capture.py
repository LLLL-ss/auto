"""Audit recorded CARLA telemetry and instrumented GUI logs offline.

Rates use distinct sequence IDs and elapsed wall time from first to last event.
Distance and speed use active telemetry. Collision and off-road checks cover the
full capture. The off-road flag reflects the recorded CARLA waypoint lookup.
"""
import argparse
import csv
from itertools import pairwise
import json
import math
from pathlib import Path

if __package__:
    from .acceptance import gui_error
else:
    from acceptance import gui_error


def number(value):
    if isinstance(value, bool) or value is None or not math.isfinite(float(value)):
        raise ValueError('expected a finite number')
    return float(value)


def count(value):
    value = number(value)
    if value < 0 or not value.is_integer():
        raise ValueError('expected a nonnegative integer')
    return int(value)


def read(path, clock, key=None):
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        source = csv.DictReader(stream, strict=True) if clock == 'wall_time' else map(json.loads, stream)
        try:
            for row in source:
                row[clock] = number(row[clock])
                if rows and row[clock] < rows[-1][clock]:
                    raise ValueError('time went backwards')
                if key:
                    row[key] = count(row[key])
                if clock == 'wall_time':
                    for field in ('x_m', 'y_m', 'speed_kmh'):
                        row[field] = number(row[field])
                    row['collision_count'] = count(row['collision_count'])
                    if row['on_road'] not in ('True', 'False') or row['speed_kmh'] < 0:
                        raise ValueError('invalid road flag or speed')
                elif clock == 'wall' and key is None:
                    if any(type(row[field]) is not bool for field in ('engaged', 'playing')):
                        raise ValueError('invalid activity flags')
                rows.append(row)
        except (KeyError, TypeError, ValueError, csv.Error) as error:
            raise ValueError(f'{path.name} record {len(rows) + 1}: {error}') from error
    if not rows:
        raise ValueError(f'empty {path.name}')
    return rows


def stats(values):
    ordered = sorted(map(number, values))
    if ordered[0] < 0:
        raise ValueError('negative duration')
    return {k: round(ordered[math.ceil(p * len(ordered)) - 1], 2)
            for k, p in [('p50', .50), ('p95', .95), ('max', 1.)]}


def cadence(rows, clock, key, delay, problems, name):
    # GUI refreshes and multiple overlays can reuse one analysis result. Measure
    # camera paints and analysis completions independently, by first occurrence.
    unique = {}
    for row in rows:
        unique.setdefault(row[key], row)
    duplicates = len(rows) - len(unique)
    if duplicates:
        problems.append(f'duplicate_{name}')
    if any(b < a for a, b in pairwise(unique)):
        problems.append(f'reordered_{name}')
    times = [r[clock] for r in unique.values()]
    seconds = times[-1] - times[0]
    if seconds <= 0:
        problems.append(f'no_unique_{name}_interval')
        return dict(unique=len(unique), duplicates=duplicates, fps=None)
    result = dict(unique=len(unique), duplicates=duplicates, seconds=round(seconds, 3),
                  fps=round((len(unique) - 1) / seconds, 2),
                  frame_ms=stats((b - a) * 1000 for a, b in pairwise(times)),
                  latency_ms=stats(r[delay] for r in unique.values()))
    if key == 'frame':
        result['proc_ms'] = stats(r['proc_ms'] for r in unique.values())
    return result


def audit(telemetry, gui, *, start_s=0., end_s=None, min_distance_m=5., max_gap_s=2.):
    path, gui = Path(telemetry), Path(gui)
    if path.is_dir():
        path /= 'telemetry.csv'
    problems = []
    report = dict(run=gui.name, capture=path.parent.name, problems=problems)
    try:
        data = read(path, 'wall_time', 'frame')
        hits = max(r['collision_count'] for r in data)
        off = sum(r['on_road'] == 'False' for r in data)
        report.update(collision_count=hits, off_road_samples=off)
        if hits:
            problems.append('collision')
        if off:
            problems.append('off_road')
        records = read(gui / 'records.jsonl', 'wall')
        gui_hits = max(max(count(r.get('collision_hits') or 0), int(bool(r.get('collision_latched'))))
                       for r in records)
        if gui_hits:
            report['collision_count'] = max(hits, gui_hits)
            if not hits:
                problems.append('collision')
        scene = gui / 'scene.json'
        if scene.exists():
            rgb = json.loads(scene.read_text(encoding='utf-8-sig'))['rgb']
            if Path(rgb).name != path.parent.name:
                raise ValueError('scene.json and telemetry disagree')

        # Exclude spawn, model warmup and teardown. Keep stops at lights and in
        # traffic. Safety and control checks always cover the entire session.
        active = [r for r in records if r['engaged'] and r['playing']]
        if len(active) < 2:
            raise ValueError('no active interval in records.jsonl')
        first, last = active[0]['wall'], active[-1]['wall']
        fault = next((err for r in records if r['wall'] >= first and (err := gui_error(r))), None)
        if fault and not (fault == 'collision or emergency stop' and report['collision_count']):
            problems.append(fault)
        if any(r.get('usable') is not True or r.get('dry_run') for r in active):
            problems.append('control_unavailable')
        end_s = last - first if end_s is None else number(end_s)
        if not (0 <= number(start_s) < end_s <= last - first and number(min_distance_m) >= 0
                and number(max_gap_s) > 0):
            raise ValueError('invalid thresholds or window outside active interval')
        begin, end = first + start_s, first + end_s
        report['window'] = dict(start_wall=begin, end_wall=end, seconds=round(end - begin, 3))

        def window(rows, clock, name):
            selected = [r for r in rows if begin <= r[clock] <= end]
            times = [r[clock] for r in selected]
            if len(times) < 2 or times[-1] <= times[0]:
                raise ValueError(f'no {name} interval in window')
            if max(b - a for a, b in pairwise([begin, *times, end])) > max_gap_s:
                problems.append(f'{name}_gap')
            return selected

        window(active, 'wall', 'records')
        samples = window(data, 'wall_time', 'telemetry')
        if any(b['frame'] <= a['frame'] for a, b in pairwise(samples)):
            problems.append('repeated_or_reordered_telemetry')
        points = [(r['x_m'], r['y_m']) for r in samples]
        distance = number(sum(math.dist(a, b) for a, b in pairwise(points)))
        speed = max(r['speed_kmh'] for r in samples)
        report.update(samples=len(samples), distance_m=round(distance, 2), max_kmh=round(speed, 2))
        if speed <= 1 or distance < .1:
            problems.append('no_motion')
        elif distance < min_distance_m:
            problems.append('low_progress')

        frames = window(read(gui / 'frames.jsonl', 'wall', 'frame'), 'wall', 'frames')
        if not all(r['engaged'] is True and r['playing'] is True for r in frames):
            problems.append('inactive_analysis')
        report['analysis'] = cadence(frames, 'wall', 'frame', 'latency_ms', problems, 'analysis')
        paints = window(read(gui / 'paints.jsonl', 't', 'seq'), 't', 'paints')
        report['display'] = cadence(paints, 't', 'seq', 'delay', problems, 'display')
        shown = read(gui / 'shown.jsonl', 't', 'seq')
        window(shown, 't', 'shown')
        drawn = {r['seq']: r['t'] for r in shown}
        if len(drawn) != len(shown):
            problems.append('duplicate_shown')
        if any(b < a for a, b in pairwise(drawn)):
            problems.append('reordered_shown')
        if any(drawn.get(r['seq'], math.inf) > r['t'] for r in paints):
            problems.append('unmatched_paint')
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        problems.append(str(error))
    report['ok'] = not problems
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('telemetry', type=Path, help='telemetry.csv or its parent directory')
    parser.add_argument('gui', type=Path, help='directory containing records, frames, paints and shown JSONL')
    parser.add_argument('--start-s', type=float, default=0., help='seconds from engagement')
    parser.add_argument('--end-s', type=float, help='seconds from engagement, through last active sample if omitted')
    parser.add_argument('--min-distance-m', type=float, default=5., help='minimum horizontal path in window')
    parser.add_argument('--max-gap-s', type=float, default=2., help='maximum gap in any active stream')
    report = audit(**vars(parser.parse_args()))
    print(json.dumps(report, allow_nan=False))
    return int(not report['ok'])


if __name__ == '__main__':
    raise SystemExit(main())
