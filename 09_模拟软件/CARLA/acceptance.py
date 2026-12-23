"""Read-only checks shared by the CARLA runner and historical session replay."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
CLIENT = PROJECT / '01_软件' / 'rural_av_sim'
BASE = PROJECT / '测试&运行缓存' / '测试结果' / 'carla_check'
HOTSPOT = (7.2927, 140.7943)
STUCK_S = 120.0


def gui_error(row):
    if row.get('collision_latched') or row.get('estop_latched'):
        return 'collision or emergency stop'
    if not row.get('usable') or row.get('connection') != 'online':
        return 'link lost'
    if not row.get('engaged'):
        return 'disengaged'
    if not row.get('playing'):
        return 'video stopped'
    if row.get('remote') or row.get('server_control') is False:
        return 'control takeover'
    return None


def gui_summary(path):
    first = fault = reconnected = stopped = None
    ages = []
    samples = 0
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.endswith('\n'):
                raise ValueError(f'Partial GUI record in {path}')
            row = json.loads(line)
            if first is None:
                if not row.get('engaged'):
                    continue
                first = row['t']
            samples += 1
            age = row.get('reply_age_s')
            if age is not None:
                ages.append(age)
            error = gui_error(row)
            status = dict(token.split('=', 1) for token in row.get('last_reply', '').split() if '=' in token)
            if error and fault is None:
                fault = dict(t=row['t'], cause=error, detail=row.get('error'), last_frame=status.get('FRAME'),
                             last_kmh=status.get('V'), age_s=age)
            if fault and row.get('usable') and row.get('connection') == 'online':
                if reconnected is None:
                    reconnected = dict(t=row['t'], engaged=row['engaged'], gear=status.get('G'))
                if stopped is None and status.get('G') == 'N' and float(status.get('V', 'inf')) < .1:
                    stopped = dict(t=row['t'], gear=status['G'], speed_kmh=float(status['V']))
    ages.sort()
    return dict(engage_s=first, samples=samples, fault=fault, reconnected=reconnected, stopped=stopped,
                reply_p99_s=round(ages[math.ceil(.99 * len(ages))-1], 3) if ages else None)


def hotspot(rows):
    """Confirm passage on road 8, lane -2, including leaving the failure point."""
    candidates = [(math.hypot(float(r['x_m'])-HOTSPOT[0], float(r['y_m'])-HOTSPOT[1]), i)
                  for i, r in enumerate(rows) if r['road_id'] == '8' and r['lane_id'] == '-2']
    if not candidates or min(candidates)[0] > 2:
        return dict(passed=False, nearest_m=round(min(candidates)[0], 3) if candidates else None)
    distance, closest = min(candidates)
    first = last = closest
    while first > 0 and math.dist((float(rows[first-1]['x_m']), float(rows[first-1]['y_m'])), HOTSPOT) < 6:
        first -= 1
    while last+1 < len(rows) and math.dist((float(rows[last+1]['x_m']), float(rows[last+1]['y_m'])), HOTSPOT) < 6:
        last += 1
    a, b = rows[first], rows[last]
    crossed = (float(a['x_m'])-HOTSPOT[0])*(float(b['x_m'])-HOTSPOT[0]) + (
        float(a['y_m'])-HOTSPOT[1])*(float(b['y_m'])-HOTSPOT[1]) < 0
    nearby = rows[first:last+1]
    brakes = [int(row['frame']) for row in nearby if float(row.get('brake', 0)) > .01]
    minimum = min(float(row['speed_kmh']) for row in nearby)
    traversed = first > 0 and last+1 < len(rows) and crossed
    return dict(passed=traversed and not brakes and minimum > 1., traversed=traversed,
                brake_samples=len(brakes), first_brake_frame=brakes[0] if brakes else None,
                nearest_m=round(distance, 3),
                enter_frame=int(a['frame']), last_frame=int(b['frame']),
                duration_s=round(float(b['wall_time'])-float(a['wall_time']), 2),
                min_kmh=round(minimum, 2))


def replay(run, base=BASE):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run):
        raise ValueError('Invalid run name')
    gui = base / f'gui{run}'
    with (base / 'rgb' / f'live-{run}' / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No telemetry')
    parking = gui / 'parked.json'
    parked = json.loads(parking.read_text(encoding='utf-8')) if parking.exists() else {}
    report = gui_summary(gui / 'records.jsonl')
    site = hotspot(rows)
    problems = []
    if report['engage_s'] is None:
        problems.append('never engaged')
    if report['fault']:
        problems.append(report['fault']['cause'])
    if not site['passed']:
        problems.append('hotspot brake or stop' if site.get('traversed') else 'hotspot incomplete')
    if site.get('duration_s', 0) > STUCK_S:
        problems.append('hotspot stalled')
    if max(int(r['road_segments']) for r in rows) != 86:
        problems.append('coverage incomplete')
    if any(int(r['collision_count']) for r in rows):
        problems.append('collision')
    if parked.get('gear') != 'N' or not 0 <= parked.get('speed_kmh', math.inf) < .1:
        problems.append('parking unconfirmed')
    return dict(run=run, gui=report, site=site, problems=problems)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    for name in args.runs:
        print(json.dumps(replay(name), ensure_ascii=False))
