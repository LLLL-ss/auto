"""Run the normal camera-only Qt client with moving CARLA test actors.

Use the client Python to launch. Geometry and actor motion are recorded on a
separate channel for offline scoring. No fixture coordinates reach the GUI.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from acceptance import BASE, CLIENT, gui_error, gui_summary
from lane_scenarios import drive_metrics, read_log
import run_acceptance as runner
from traffic.ambient import DEFAULT_VEHICLES, DEFAULT_WALKERS, add_traffic_counts
from traffic.scoring import score_interaction, _overlap

sys.path.insert(0, str(CLIENT))
from ruralav.vehicle.carla_status import parse_carla_status


def lane_checks(active, frames):
    if not active or not frames:
        return ['missing active camera or status evidence']
    problems = []
    for row in active:
        mode = parse_carla_status(row['last_reply'])
        if mode is None or not mode.local_lane_ready:
            problems.append('unexpected navigation data or invalid camera-only status')
            break
    motion = [f for f in frames if f['mode'] in ('cruise', 'slow', 'coast')]
    if not motion or any(not f['playing'] or f['source'] != 'steering_wheel_corridor' for f in motion):
        problems.append('missing camera-only steering evidence')
    if any(f['received_age_ms'] is None or not 0 <= f['received_age_ms'] <= 600 for f in motion):
        problems.append('stale camera observation')
    return problems


def ambient_metrics(rows, frames, vehicles, walkers):
    """Measure actual movement and match moving projections to RGB detections."""
    if not rows or not frames:
        return {}, ['missing traffic data']
    problems, metrics = [], {}
    tracks = defaultdict(list)
    times = []
    prev = None
    for r in rows:
        if prev and any(prev[key] >= r[key] for key in ('frame', 'sim_s', 'wall')):
            return {}, ['non-increasing traffic time']
        prev = r
        times.append(r['wall'])
        for actor in r['actors']:
            if actor['alive']:
                tracks[actor['id']].append((r['sim_s'], actor))
    moved, sightings = set(), defaultdict(set)
    distances = {}
    for actor_id, track in tracks.items():
        kind = track[0][1]['kind']
        distance = 0.
        for (t, a), (u, b) in zip(track, track[1:]):
            step = math.hypot(b['x']-a['x'], b['y']-a['y'])
            if (not math.isfinite(step) or u <= t or b['kind'] != kind
                    or step > (35. if kind == 'vehicle' else 4.) * (u-t) + .35):
                return {}, ['inconsistent background trajectory']
            distance += step
        distances[actor_id] = distance
        if distance >= (3. if kind == 'vehicle' else 1.):
            moved.add(actor_id)
    for frame in frames:
        delay = [frame.get(k) for k in ('latency_ms', 'render_ms', 'gui_ms')]
        if any(d is None or d < 0 for d in delay) or sum(delay) > 600.:
            continue
        wall = frame['wall'] - sum(delay)/1000.
        idx = bisect_left(times, wall)
        r = min(rows[max(0,idx-1):idx+1], key=lambda row: abs(row['wall']-wall))
        if abs(wall-r['wall']) > .2:
            continue
        used = set()
        for ob in frame.get('obstacles', []):
            if ob.get('detection_source') != 'detector' or not 0. < (ob.get('score') or 0.) <= 1.:
                continue
            cls = ob['cls']
            if cls not in ('person','car','truck','bus'):
                continue
            kind = 'walker' if cls == 'person' else 'vehicle'
            box = ob.get('detector_box') or ob.get('box')
            fits = [(_overlap(box, a.get('box')), a['id']) for a in r['actors']
                    if a['kind'] == kind and a['alive'] and a['id'] in moved and a['id'] not in used
                    and a['speed_mps'] > .1]
            if fits:
                iou, key = max(fits)
                if iou >= (.25 if kind == 'walker' else .50):
                    sightings[key].add(r['frame'])
                    used.add(key)
    for kind, target in (('vehicle', vehicles), ('walker', walkers)):
        ids = {key for key, track in tracks.items() if track[0][1]['kind'] == kind}
        seen = {key for key in ids if len(sightings[key]) >= 2}
        metrics[kind+'s_seen'] = len(ids)
        metrics[kind+'s_moved'] = len(ids & moved)
        metrics['detected_'+kind+'s'] = len(seen)
        metrics[kind+'_distance_m'] = round(sum(distances[key] for key in ids), 2)
        metrics[kind+'_detection_samples'] = sum(len(sightings[key]) for key in ids)
        if len(ids) != target or any(len(tracks[key]) < len(rows)*.95 for key in ids):
            problems.append('missing '+kind+' actors')
        if target and len(ids & moved) < math.ceil(target/2):
            problems.append('insufficient '+kind+' motion')
        if target and not seen:
            problems.append('no repeated RGB match for a moving '+kind)
    metrics['walker_retargets'] = rows[-1].get('walker_retargets', 0)
    metrics['warnings'] = rows[-1]['warnings']
    return metrics, problems



def decision(kind, sample, speed):
    if sample['ego_travel_m'] >= 36. and sample['phase'] in ('waiting', 'moving', 'braking', 'stopped', 'crossing'):
        return 'overrun'
    if sample['phase'] == 'clear' and speed > 1. and sample['ego_travel_m'] >= 35.:
        return 'resumed'
    return None


def parse_runs(arguments):
    result, seen = [], set()
    for argument in arguments:
        if '=' not in argument:
            raise ValueError('Use <run>=moving_lead|crossing|ambient')
        run, kind = argument.split('=', 1)
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', run) or kind not in {'moving_lead','crossing','ambient'}
                or run.lower() in seen):
            raise ValueError('Invalid or duplicate run identifier or scenario')
        seen.add(run.lower())
        result.append((run, kind))
    if not result or len(result) > 8:
        raise ValueError('Provide between 1 and 8 fresh scenarios')
    return result


def traffic_version():
    names = ('ambient.py', 'dynamic_run.py', 'interaction.py', 'observe.py', 'scoring.py')
    hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}
    return dict(files=hashes, sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())


class DynamicScenario:
    def __init__(self, kind, vehicles=DEFAULT_VEHICLES, walkers=DEFAULT_WALKERS, seed=113):
        if (kind not in {'moving_lead', 'crossing', 'ambient'} or min(vehicles, walkers) < 0
                or (kind == 'ambient' and vehicles + walkers == 0)):
            raise ValueError('Invalid traffic request')
        self.kind, self.vehicles, self.walkers, self.seed = kind, vehicles, walkers, seed
        self.spawn, self.outcome = 152, 'timeout'
        self.actor, self.latest = None, None
        self.offset = 0
        self.version = traffic_version()

    def command(self, folder):
        script = HERE / ('observe.py' if self.kind == 'ambient' else 'interaction.py')
        args = [str(runner.API), '-B', '-u', str(script), '--output', str(folder)]
        if self.kind == 'ambient':
            args += ['--vehicles', str(self.vehicles), '--walkers', str(self.walkers), '--seed', str(self.seed)]
        else:
            args += ['--case', self.kind]
        return args

    def advance(self):
        samples, self.offset = runner.new_records(self.marker, self.offset)
        if not samples:
            return False
        for row in samples:
            if self.latest is not None and row['frame'] <= self.latest['frame']:
                raise RuntimeError('Stalled or reversed traffic clock')
            if self.kind != 'ambient' and row.get('case') != self.kind:
                raise RuntimeError('Unexpected traffic case')
            self.latest = row
        return True

    def prepare(self, gui, record):
        self.folder = gui
        self.marker = gui / ('ambient.jsonl' if self.kind == 'ambient' else 'interaction.jsonl')
        if self.version != traffic_version():
            raise RuntimeError('Traffic code changed before start')
        runner.save(gui / 'traffic_version.json', self.version)
        record('traffic_request', kind=self.kind, command=self.command(gui), version=self.version['sha256'])
        self.actor = runner.launch(self.command(gui), runner.PROJECT, gui / 'traffic.log')
        self.pid = self.actor.pid
        deadline = time.monotonic() + 60.
        while time.monotonic() < deadline:
            runner.require_running(self.actor)
            if self.advance():
                runner.require_running(self.actor)
                if self.kind == 'ambient' and not self.latest['actors']:
                    raise RuntimeError('No background actor was created')
                record('traffic_ready', pid=self.pid, marker=self.marker.name, frame=self.latest['frame'])
                return
            time.sleep(.1)
        raise TimeoutError('Traffic fixture did not produce a complete sample')

    def close(self, record):
        if self.actor is None:
            return
        runner.finish(self.actor, self.folder / 'remove_actor', record)
        self.actor = None
        removed = self.folder / 'actor_removed.json'
        if not removed.is_file() or self.latest is None:
            raise RuntimeError('Fixture cleanup was not confirmed')
        receipt = json.loads(removed.read_text(encoding='utf-8'))
        if self.kind == 'ambient':
            ids = receipt.get('actor_ids', [])
            expected = {row['id'] for row in self.latest['actors']}
            if receipt.get('unresolved') != [] or not expected or not expected.issubset(ids):
                raise RuntimeError('Missing background actor cleanup')
        else:
            ids = [receipt.get('actor_id')]
            if receipt.get('case') != self.kind or ids != [self.latest['actor_id']]:
                raise RuntimeError('Wrong fixture cleanup confirmation')
        record('traffic_removed', pid=self.pid, ids=ids)

    def monitor(self, gui, processes, record):
        start = last_gui = last_traffic = time.monotonic()
        engaged_at = cleared_at = None
        offset, next_log = 0, 0.
        while True:
            runner.require_running(*processes, self.actor)
            data = runner.state(record)
            runner.safe_state(data, True)
            now = time.monotonic()
            rows, offset = runner.new_records(gui / 'records.jsonl', offset)
            for row in rows:
                last_gui = now
                if row.get('engaged') and engaged_at is None:
                    engaged_at = now
                    if self.kind == 'ambient':
                        (gui / 'release_cars').touch()
                if engaged_at is not None and gui_error(row):
                    raise RuntimeError(f"{gui_error(row)} at {row['t']} s")
            if self.advance():
                last_traffic = now
            if now - last_traffic > 5.:
                raise TimeoutError('Missing traffic measurements')
            if now >= next_log:
                record('resources', ac=runner.check_power())
                next_log = now + 4.
                print(gui.name, self.kind, round(now - start, 1), data['speed_kmh'], data['lateral_m'],
                      self.latest.get('phase', 'ambient'), round(self.latest['ego_travel_m'], 1), flush=True)
            record('sample', state=data, traffic_frame=self.latest['frame'])
            if engaged_at is None:
                if now - start > 150.:
                    raise TimeoutError('GUI never engaged')
            elif now - last_gui > 5.:
                raise TimeoutError('Missing GUI records')
            elif abs(data['lateral_m']) > 1.25 or data['speed_kmh'] > 18.:
                self.outcome = 'test_limit'
                break
            elif now - engaged_at > 90.:
                break
            elif self.kind == 'ambient':
                # Spawn 152 has a straight approach. Leave room for a safe stop
                # before the junction, independent of any route guidance.
                if self.latest['ego_travel_m'] >= 48.:
                    self.outcome = 'observed'
                    break
            else:
                outcome = decision(self.kind, self.latest, data['speed_kmh'])
                if outcome:
                    self.outcome = outcome
                    break
                if self.latest['phase'] == 'clear':
                    cleared_at = cleared_at or now
                    if now - cleared_at > 35.:
                        self.outcome = 'clear_no_motion'
                        break
            time.sleep(.2)
        record('observation_end', outcome=self.outcome, state=data, traffic_frame=self.latest['frame'])

    def evaluate(self, gui, capture):
        with (capture / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
            telemetry = list(csv.DictReader(stream))
        frames = [r for r in read_log(gui / 'frames.jsonl') if r.get('engaged')]
        active = [r for r in read_log(gui / 'records.jsonl') if r.get('engaged')]
        summary = gui_summary(gui / 'records.jsonl')
        metrics = drive_metrics(telemetry, active[0]['wall'] if active else None)
        problems = lane_checks(active, frames)
        if summary['fault']:
            problems.append('GUI fault')
        if self.version != traffic_version():
            problems.append('traffic code changed')
        if metrics['collision_count'] or metrics['off_road_samples'] or metrics['junction_samples']:
            problems.append('collision, lane exit or junction entered')
        if metrics['lateral_max_m'] is None or metrics['lateral_max_m'] > .85:
            problems.append('lateral deviation')
        if metrics['distance_m'] < (47. if self.kind == 'ambient' else 34.) or self.outcome not in ('resumed','observed'):
            problems.append('insufficient safe dynamic drive')
        samples = read_log(self.marker)
        if self.kind == 'ambient':
            if active:
                samples = [row for row in samples if active[0]['wall'] - .2 <= row['wall'] <= active[-1]['wall'] + .2]
            ambient, issues = ambient_metrics(samples, frames, self.vehicles, self.walkers)
            metrics.update(ambient)
        else:
            metrics['interaction'], issues = score_interaction(self.kind, samples, frames, telemetry)
        problems.extend(issues)
        reasons = Counter(row['reason'] for row in frames if row['state'] in ('WAIT', 'STOP', 'LOST'))
        return dict(scenario=self.kind, outcome=self.outcome, spawn=self.spawn, metrics=metrics,
                    traffic_version=self.version['sha256'], gui=summary, frames=len(frames),
                    reasons=dict(reasons), problems=list(dict.fromkeys(problems)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+', help='<run-id>=moving_lead|crossing|ambient')
    add_traffic_counts(parser)
    parser.add_argument('--seed', type=int, default=113)
    args = parser.parse_args()
    try:
        runs = parse_runs(args.cases)
        scenarios = {name: DynamicScenario(kind, args.vehicles, args.walkers, args.seed) for name, kind in runs}
    except ValueError as error:
        parser.error(str(error))
    BASE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(BASE).free < 4 * 1024**3:
        parser.error('Need 4 GiB free for capture')
    engine_log = BASE / f'engine-dyn{runs[0][0]}.log'
    if engine_log.exists() or any((BASE / name).exists() for run, _ in runs for name in
                                  (f'gui{run}', f'rgb/live-{run}', f'server{run}.log', f'gui{run}.log')):
        parser.error('Use fresh run IDs to protect existing evidence')
    ports = (2000, 2001, 2002, 8000, *runner.PORTS)
    if any(runner.port_ready(p) for p in ports):
        parser.error('CARLA ports are occupied')
    runner.check_power()
    version = runner.source_version()
    engine = runner.launch([runner.ENGINE, '-d3d12', '-windowed', '-quality-level=Low', '-ResX=320',
                            '-ResY=240', '-fps=5', '-nosound',
                            '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1600'],
                           runner.ENGINE.parent, engine_log)
    failed = []
    try:
        deadline = time.monotonic() + 180
        while not runner.port_ready(2000):
            runner.require_running(engine)
            if time.monotonic() > deadline:
                raise TimeoutError('CARLA start')
            time.sleep(.5)
        for run, scenario in scenarios.items():
            result = runner.run_once(run, engine, version, scenario)
            if not result['passed']:
                failed.append(run)
    finally:
        runner.stop_process(engine)
        remaining = [p for p in ports if runner.port_ready(p)]
        print('remaining ports', remaining, flush=True)
    if failed or remaining:
        raise SystemExit(f'Failed sessions: {failed}, remaining ports: {remaining}')


if __name__ == '__main__':
    main()
