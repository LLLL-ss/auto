"""Run successive full-map sessions with the local CARLA camera and Qt client."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
import traceback

import psutil

from acceptance import BASE, CLIENT, PROJECT, STUCK_S, gui_error, replay
from start_simulation import CARLA_ROOT as ROOT, port_ready, stop_process

ENGINE = ROOT / 'runtime/CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe'
API = ROOT / 'venv/Scripts/python.exe'
SERVER = PROJECT / '车载服务端'
PORTS = (18080, 28002, 28090)
HERE = Path(__file__).resolve().parent


def source_version():
    files = [CLIENT / 'main.py', SERVER / 'config.ini', HERE / 'client_carla.yaml', HERE / 'client_lane.yaml',
             HERE / 'client_vision.yaml']
    for source in (CLIENT / 'ruralav', SERVER / 'vserver'):
        files.extend(source.rglob('*.py'))
    files.extend((CLIENT / 'configs').glob('*.yaml'))
    files.extend(path for path in (CLIENT / 'configs').glob('*adjustment.json')
                 if path.name != 'vehicle_adjustment.json')
    files.extend(HERE.glob('*.py'))
    hashes = {path.relative_to(PROJECT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(files)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return dict(sha256=digest, files=hashes)


def launch(args, cwd, log):
    env = dict(os.environ, RURALAV_CARLA_ROOT=str(ROOT), PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    startup = None
    if os.name == 'nt':
        startup = sp.STARTUPINFO()
        startup.dwFlags |= sp.STARTF_USESHOWWINDOW
        startup.wShowWindow = sp.SW_HIDE
    with log.open('xb') as output:
        proc = sp.Popen(args, cwd=cwd, env=env, stdout=output, stderr=sp.STDOUT,
                        startupinfo=startup, creationflags=getattr(sp, 'CREATE_NO_WINDOW', 0))
    print('pid', proc.pid, log.name, flush=True)
    return proc


def read_state():
    conn = http.client.HTTPConnection('127.0.0.1', 18080, timeout=1.5)
    try:
        conn.request('GET', '/state')
        response = conn.getresponse()
        if response.status != 200:
            raise OSError(f'HTTP {response.status}')
        return json.loads(response.read())
    finally:
        conn.close()


def state(record):
    for attempt in range(3):
        try:
            return read_state()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            record('state_error', attempt=attempt+1, error=str(exc))
            if attempt == 2:
                raise
            time.sleep(.15)


def require_running(*processes):
    for proc in processes:
        if proc.poll() is not None:
            raise RuntimeError(f'Process {proc.pid} exited {proc.returncode}')


def safe_state(data, local_lane=False):
    if (data['mode'] != 'CARLA' or not data['backend_ok'] or data['route_available'] == local_lane
            or data['route_enabled'] == local_lane or data.get('local_lane', False) != local_lane
            or data['route_error'] or data['collision_count'] or data['watchdog_fired'] or data['watchdog_count']
            or data['collision_latched'] or (local_lane and (data['route_id'] or data['visited_road_segments']))):
        raise RuntimeError(f'Invalid simulator state {data}')


def check_power():
    battery = psutil.sensors_battery()
    if battery and not battery.power_plugged:
        raise RuntimeError('External power disconnected')
    return battery.power_plugged if battery else None


def new_records(path, offset):
    if not path.exists():
        return [], offset
    rows = []
    with path.open('rb') as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b'\n'):
                break
            rows.append(json.loads(line))
            offset += len(line)
    return rows, offset


def monitor(gui, processes, record):
    start = last_motion = last_sample = time.monotonic()
    engaged = False
    offset = 0
    last_count = -1
    next_resource = 0.
    while True:
        require_running(*processes)
        data = state(record)
        now = time.monotonic()
        rows, offset = new_records(gui / 'records.jsonl', offset)
        for row in rows:
            last_sample = now
            engaged |= bool(row.get('engaged'))
            if engaged and gui_error(row):
                raise RuntimeError(f"{gui_error(row)} at {row['t']} s: {row.get('error')}")
        if now >= next_resource:
            rss = {p.pid: psutil.Process(p.pid).memory_info().rss for p in processes}
            record('resources', ac=check_power(), rss=rss, free=psutil.virtual_memory().available)
            next_resource = now + 5
        record('sample', state=data, reply_age_s=rows[-1].get('reply_age_s') if rows else None)
        safe_state(data)
        if not engaged and now-start > 150:
            raise RuntimeError('GUI never engaged')
        if engaged and now-last_sample > 5:
            raise RuntimeError('Missing GUI records')
        if not engaged or data['speed_kmh'] > 1:
            last_motion = now
        if now-last_motion > STUCK_S or now-start > 2900:
            raise RuntimeError('Motion or run timeout')
        count = data['visited_road_segments']
        if count != last_count:
            print(gui.name, round(now-start, 1), count, data['speed_kmh'], data['block'], flush=True)
            last_count = count
        if count >= 86 and engaged:
            return
        time.sleep(1)


def finish(proc, marker, record):
    if proc is None:
        return
    if marker.parent.exists():
        marker.touch()
    try:
        code = proc.wait(timeout=25)
        record('exit', pid=proc.pid, code=code)
        if code:
            raise RuntimeError(f'Exit {code} from {proc.pid}')
    except sp.TimeoutExpired:
        stop_process(proc)
        record('forced_exit', pid=proc.pid)
        raise


def drive(run, engine, gui, capture, record, scenario=None):
    server = client = None
    local_lane = scenario is not None
    mode = ['--local-lane'] if local_lane else []
    spawn = scenario.spawn if local_lane else 83
    try:
        server = launch([API, '-u', HERE/'run_server.py', run, '--spawn', str(spawn), *mode],
                        SERVER, BASE/f'server{run}.log')
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            require_running(engine, server)
            try:
                initial = read_state()
                if (initial['backend_ok'] and port_ready(28002)
                        and initial.get('route_available') is not local_lane
                        and initial.get('route_enabled') is not local_lane
                        and initial.get('local_lane', False) is local_lane):
                    safe_state(initial, local_lane)
                    if initial['gear'] != 'N' or initial['visited_road_segments']:
                        raise RuntimeError('Unexpected starting state')
                    record('ready', state=initial)
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError('Camera not ready')
        if local_lane:
            scenario.prepare(gui, record)
        client = launch([sys.executable, '-u', HERE/'gui_run.py', run, *mode], CLIENT, BASE/f'{gui.name}.log')
        observe = scenario.monitor if local_lane else monitor
        observe(gui, (engine, server, client), record)
    finally:
        try:
            finish(client, gui/'stop', record)
            if client is not None:
                deadline = time.monotonic() + 25
                while time.monotonic() < deadline:
                    parked = state(record)
                    if parked['gear'] == 'N' and 0 <= parked['speed_kmh'] < .1 and parked['brake_at'] > 0:
                        record('parked', state=parked)
                        save(gui/'parked.json', parked)
                        safe_state(parked, local_lane)
                        break
                    time.sleep(.3)
                else:
                    raise RuntimeError('Failed to park')
        finally:
            try:
                if local_lane:
                    scenario.close(record)
            finally:
                finish(server, capture/'stop', record)


def save(path, data):
    partial = path.with_suffix('.tmp')
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    partial.replace(path)


def run_once(run, engine, version, scenario=None):
    gui = BASE/f'gui{run}'
    capture = BASE/'rgb'/f'live-{run}'
    if capture.exists() or gui.exists() or any(port_ready(p) for p in PORTS):
        raise RuntimeError('Session directory or service port occupied')
    if shutil.disk_usage(BASE).free < 4 * 1024**3:
        raise RuntimeError('Insufficient free disk space')
    gui.mkdir()
    capture.mkdir(parents=True)
    result = dict(run=run, passed=False, started=time.time(), version=version['sha256'])
    with (gui/'monitor.jsonl').open('x', encoding='utf-8') as stream:
        def record(event, **values):
            stream.write(json.dumps(dict(event=event, wall=time.time(), **values), ensure_ascii=False)+'\n')
            stream.flush()
        try:
            if source_version() != version:
                raise RuntimeError('Source or configuration changed before session')
            save(gui/'version.json', version)
            record('start', ac=check_power(), engine_pid=engine.pid, version=version['sha256'])
            drive(run, engine, gui, capture, record, scenario)
            result.update(replay(run) if scenario is None else scenario.evaluate(gui, capture))
            audit = launch([API, '-u', HERE/'audit_live.py', run], BASE, gui/'map.log')
            try:
                if audit.wait(timeout=100):
                    raise RuntimeError('Map audit failed')
            finally:
                stop_process(audit)
            lines = (gui/'map.log').read_text(encoding='utf-8', errors='replace').splitlines()
            audit_data = json.loads(next(line for line in lines if line.startswith('{"map":')))
            details = audit_data['runs'][run]
            save(gui/'audit.json', details)
            cover = details['coverage']
            if cover['expected'] != 86 or cover['outside_after_recheck'] or (scenario is None and cover['covered'] != 86):
                result['problems'].append('map coverage or off-road')
            if scenario is None and any(e['resumed_frame'] is None for e in details['stops']['events']):
                result['problems'].append('unrecovered stop')
            if scenario is not None:
                front = details['front']
                result['metrics']['front'] = front
                if front['junction_samples'] or front['outside_samples']:
                    result['problems'].append('front bumper crossed junction or road edge')
            if source_version() != version:
                result['problems'].append('source or configuration changed')
            if any(port_ready(p) for p in PORTS):
                result['problems'].append('service port not released')
            result['passed'] = not result['problems']
        except BaseException:
            result['failure'] = traceback.format_exc()
            raise
        finally:
            result['ended'] = time.time()
            save(gui/'result.json', result)
            print(run, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--lane-cases', help='Comma-separated local camera scenario names in run order')
    args = parser.parse_args()
    if any(not re.fullmatch('[A-Za-z0-9_-]+', name) for name in args.runs):
        parser.error('Invalid run id')
    if len(set(args.runs)) != len(args.runs):
        parser.error('Use different ids for each run')
    cases = [None] * len(args.runs)
    if args.lane_cases:
        from lane_scenarios import LaneScenario, CASES
        names = args.lane_cases.split(',')
        if len(names) != len(args.runs) or not set(names) <= CASES.keys():
            parser.error('Choose one case per id from ' + ', '.join(CASES))
        cases = [LaneScenario(name) for name in names]
    BASE.mkdir(parents=True, exist_ok=True)
    for path in [ENGINE, API, HERE/'run_server.py', HERE/'gui_run.py', HERE/'audit_live.py']:
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(port_ready(port) for port in (2000, *PORTS)):
        raise RuntimeError('CARLA ports occupied')
    check_power()
    version = source_version()
    failures = []
    engine = launch([ENGINE, '-d3d12', '-windowed', '-quality-level=Low', '-ResX=320', '-ResY=240',
                     '-fps=5', '-nosound', '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1600'],
                    ENGINE.parent, BASE/f'engine-{args.runs[0]}.log')
    try:
        deadline = time.monotonic()+180
        while not port_ready(2000):
            require_running(engine)
            if time.monotonic() > deadline:
                raise TimeoutError('Engine startup')
            time.sleep(.5)
        for run, scenario in zip(args.runs, cases):
            result = run_once(run, engine, version, scenario)
            if not result['passed']:
                failures.append(run)
                if scenario is None:
                    break
    finally:
        stop_process(engine)
        print('remaining ports', [p for p in (2000, *PORTS) if port_ready(p)], flush=True)
    if failures:
        raise RuntimeError(f'Failed sessions: {failures}')


if __name__ == '__main__':
    main()
