"""通过统一仿真入口验证实时画面视觉、导航或无导航跟线模式。客户端仅查状态，不开启自动输出。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from traffic import start
from traffic.ambient import DEFAULT_VEHICLES, DEFAULT_WALKERS
from traffic.vision_check import camera_display, parked_measurement

CLIENT = start.PROJECT / '01_软件' / 'rural_av_sim'
ENTRY = '启动软件.cmd'
MODE_ARGUMENTS = {'full': ['--route'], 'vision': []}
PORTS = (2000, 2001, 2002, 8000, 18080, 28002, 28090)
COMMAND_PORT = 28002


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def event(stream, kind, **payload):
    stream.write(json.dumps(dict(event=kind, wall=time.time(), **payload),
                            ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def read_events(file):
    if not file.exists():
        return []
    rows = []
    with file.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.endswith('\n'):
                raise ValueError(f'Truncated observation in {file}')
            rows.append(json.loads(line))
    return rows


class SmokeRuntime(start.Runtime):
    """Observe normal startup. Replace only the Qt entry script with a logging wrapper."""
    def __init__(self, args):
        super().__init__()
        self.folder = Path(os.environ['RURALAV_ENTRY_SMOKE']).resolve()
        expected = 'vision' if args.live_vision else 'full'
        if (not args.no_browser or not args.offscreen or self.folder.name != expected
                or not (self.folder / 'request.json').is_file()):
            raise RuntimeError('Invalid smoke session')
        self.start_time = self.clock()
        self.last_state = -math.inf
        self.log = (self.folder / 'session.jsonl').open('x', encoding='utf-8', buffering=1)
        self.record('launcher', mode=expected, pid=os.getpid(), args=vars(args))

    def _spawn(self, command, **kwargs):
        if Path(command[1]).name == 'main.py':
            self.record('qt_command', command=command)
            command = [command[0], '-B', '-u', str(Path(__file__).resolve()), '--probe', *command[2:]]
        return super()._spawn(command, **kwargs)

    def record(self, kind, **data):
        event(self.log, kind, **data)
        if kind == 'traffic' and self.clock() - self.last_state >= 1.:
            self.last_state = self.clock()
            state = self.state()
            event(self.log, 'state', state=state)
            if state.get('gear') != 'N' or state.get('speed_kmh', 1.) >= .1 or state.get('collision_count'):
                raise RuntimeError('Ego did not remain parked')
        if kind == 'stopped' and data['name'] == 'CARLA':
            self.log.close()


def probe(argv):
    """Run the application's own CLI, observing raw images before display and Qt delivery."""
    folder = Path(os.environ['RURALAV_ENTRY_SMOKE']).resolve()
    request = json.loads((folder / 'request.json').read_text(encoding='utf-8'))
    local = request['mode'] != 'full'
    vision = local
    profile = HERE.parent / start.client_profile(local, vision)
    if argv != ['live', 'http://127.0.0.1:18080/video', *([] if vision else ['--speed', '10']), '--no-record',
                '--connect-vehicle', '--autoplay', '--config', str(profile)]:
        raise RuntimeError('Unexpected client command')
    os.environ['QT_QPA_PLATFORM'] = 'windows'
    sys.path.insert(0, str(CLIENT))
    from ruralav import config, pipeline  # noqa: F401  Load PyTorch DLLs before Qt
    from ruralav.config import load_config
    from ruralav.vehicle.carla_status import parse_carla_status
    from ruralav.gui.main_window import MainWindow
    from ruralav.gui.worker import PlaybackWorker
    import main
    import cv2
    from PyQt5.QtCore import QTimer, Qt
    from PyQt5.QtWidgets import QApplication, QDialog

    options = load_config(profile)['vehicle']
    cfg = options['transport']
    if ((cfg['kind'], cfg['host'], cfg['port'], cfg['dry_run']) != ('tcp', '127.0.0.1', 28002, False)
            or options.get('carla_live_vision', False) != vision
            or options['carla_local_lane'] != local or options['carla_navigation'] == local):
        raise RuntimeError('The profile is not a matching loopback CARLA configuration')
    show, on_frame, emit = MainWindow.show, MainWindow._on_frame, PlaybackWorker._emit
    first = None
    started = time.monotonic()
    failures = []
    received = {}

    def raw(worker, *args, **kwargs):
        image, result, _ = worker.last
        if worker.live and worker.carla_live and image is not None:
            if vision and (not parked_measurement(result, worker.pipe.speed)
                           or any(getattr(image, key, None) is not None
                                  for key in ('carla_path', 'carla_traffic'))):
                failures.append('Invalid parked speed sample or annotated camera input')
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            received[int(result.frame_idx)] = (list(image.shape), digest)
            if not (folder / 'rgb.png').is_file() and worker.playing:
                (folder / 'rgb.png').write_bytes(cv2.imencode('.png', image)[1].tobytes())
        return emit(worker, *args, **kwargs)

    def status(window):
        link = window.vehicle.link
        snap = link.snapshot() if link else {}
        reply = snap.get('last_reply', '')
        vehicle = parse_carla_status(reply)
        # Route preview availability is checked separately in the service snapshot.
        matched = bool(vehicle and vehicle.local_lane_ready and vehicle.vision_tl14)
        return dict(reply=reply, matched=matched, engaged=snap.get('engaged'), usable=snap.get('usable'),
                    failed=snap.get('failed'), status_frame=vehicle.frame if vehicle else None,
                    vehicle_log=snap.get('log_path'), checked=window.vehicle.auto_button.isChecked())

    def delivered(window, data):
        nonlocal first
        on_frame(window, data)
        fid = int(data['result'].frame_idx)
        shape, sha = received.get(fid, (None, None))
        info = status(window)
        working = bool(data.get('playing') and (not data['image'].isNull() if data['image'] is not None
                                               else data.get('analysis_frame') is not None))
        result = data['result']
        turn = result.steering_wheel_turn
        if vision and (window.worker.lane_follower is not None or window.worker.pipe.local_camera is not None
                       or window._carla_preview is not None or window._vision_preview is None
                       or window._vision_preview.navigation or not camera_display(result, data['display_result'])
                       or not info['matched'] or not (0 <= data['display_result'].carla_speed_kmh < .1)
                       or any(o.distance_source == 'carla_actor' for o in result.obstacles)):
            failures.append(
                'Unexpected simulator-only perception or renderer: '
                f'lane_follower={window.worker.lane_follower is not None}, '
                f'local_camera={window.worker.pipe.local_camera is not None}, '
                f'route_preview={window._carla_preview is not None}, '
                f'camera_preview={window._vision_preview is not None}, '
                f'navigation={getattr(window._vision_preview, "navigation", None)}, '
                f'camera_display={camera_display(result, data["display_result"])}, matched={info["matched"]}, '
                f'speed={result.prediction.speed_source}, '
                f'actor_range={any(o.distance_source == "carla_actor" for o in result.obstacles)}')
        event(stream, 'frame', **info, frame=fid, shape=shape, sha256=sha, playing=working,
              grabbed=data.get('live_grabbed'), dropped=data.get('live_dropped'), latency_ms=data.get('live_latency_ms'),
              source=turn.source if turn else None, valid=bool(turn and turn.valid),
              state=result.advisory.state, obstacles=len(result.obstacles),
              display_fps=window._live_preview.fps(time.perf_counter()) if window._live_preview else None,
              analysis_fps=data.get('fps'), camera_fps=data.get('live_capture_fps'), segmenter=window.meta['info']['segmenter'])
        if vision and working and turn and turn.valid and not (folder / 'visual-steering.png').exists():
            window.grab().save(str(folder / 'visual-steering.png'))
        if first is None and working and info['matched'] and info['usable'] and shape == [480, 640, 3]:
            first = time.monotonic()
            window.grab().save(str(folder / 'gui.png'))

    def tick(window, timer):
        for dialog in QApplication.topLevelWidgets():
            if isinstance(dialog, QDialog) and dialog.isVisible():
                failures.append('Unexpected dialog ' + dialog.windowTitle())
                dialog.reject()
        info = status(window)
        event(stream, 'status', **info)
        if info['checked'] or info['engaged']:
            failures.append('Automatic output engaged')
        now = time.monotonic()
        if now - started > 150. + request['seconds']:
            failures.append('Qt camera timeout')
        if failures or (folder / 'stop').exists() or (first is not None and now-first >= request['seconds']):
            timer.stop()
            event(stream, 'close', errors=failures)
            window.close()

    def hidden(window):
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(1450, 910)
        show(window)
        timer = QTimer(window)
        timer.timeout.connect(lambda: tick(window, timer))
        timer.start(250)

    with (folder / 'gui.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
        event(stream, 'start', pid=os.getpid(), argv=argv)
        history_path = config.vehicle_history_path
        config.vehicle_history_path = lambda: folder / 'vehicle_history.json'
        MainWindow.show, MainWindow._on_frame, PlaybackWorker._emit = hidden, delivered, raw
        try:
            code = main.main(argv)
            event(stream, 'exit', code=code)
        finally:
            config.vehicle_history_path = history_path
            MainWindow.show, MainWindow._on_frame, PlaybackWorker._emit = show, on_frame, emit
    return code or int(bool(failures))


def occupied():
    ports = {f'tcp/{p}': sorted(pids) for p, pids in start.listener_owners(PORTS).items()}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            test.bind(('127.0.0.1', COMMAND_PORT))
        except OSError:
            ports['udp/28002'] = 'busy'
    return ports


def evaluate(gui, session, commands, *, seconds, mode, ports, exit_code):
    problems = []
    delivered = [g for g in gui if g['event'] == 'frame']
    frames = [g for g in delivered if g['playing'] and g['matched'] and g['usable']
              and g['shape'] == [480, 640, 3] and g['sha256'] and g['engaged'] is False
              and g.get('latency_ms') is not None and 0 <= g['latency_ms'] <= 600.]
    status = [g for g in gui if g['event'] in ('frame', 'status')]
    duration = frames[-1]['wall'] - frames[0]['wall'] if frames else 0.
    unique = len({r['sha256'] for r in frames})
    if (len(frames) < len(delivered) * .95 or len({r['frame'] for r in frames}) < 10
            or unique < 3 or duration < seconds * .8
            or len({r['status_frame'] for r in frames if r['status_frame'] is not None}) < 5):
        problems.append('Insufficient distinct live camera frames, replies or observation time')
    if (any(r['checked'] or r['engaged'] or r['failed'] for r in status)
            or len(commands) < 5 or any(command != 'AT+STA' for command in commands)):
        problems.append('Default output was not proven status-only')
    states = [s['state'] for s in session if s['event'] in ('ready', 'state')]
    if (len(states) < 3 or any(s['gear'] != 'N' or s['speed_kmh'] >= .1 or s['collision_count']
                               or not s['backend_ok'] or s['mode'] != 'CARLA' or s['local_lane'] != (mode != 'full')
                               or s['route_enabled'] != (mode == 'full') for s in states)
            or states[-1]['frame_sequence'] <= states[0]['frame_sequence']):
        problems.append('Service health, camera progress, mode or neutral gear check failed')
    samples = [s for s in session if s['event'] == 'traffic' and frames
               and frames[0]['wall'] <= s['wall'] <= frames[-1]['wall']]
    tracks = {}
    for sample in samples:
        for actor in sample['sample']['actors']:
            if actor['alive']:
                tracks.setdefault((actor['kind'], actor['id']), []).append(actor)
    motion = {}
    for kind, count, threshold in [('vehicle', DEFAULT_VEHICLES, 3.), ('walker', DEFAULT_WALKERS, 1.)]:
        subset = [track for (k, _), track in tracks.items() if k == kind]
        moving = sum(len(track) >= .9 * len(samples) and
                     track[-1]['distance_m'] - track[0]['distance_m'] >= threshold and
                     max(a['speed_mps'] for a in track) > .1 for track in subset)
        motion[kind] = dict(seen=len(subset), moving=moving, required=count // 2)
        if (len(samples) < 5 or len(subset) != count or moving < count // 2
                or any(len(track) < .95 * len(samples) for track in subset)):
            problems.append(f'Insufficient {kind} motion during active GUI playback')
    launched = [s['name'] for s in session if s['event'] == 'launch']
    stopped = [s['name'] for s in session if s['event'] == 'stopped']
    exits = {s['name']: s['code'] for s in session if s['event'] == 'stopped'}
    if (exit_code or ports or launched != ['CARLA', '车载服务端', '识别客户端'] or stopped != launched[::-1]
            or exits.get('识别客户端') != 0 or exits.get('车载服务端') != 0
            or [s['unresolved'] for s in session if s['event'] == 'removed'] != [[]]
            or [s['errors'] for s in gui if s['event'] == 'close'] != [[]]
            or [s['code'] for s in gui if s['event'] == 'exit'] != [0]):
        problems.append('Process exit, cleanup or port release check failed')
    return dict(mode=mode, passed=not problems, problems=problems, frames=len(frames), delivered=len(delivered), distinct_rgb=unique,
                duration_s=round(duration, 3), traffic=motion, tx=len(commands), exit_code=exit_code,
                processes=exits, remaining_ports=ports)


def run_entry(mode, folder, seconds):
    if occupied():
        raise RuntimeError('Simulation ports in use. No new engine will be started.')
    folder.mkdir()
    arguments = ['--carla', *MODE_ARGUMENTS[mode], '--no-browser']
    write(folder / 'request.json', dict(mode=mode, seconds=seconds, entry=ENTRY, arguments=arguments))
    env = dict(os.environ, RURALAV_ENTRY_SMOKE=str(folder), PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = subprocess.SW_HIDE
    command = [os.environ.get('COMSPEC', 'cmd.exe'), '/d', '/c', ENTRY, *arguments]
    job = start.ProcessJob()
    proc = None
    try:
        with (folder / 'console.log').open('xb') as console:
            proc = subprocess.Popen(command, cwd=start.PROJECT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=console, stderr=subprocess.STDOUT, startupinfo=info,
                                    creationflags=subprocess.CREATE_NEW_CONSOLE)
            job.attach(proc)
            code = proc.wait(timeout=480. + seconds)
    finally:
        if proc and proc.poll() is None:
            (folder / 'stop').touch()
            try:
                proc.wait(timeout=25.)
            except subprocess.TimeoutExpired:
                pass
        job.close()
    deadline = time.monotonic() + 15.
    while (ports := occupied()) and time.monotonic() < deadline:
        time.sleep(.25)
    gui = read_events(folder / 'gui.jsonl')
    session = read_events(folder / 'session.jsonl')
    logs = {Path(r['vehicle_log']).resolve() for r in gui if r.get('vehicle_log')}
    commands = []
    if len(logs) == 1:
        source = logs.pop()
        if source.is_file() and source.parent == (start.PROJECT / '测试&运行缓存/运行数据/vehicle_logs').resolve():
            destination = folder / 'vehicle.csv'
            shutil.copyfile(source, destination)
            with destination.open(encoding='utf-8-sig', newline='') as stream:
                commands = [r['command'] for r in csv.DictReader(stream) if r['event'] == 'TX']
    result = evaluate(gui, session, commands, seconds=seconds, mode=mode, ports=ports, exit_code=code)
    write(folder / 'result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['both', *MODE_ARGUMENTS], default='both')
    parser.add_argument('--standard', action='store_true', help=argparse.SUPPRESS)  # old CLI alias
    parser.add_argument('--seconds', type=int, default=25, help='首帧就绪后观察秒数，至少 10 秒')
    parser.add_argument('--output', type=Path, help='本次记录目录，须为新目录')
    args = parser.parse_args(argv)
    if args.seconds < 10:
        parser.error('Observe at least ten seconds')
    folder = args.output or start.sim.CAPTURE_ROOT / (time.strftime('entry-smoke-%Y%m%d-%H%M%S-') + str(os.getpid()))
    folder = folder.resolve()
    folder.mkdir(parents=True)
    print(folder, flush=True)
    results = []
    for mode in (MODE_ARGUMENTS if args.mode == 'both' else [args.mode]):
        try:
            result = run_entry(mode, folder / mode, args.seconds)
        except Exception:
            result = dict(mode=mode, passed=False, error=traceback.format_exc(), remaining_ports=occupied())
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        write(folder / 'summary.json', results)
        if result['remaining_ports']:
            break
    return int(not all(r['passed'] for r in results))


if __name__ == '__main__':
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == '--probe':
        raise SystemExit(probe(sys.argv[2:]))
    raise SystemExit(main())
