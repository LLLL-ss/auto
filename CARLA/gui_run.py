"""Run the actual Qt client, engage once and collect time-aligned evidence."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

from acceptance import BASE, CLIENT


def number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def lane_evidence(result):
    lane = result.lane_estimate
    fit = None
    if lane is not None:
        fit = dict(valid=bool(lane.valid), reason=lane.reason, left_rows=int(lane.left_rows),
                   right_rows=int(lane.right_rows), offset_m=number(lane.offset_m), slope=number(lane.slope),
                   quadratic=number(lane.quadratic), residual_m=number(lane.residual_m), extent_m=number(lane.extent_m))
    obstacles = []
    for item in result.obstacles:
        raw = item.detector_box
        obstacles.append(dict(track_id=int(item.track_id) if item.track_id is not None else None,
                              cls=item.cls, score=number(item.score), box=list(map(number, item.box)),
                              detector_box=list(map(number, raw)) if raw is not None else None,
                              detection_source=item.detection_source, in_corridor=bool(item.in_corridor), zone=item.zone,
                              road_cover=bool(getattr(item, 'carla_road_cover', False)),
                              distance_m=number(item.distance_m), distance_forward_m=number(item.distance_forward_m),
                              distance_lateral_m=number(item.distance_lateral_m), distance_source=item.distance_source,
                              distance_status=item.distance_status, distance_confidence=number(item.distance_confidence)))
    blocker = getattr(result, 'lane_blocker', None)
    return dict(lane=fit, obstacles=obstacles, blocker_index=int(blocker[0]) if blocker else None,
                blocker_distance_m=number(blocker[1]) if blocker else None)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--local-lane', action='store_true')
    parser.add_argument('--timeout', type=int, default=3000)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('Invalid run id')
    output = BASE / f'gui{args.run}'
    profile = Path(__file__).with_name('client_lane.yaml' if args.local_lane else 'client_carla.yaml')
    os.environ['QT_QPA_PLATFORM'] = 'windows'
    sys.path.insert(0, str(CLIENT))
    # Match ruralav.gui.app: load PyTorch's Windows DLLs before Qt loads its own.
    from ruralav import pipeline  # noqa: F401
    from ruralav.config import load_config
    from ruralav.vehicle.carla_status import parse_carla_status
    import main
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication, QDialog
    from ruralav.gui.main_window import MainWindow

    options = load_config(profile)['vehicle']
    transport = options['transport']
    if ((transport['kind'], transport['host'], transport['port'], transport['dry_run']) !=
            ('tcp', '127.0.0.1', 28002, False) or options['carla_navigation'] == args.local_lane
            or options['carla_local_lane'] != args.local_lane):
        raise RuntimeError('Expected a matching loopback CARLA profile')

    show = MainWindow.show
    on_frame = MainWindow._on_frame
    started = time.monotonic()
    clicked = False
    screenshots = set()
    errors = []

    def show_hidden(window):
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(1450, 910)
        show(window)
        timer = QTimer(window)
        timer.timeout.connect(lambda: sample(window, timer))
        timer.start(250 if args.local_lane else 500)

    def capture_frame(window, data):
        received = time.monotonic()
        on_frame(window, data)
        result = data['result']
        shown = data.get('display_result', result).vehicle_turn
        guidance = result.road_guidance
        turn = result.steering_wheel_turn
        snap = window.vehicle.link.snapshot() if window.vehicle.link else {}
        captured = result.lane_capture_time
        timing = {key: number(value) for key, value in result.timing_ms.items()
                  if key in ('detect', 'segment', 'road', 'plan', 'pipeline', 'motion', 'wiper')}
        event = dict(wall=time.time(), frame=int(result.frame_idx), video_s=number(result.t_s),
                     timing_ms=timing, proc_ms=number(data.get('proc_ms')), render_ms=number(data.get('render_ms')),
                     received_age_ms=number((received - captured) * 1000.) if captured is not None else None,
                     gui_ms=number((time.monotonic() - received) * 1000.), obstacle_count=len(result.obstacles),
                     state=result.advisory.state, reason=result.advisory.reason,
                     playing=data.get('playing'), engaged=snap.get('engaged'), mode=snap.get('mode'),
                     source=turn.source if turn else None, desired_deg=number(turn.angle_deg) if turn else None,
                     target_units=number(snap.get('steer_target')), sent_units=snap.get('steer'),
                     display_direction=shown.direction, display_left_deg=number(shown.angle_deg),
                     preview_left_m=number(guidance.target_y_m) if guidance and guidance.valid else None,
                     latency_ms=number(data.get('live_latency_ms')), dropped=data.get('live_dropped'))
        if args.local_lane:
            event.update(lane_evidence(result))
            event['brake'] = number(snap.get('brake'))
            signal = result.signal
            if signal is not None:
                event['signal'] = dict(state=signal.state, raw=signal.raw_state,
                    lamps=[dict(box=list(map(number, lamp.box)), score=number(lamp.score),
                                color=lamp.color, relevant=bool(lamp.relevant), shape=lamp.shape)
                           for lamp in signal.lamps])
        frames.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        if result.advisory.state in ('STOP', 'WAIT', 'LOST'):
            print('reason', result.frame_idx, result.advisory.state, result.advisory.reason, flush=True)

    def sample(window, timer):
        nonlocal clicked
        for dialog in QApplication.topLevelWidgets():
            if isinstance(dialog, QDialog) and dialog.isVisible():
                errors.append(dialog.windowTitle())
                dialog.reject()
        panel = window.vehicle
        snap = panel.link.snapshot() if panel.link else {}
        status = parse_carla_status(snap.get('last_reply', ''))
        playing = bool(getattr(window.worker, 'playing', False))
        elapsed = time.monotonic() - started
        stop = (output / 'stop').exists() or elapsed > args.timeout or errors or (status and status.hits)
        if not stop and not clicked and playing and snap.get('usable') and panel.auto_button.isEnabled():
            if status and (status.local_lane_ready if args.local_lane else status.route_valid):
                clicked = True
                print('engage', snap['last_reply'], flush=True)
                panel.auto_button.click()
                snap = panel.link.snapshot()
        snap.pop('events', None)
        samples.write(json.dumps(dict(snap, t=elapsed, wall=time.time(), playing=playing),
                                 ensure_ascii=False, default=str) + '\n')
        shown = getattr(window, '_carla_frame_status', '') or ''
        match = re.search(r'前轮([左右]) ([\d.]+)°', shown)
        shot = None
        if match and float(match[2]) > (2.0 if args.local_lane else 7.):
            shot = 'right' if match[1] == '右' else 'left'
        elif status and status.block == 'red' and status.speed_kmh == 0.:
            shot = 'red'
        elif clicked and status and status.speed_kmh is not None and status.speed_kmh > 4.:
            shot = 'start'
        elif 'start' in screenshots and snap.get('mode') in ('hold', 'estop'):
            shot = 'waiting'
        if shot and shot not in screenshots:
            window.grab().save(str(output / f'{shot}.png'))
            panel.grab().save(str(output / f'{shot}-panel.png'))
            screenshots.add(shot)
        if stop:
            timer.stop()
            window.close()

    MainWindow.show = show_hidden
    MainWindow._on_frame = capture_frame
    with (output / 'records.jsonl').open('x', encoding='utf-8', buffering=1) as samples, \
            (output / 'frames.jsonl').open('x', encoding='utf-8', buffering=1) as frames:
        code = main.main(['live', 'http://127.0.0.1:18080/video', '--speed', '10', '--no-record',
                          '--connect-vehicle', '--autoplay', '--config', str(profile)])
    if errors:
        raise RuntimeError(f'Unexpected Qt dialogs {errors}')
    return code


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(run())
