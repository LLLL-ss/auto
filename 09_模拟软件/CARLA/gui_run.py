"""Run the actual Qt client, engage once and collect time-aligned evidence."""
from __future__ import annotations

import argparse
import http.client
import json
import math
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acceptance import BASE, CLIENT
from run_acceptance import read_state, safe_state
from traffic.vision_check import camera_display


def _close_capture(window, clicked, local_lane, errors):
    """Keep the link open until the simulator confirms parking, after the last sample."""
    try:
        if not clicked:
            return
        link = window.vehicle.link
        if link is None:
            raise RuntimeError('Vehicle link lost before shutdown')
        link.set_auto(False, 'CARLA 验收结束')
        # The final update() can still be queued when this Qt callback starts.
        # Flush that frame only, without dispatching timers or control callbacks.
        try:
            preview = getattr(window, '_carla_preview', None)
            if (preview is not None and preview.current and preview.current[0] > preview.last_painted
                    and preview.timer.isActive() and window.view.isVisible()):
                window.view.repaint()
        except Exception as exc:
            errors.append(f'CARLA final preview failed: {exc}')
        if not link.wait_idle(4.):
            raise TimeoutError('Parking commands still pending')

        # wait_idle only confirms local transmission. Closing TCP with an unread
        # reply can discard the last gear change. /state reads the adapter directly
        # and does not reset its watchdog. The link thread keeps running normally.
        deadline = time.monotonic() + 8.
        fault_recorded = False
        while time.monotonic() < deadline:
            try:
                data = read_state()
            except (OSError, http.client.HTTPException, ValueError) as exc:
                print(f'CARLA shutdown state read failed: {exc}', flush=True)
            else:
                if not fault_recorded:
                    try:
                        safe_state(data, local_lane)
                    except RuntimeError as exc:
                        # Keep the fault even if a later heartbeat clears the flag.
                        errors.append(f'CARLA shutdown failed: {exc}')
                        fault_recorded = True
                if (data['gear'] == 'N' and data['throttle_at'] == 254 and data['brake_at'] > 0
                        and 0 <= data['speed_kmh'] < .1):
                    if link.snapshot()['connection'] != 'online':
                        raise RuntimeError('Vehicle link lost during shutdown')
                    print(f"CARLA parked before disconnect: G=N V={data['speed_kmh']} "
                          f"X={data['brake_at']} Y={data['throttle_at']}", flush=True)
                    return
            time.sleep(.1)
        raise TimeoutError('CARLA did not confirm neutral, released throttle, brake and standstill')
    except Exception as exc:
        # Never let an exception escape the Qt callback. run() reports it after cleanup.
        errors.append(f'CARLA shutdown failed: {exc}')
    finally:
        window.close()


def number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _write_screenshot(image, path):
    """Encode a detached QImage off the GUI thread and publish a complete PNG."""
    import cv2
    import numpy as np
    from PyQt5.QtGui import QImage

    if image.isNull():
        raise OSError(f'Empty screenshot: {path}')
    # Qt's straight-alpha ARGB32 is BGRA in memory on Windows.
    frame = image.convertToFormat(QImage.Format_ARGB32)
    data = frame.constBits().asstring(frame.byteCount())
    bgra = np.frombuffer(data, np.uint8).reshape(frame.height(), frame.bytesPerLine() // 4, 4)
    ok, encoded = cv2.imencode('.png', bgra[:, :frame.width()], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f'Could not encode screenshot: {path}')
    temporary = path.with_suffix('.png.tmp')
    try:
        temporary.write_bytes(encoded)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class _Screenshots:
    """One worker for the five possible window/panel pairs in a run."""

    def __init__(self, output):
        self.output = output
        self.pending = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='carla-screenshot')

    def capture(self, widget, name):
        # QWidget and QPixmap belong to the GUI thread. Only a deep copy of
        # the pixels may outlive this callback and the window itself.
        image = widget.grab().toImage().copy()
        self.pending.append(self.pool.submit(_write_screenshot, image, self.output / name))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pool.shutdown(wait=True)
        if exc_type is None:
            for future in self.pending:
                future.result()


def lane_evidence(result):
    lane = result.lane_estimate
    fit = None
    if lane is not None:
        fit = dict(valid=bool(lane.valid), reason=lane.reason, left_rows=int(lane.left_rows),
                   right_rows=int(lane.right_rows), offset_m=number(lane.offset_m), slope=number(lane.slope),
                   quadratic=number(lane.quadratic), residual_m=number(lane.residual_m), extent_m=number(lane.extent_m),
                   left_continuous_m=number(lane.left_continuous_m), right_continuous_m=number(lane.right_continuous_m))
    obstacles = []
    for item in result.obstacles:
        raw = item.detector_box
        obstacles.append(dict(track_id=int(item.track_id) if item.track_id is not None else None,
                              cls=item.cls, score=number(item.score), box=list(map(number, item.box)),
                              detector_box=list(map(number, raw)) if raw is not None else None,
                              detection_source=item.detection_source, in_corridor=bool(item.in_corridor), zone=item.zone,
                              road_cover=bool(item.carla_road_cover), carla_road_cover=bool(item.carla_road_cover),
                              edge_flank=bool(item.edge_flank), lane_outside=bool(item.lane_outside),
                              observation_age_s=number(item.observation_age_s),
                              distance_m=number(item.distance_m), distance_forward_m=number(item.distance_forward_m),
                              distance_lateral_m=number(item.distance_lateral_m), distance_source=item.distance_source,
                              distance_status=item.distance_status, distance_confidence=number(item.distance_confidence)))
    index = result.advisory.blocker_index
    distance = None
    if index is not None:
        item = obstacles[index]
        distance = item['distance_forward_m']
        if distance is None:
            distance = item['distance_m']
    return dict(lane=fit, obstacles=obstacles, blocker_index=index,
                blocker_distance_m=distance, blocker_kind=result.advisory.blocker_kind)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--local-lane', action='store_true')
    mode.add_argument('--live-vision', action='store_true')
    parser.add_argument('--timeout', type=int, default=3000)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('Invalid run id')
    output = BASE / f'gui{args.run}'
    args.local_lane = args.local_lane or args.live_vision
    args.live_vision = args.live_vision or args.local_lane
    os.environ['QT_QPA_PLATFORM'] = 'windows'
    sys.path.insert(0, str(CLIENT))
    # Match ruralav.gui.app: load PyTorch's Windows DLLs before Qt loads its own.
    from ruralav import pipeline  # noqa: F401
    from ruralav.config import load_config
    from ruralav.carla_session import client_profile
    profile = Path(__file__).with_name(client_profile(args.local_lane, args.live_vision))
    from ruralav.vehicle.carla_status import parse_carla_status
    import main
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication, QDialog
    from ruralav.gui.main_window import MainWindow

    options = load_config(profile)['vehicle']
    transport = options['transport']
    if ((transport['kind'], transport['host'], transport['port'], transport['dry_run']) !=
            ('tcp', '127.0.0.1', 28002, False) or options['carla_navigation'] == args.local_lane
            or options['carla_local_lane'] != args.local_lane
            or options.get('carla_live_vision', False) != args.live_vision):
        raise RuntimeError('Expected a matching loopback CARLA profile')

    show = MainWindow.show
    on_frame = MainWindow._on_frame
    started = time.monotonic()
    clicked = False
    started_playback = False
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
        nonlocal started_playback
        start_this_frame = (not started_playback and window.worker is not None
                            and not window.worker.playing)
        # Clear this before entering MainWindow._on_frame so its ordinary
        # single-shot autoplay path cannot enqueue a second toggle behind the
        # explicit play command below.
        if start_this_frame:
            window.autoplay_live = False
        received = time.monotonic()
        on_frame(window, data)
        # This harness replaces MainWindow._on_frame with this wrapper before
        # Qt connects the signal.  In some PyQt builds the nested call loses
        # QObject.sender(), so MainWindow's normal autoplay single-shot is
        # skipped.  Start exactly once here as a fallback.  It only changes
        # the acceptance harness and still goes through the normal toggle
        # path, including the preview timer and vehicle hold handling.
        if start_this_frame:
            started_playback = True
            preview = getattr(window, '_live_preview', None)
            if preview is not None:
                preview.play()
            # Send directly after the initial frame has been accepted.  The
            # normal UI helper can intentionally ignore commands while the
            # loading flag is being cleared, which would leave acceptance
            # parked forever even though the stream is healthy.
            window.worker.send("play")
        result = data['result']
        shown = data.get('display_result', result).vehicle_turn
        guidance = result.road_guidance
        turn = result.steering_wheel_turn
        snap = window.vehicle.link.snapshot() if window.vehicle.link else {}
        captured = result.lane_capture_time
        timing = {key: number(value) for key, value in result.timing_ms.items()
                  if key in ('detect', 'segment', 'road', 'plan', 'pipeline', 'motion', 'wiper',
                             'road_scan', 'road_track', 'road_preview', 'preview_fit', 'guidance',
                              'refinement', 'refinement_attempted', 'refinement_adopted', 'ranging')}
        event = dict(wall=time.time(), frame=int(result.frame_idx), video_s=number(result.t_s),
                     timing_ms=timing, proc_ms=number(data.get('proc_ms')), render_ms=number(data.get('render_ms')),
                     received_age_ms=number((received - captured) * 1000.) if captured is not None else None,
                     gui_ms=number((time.monotonic() - received) * 1000.), obstacle_count=len(result.obstacles),
                     state=result.advisory.state, reason=result.advisory.reason,
                     playing=data.get('playing'), engaged=snap.get('engaged'), mode=snap.get('mode'),
                     source=turn.source if turn else None, desired_deg=number(turn.angle_deg) if turn else None,
                     target_units=number(snap.get('steer_target')), sent_units=snap.get('sent_steer', snap.get('steer')),
                     reported_units=snap.get('steer'),
                     display_direction=shown.direction, display_left_deg=number(shown.angle_deg),
                     preview_left_m=number(guidance.target_y_m) if guidance and guidance.valid else None,
                     latency_ms=number(data.get('live_latency_ms')), dropped=data.get('live_dropped'))
        overlay = data.get('display_result', result).road_guidance
        event.update(camera_fps=number(data.get('live_capture_fps')), analysis_fps=number(data.get('fps')),
                     preview_text=window.time_label.text(), overlay=overlay.source if overlay else None,
                     actor_ranges=sum(o.distance_source == 'carla_actor' for o in result.obstacles),
                     stop_gap_m=number(result.signal.stop.distance_m) if result.signal and result.signal.stop else None)
        # Keep the decision boundary auditable in CARLA captures.  These fields
        # describe the shared perception/planning result and do not alter
        # control behavior.
        if guidance is not None:
            event.update(guidance_valid=bool(guidance.valid),
                         guidance_reason=guidance.reason,
                         guidance_confidence=number(guidance.confidence),
                         guidance_age_s=number(guidance.observation_age_s),
                         guidance_length_m=number(guidance.distance_m),
                         guidance_anchored=bool(guidance.vehicle_anchored),
                         guidance_near_connected=bool(guidance.near_connected),
                         guidance_pavement_unverified=bool(guidance.pavement_unverified),
                         guidance_speed_mps=number(guidance.speed_mps),
                         guidance_target_x_m=number(guidance.target_x_m),
                         guidance_target_y_m=number(guidance.target_y_m))
        prediction = result.prediction
        if prediction is not None:
            event.update(prediction_valid=bool(prediction.valid),
                         prediction_source=prediction.source,
                         prediction_confidence=number(prediction.confidence),
                         prediction_speed_mps=number(prediction.speed_mps),
                         prediction_raw_speed_mps=number(prediction.raw_speed_mps),
                         prediction_yaw_rate=number(prediction.yaw_rate_deg_s),
                         prediction_yaw_std=number(prediction.yaw_rate_std_deg_s),
                         prediction_motion_status=prediction.motion_observation_status,
                         prediction_motion_age=number(prediction.motion_observation_age_s),
                         prediction_wiper_guard=bool(prediction.wiper_guard_active))
        event.update(road_status=getattr(result.road, 'status', None),
                     road_confidence=number(getattr(result.road, 'confidence', None)),
                     steer_front_wheel=number(getattr(result.steer, 'front_wheel_deg', None)),
                     steer_status=getattr(result.steer, 'status', None),
                     steer_note=getattr(result.steer, 'note', None))
        event.update(lane_evidence(result))
        event['brake'] = number(snap.get('brake'))
        signal = result.signal
        if signal is not None:
            event['signal'] = dict(state=signal.state, raw=signal.raw_state,
                lamps=[dict(box=list(map(number, lamp.box)), score=number(lamp.score),
                            color=lamp.color, relevant=bool(lamp.relevant), shape=lamp.shape)
                       for lamp in signal.lamps])
        if turn is not None:
            # Keep the shared steering estimator's decision auditable.  These
            # values are telemetry only and are deliberately not fed back into
            # the controller or given CARLA-specific semantics.
            event.update(steering_valid=bool(turn.valid),
                         steering_status=turn.status,
                         steering_note=turn.note,
                         steering_confidence=number(turn.confidence),
                         steering_raw_angle=number(turn.raw_angle_deg),
                         steering_filter_target=number(turn.filter_target_deg),
                         steering_vehicle_target=number(turn.vehicle_target_deg),
                         steering_corridor_source=turn.corridor_source,
                         steering_corridor_curvature=number(turn.corridor_curvature_1pm),
                         steering_corridor_lookahead=number(turn.corridor_lookahead_m))
        if args.live_vision:
            event.update(speed_source=result.prediction.speed_source,
                         visual_frame=camera_display(result, data['display_result']),
                         segmenter=window.meta['info']['segmenter'], road=result.road.status,
                         steering_note=turn.note if turn else None)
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
            if status and status.local_lane_ready and status.vision_tl14:
                if args.live_vision and (window.worker.lane_follower is not None or window.worker.pipe.local_camera is not None
                                         or window._carla_preview is not None):
                    errors.append('Unexpected controller for real-time vision')
                    return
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
        if args.live_vision and status and status.wheel_deg is not None and abs(status.wheel_deg) > 1.:
            shot = 'right' if status.wheel_deg > 0 else 'left'
        elif match and float(match[2]) > (2.0 if args.local_lane else 7.):
            shot = 'right' if match[1] == '右' else 'left'
        elif status and status.block == 'red' and status.speed_kmh == 0.:
            shot = 'red'
        elif clicked and status and status.speed_kmh is not None and status.speed_kmh > 4.:
            shot = 'start'
        elif 'start' in screenshots and snap.get('mode') in ('hold', 'estop'):
            shot = 'waiting'
        if shot and shot not in screenshots:
            try:
                writer.capture(window, f'{shot}.png')
                writer.capture(panel, f'{shot}-panel.png')
                screenshots.add(shot)
            except Exception as exc:
                # Python exceptions escaping a Qt callback can abort the client.
                errors.append(f'Capture {shot} failed: {exc}')
                stop = True
        if stop:
            timer.stop()
            _close_capture(window, clicked, args.local_lane, errors)

    MainWindow.show = show_hidden
    MainWindow._on_frame = capture_frame
    with _Screenshots(output) as writer, \
            (output / 'records.jsonl').open('x', encoding='utf-8', buffering=1) as samples, \
            (output / 'frames.jsonl').open('x', encoding='utf-8', buffering=1) as frames:
        code = main.main(['live', 'http://127.0.0.1:18080/video',
                          *([] if args.live_vision else ['--speed', '10']), '--no-record',
                          '--connect-vehicle', '--autoplay', '--config', str(profile)])
    if errors:
        raise RuntimeError(f'Qt capture errors: {errors}')
    return code


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(run())
