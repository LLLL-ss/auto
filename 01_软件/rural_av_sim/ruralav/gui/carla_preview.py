"""Render synchronized camera analyses asynchronously for the main video surface."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import math
import sys
import time

import cv2
import numpy as np
from PyQt5.QtCore import QEvent, QObject, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QImage

from ..types import FrameResult, RoadGeometry, SteeringOutput
from ..viz import preview_boxes
from ..viz.render import Renderer, _live_view, _route_overlay


def _display_image(pixels):
    """Detach BGR pixels and convert to Qt's native format in a single pass."""
    height, width = pixels.shape[:2]
    if sys.byteorder != 'little':
        pixels = np.ascontiguousarray(pixels)
        image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format_BGR888)
        return image.convertToFormat(QImage.Format_RGB32)
    # RGB32 is stored as BGRA bytes on little-endian systems. Write directly
    # to Qt-owned memory so the producer can release or reuse its array.
    image = QImage(width, height, QImage.Format_RGB32)
    bits = image.bits()
    bits.setsize(image.byteCount())
    target = np.frombuffer(bits, np.uint8).reshape(height, width, 4)
    cv2.cvtColor(pixels, cv2.COLOR_BGR2BGRA, dst=target)
    return image


@dataclass(frozen=True)
class _Sample:
    clock: float
    frame: np.ndarray
    result: FrameResult
    proc_ms: float

    def render(self, renderer, layers, navigation, aspect=None):
        h, w = self.frame.shape[:2]
        pixels = renderer.draw(self.frame, self.result, layers, self.proc_ms, aspect or w / h)
        return self, _display_image(pixels)


class CarlaPreview(QObject):
    _camera_ready = pyqtSignal()
    analysis_only = False
    raw_camera = False
    MAX_AGE = .200
    INSET_MAX_AGE = 2.

    def __init__(self, window, navigation):
        super().__init__(window)
        self.window = window
        self.navigation = navigation
        # Renderer caches its own tint buffer and text painter. Never share them across threads.
        self.renderer = Renderer(window.cfg)
        self._inset_renderer = Renderer(window.cfg)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='carla-inset')
        self._drawing = self._pending = self._snapshot = None
        self._discard_drawing = False
        self._latest = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        # Capture can wake the GUI directly. Keep a timer for overlay expiry,
        # inset completion and frames that arrive before the previous paint.
        self._wake_source = None
        self._camera_ready.connect(self._on_camera_ready, Qt.QueuedConnection)
        self.timer.setInterval(8)
        self.timer.timeout.connect(self.refresh)
        self.current = None
        self.analysis = None
        self.analysis_count = 0
        self.overlay = False
        self._boxes_until = 0.
        self._vehicles = preview_boxes.PreviewVehicles()
        self.painted = deque(maxlen=60)
        self.last_painted = 0
        self.paint_count = 0
        self._paint_deadline = 0.
        self.last_delay = math.nan
        self.last_label = 0.
        self._camera_visible = False
        self._was_opaque = window.view.testAttribute(Qt.WA_OpaquePaintEvent)
        self.window.view.installEventFilter(self)
        self.window.view.set_realtime_preview(True)

    def _set_camera_visible(self, visible):
        # A live RGB32 image covers the full view. Skip painting the parent
        # underneath it, but restore normal background painting for fitted images.
        if self._camera_visible != visible:
            self._camera_visible = visible
            self.window.view.setAttribute(Qt.WA_OpaquePaintEvent, visible or self._was_opaque)

    @pyqtSlot()
    def _on_camera_ready(self):
        if self.timer.isActive():
            self.refresh()

    def _stop_preview(self):
        self.timer.stop()
        self._boxes_until = 0.
        self._vehicles = preview_boxes.PreviewVehicles()
        if self._wake_source is not None:
            self._wake_source.set_preview_wakeup(None)
            self._wake_source = None
        self._set_camera_visible(False)

    def close(self):
        self._stop_preview()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._drawing = self._pending = None
        self.window.view.set_analysis_inset(None)
        self.window.view.removeEventFilter(self)
        self.window.view.set_realtime_preview(False)
        self.deleteLater()

    def play(self):
        self.painted.clear()
        self._paint_deadline = 0.
        self.last_delay = math.nan
        self.window.view.set_realtime_preview(True)
        if self._snapshot:
            self._show_analysis()
        self.timer.start()
        source = getattr(self.window.worker, 'src', None)
        if (not self.analysis_only and hasattr(source, 'set_preview_wakeup')
                and source is not self._wake_source):
            self._wake_source = source
            source.set_preview_wakeup(self._camera_ready.emit)

    def pause(self):
        self._stop_preview()
        if self._drawing:
            self._drawing.cancel()
        self._drawing = self._pending = None
        self.window.view.set_analysis_inset(None)
        self.window.view.set_realtime_preview(False)
        self.painted.clear()
        self.window.btn_play.setText('开始 (空格)')
        if self._snapshot:
            self._latest = self._snapshot[0]
            self._show_paused()
        elif self.current:
            self.window.time_label.setText(f'已暂停  相机帧 {self.current[0]}')

    def eventFilter(self, watched, event):
        # Qt can combine several updates into one paint. Count each camera sequence once.
        if (event.type() == QEvent.Paint and (self._camera_visible or self.analysis_only)
                and self.timer.isActive() and self.current):
            self._paint_deadline = 0.
            sequence, clock, _ = self.current
            if sequence > self.last_painted:
                self.last_painted = sequence
                self.paint_count += 1
                now = time.perf_counter()
                self.painted.append(now)
                self.last_delay = (now - clock) * 1000.
                if self.analysis_only:
                    self._label_frame(sequence, now)
        return False

    def fps(self, now):
        while self.painted and self.painted[0] < now - 2.:
            self.painted.popleft()
        if len(self.painted) < 2:
            return 0.
        span = self.painted[-1] - self.painted[0]
        return (len(self.painted) - 1) / span if span > 0 else 0.

    def receive(self, data, *, superseded=False):
        """Remember only display data. Never present a late worker frame over a newer preview."""
        clock = self.window.worker.src.capture_clock(data['result'].frame_idx)
        # Count actual deliveries. Repainting a result or skipping a source
        # sequence must not inflate the measured analysis throughput.
        if not self.analysis or data['result'].frame_idx != self.analysis[1].frame_idx:
            self.analysis_count += 1
        self.analysis = (clock, data['result'], data['proc_ms'], data['fps'])
        if superseded:
            return
        data['live_latency_ms'] = (time.perf_counter() - clock) * 1000.
        # A playback result still in flight at pause must leave the visible
        # snapshot frozen. Only the initial frame and explicit step replace it.
        if not self.timer.isActive() and data.get('playing'):
            return
        self._latest = _Sample(clock, data['analysis_frame'], data['result'], data['proc_ms'])
        if self.timer.isActive():
            self._pending = self._latest
            self._update_analysis()
        else:
            self.current = None
            self._snapshot = self._latest.render(self.renderer, self._layers(), self.navigation)
            self._show_paused()

    def _layers(self):
        return {k: box.isChecked() for k, box in self.window.layer_boxes.items()}

    def _show_paused(self):
        sample, image = self._snapshot
        self.window.view.set_image(image, fit=True)
        self.window.time_label.setText(f'实时  已暂停  分析帧 {sample.result.frame_idx}')

    def _inset_label(self):
        sample = self._snapshot[0]
        age = time.perf_counter() - sample.clock
        if not 0. <= age <= self.INSET_MAX_AGE:
            # A cold model start can return a frame many seconds old. Keep
            # it available to inspect on pause, out of the live view.
            self.window.view.set_analysis_inset(None)
            return False
        self.window.view.analysis_label.setText(f'分析帧 {sample.result.frame_idx} · {age:.1f} 秒前')
        return True

    def _show_analysis(self):
        if self._inset_label():
            self.window.view.set_analysis_inset(self._snapshot[1])

    def _update_analysis(self, redraw=False):
        # One render in flight and one replaceable pending sample. Qt never
        # waits on a renderer, and the executor never touches a QWidget.
        if redraw:
            # A layer or display-mode change invalidates the in-flight render.
            # Let it finish without publishing the superseded layout.
            self._pending = self._latest
            self._discard_drawing = self._drawing is not None
        if self._drawing:
            if not self._drawing.done():
                return
            try:
                if not self._discard_drawing:
                    self._snapshot = self._drawing.result()
                    self._show_analysis()
            except Exception:
                logging.exception('分析画面绘制失败')
            self._drawing = None
        if self._pending:
            view = self.window.view
            aspect = view.width() / max(1, view.height()) if self.analysis_only else None
            self._discard_drawing = False
            self._drawing = self._executor.submit(self._pending.render, self._inset_renderer,
                                                  self._layers(), self.navigation, aspect)
            self._pending = None
            if self.analysis_only:
                self._drawing.add_done_callback(self._wake_after_render)

    def _wake_after_render(self, _future):
        # The queued slot reads only the active future. A late wake-up after
        # pause or restart cannot re-publish a discarded image or control.
        try:
            self._camera_ready.emit()
        except RuntimeError:
            # Qt may already have destroyed the viewer during shutdown.
            pass

    def draw(self, frame, layers, aspect, fresh):
        self._boxes_until = 0.
        if fresh:
            _, result, proc_ms, _ = self.analysis
            return self.renderer.draw(frame, result, layers, proc_ms, aspect)
        # Keep analysis overlays on their own exposure. A newer RGB frame
        # can independently confirm a vehicle's location for display only.
        out = frame
        if self.timer.isActive():
            # Only an explicit navigation preview may carry a route from this
            # exact exposure. Never reuse the last analysis on a newer image.
            if (self.navigation and getattr(frame, "carla_path", None) is not None
                    and (layers.get("corridor") or layers.get("centerline"))):
                from ..carla_path import apply_path
                current = apply_path(frame, FrameResult(0, 0., RoadGeometry(), SteeringOutput()))
                if getattr(current.road_guidance, "source", "") == "carla_route":
                    out = frame.copy()
                    _route_overlay(out, current, dict(corridor=layers.get("corridor", False),
                                                      centerline=layers.get("centerline", False)), camera=frame)
            if layers.get('obstacles') and self.current:
                pipe = getattr(self.window.worker, 'pipe', None)
                observation = getattr(pipe, 'preview_output', None)
                if observation is not None and self.current[1] <= time.perf_counter():
                    boxes = self._vehicles.update(observation, self.current[1], frame)
                    if boxes and time.perf_counter() <= self._vehicles.deadline:
                        if out is frame:
                            out = frame.copy()
                        preview_boxes.draw_outlines(out, boxes)
                        self._boxes_until = self._vehicles.deadline
            # No text needs the renderer's 1280px layout in a camera-only
            # frame. Take its identical centre crop and scale once in Qt.
            h, w = out.shape[:2]
            width = min(w, max(1, round(h * aspect)))
            height = min(h, max(1, round(w / aspect)))
            left, top = (w - width) // 2, (h - height) // 2
            # _display_image accepts row strides and owns the converted pixels.
            # Keep this horizontal crop as a view until that single copy.
            crop = out[top:top+height, left:left+width]
            return crop if out is frame and not self.navigation else np.ascontiguousarray(crop)
        return _live_view(out, FrameResult(0, 0., RoadGeometry(), SteeringOutput()), aspect)[0]

    def refresh(self, redraw=False):
        win = self.window
        if not win.worker or win._closing or win._loading:
            return
        running = self.timer.isActive() and win.worker.playing
        if self.timer.isActive():
            self._update_analysis(redraw)
        elif redraw and self._snapshot:
            self._snapshot = self._snapshot[0].render(self.renderer, self._layers(), self.navigation)
            self._show_paused()
            return
        if not running and not redraw:
            return
        # A second timer event may run ahead of Qt's queued paint. Let that
        # frame reach the display before borrowing the newest exposure. Limit
        # the wait to one 30 Hz interval if the window is hidden or minimized.
        if running and not redraw and not self.overlay and self._paint_deadline:
            overdue = time.perf_counter() - self._paint_deadline
            if overdue < 0.:
                return
            # A delayed Qt timer can overtake the pending paint. Give the old
            # image one synchronous paint before replacing its sequence.
            self._paint_deadline = 0.
            # Allow up to 100 ms total (one interval until deadline, two overdue).
            if (overdue <= 2. / 30. and self._camera_visible and self.current and self.current[0] > self.last_painted
                    and win.view.isVisible() and win.view.updatesEnabled() and not win.isMinimized()):
                win.view.repaint()
        src = win.worker.src
        newer = src.preview_after(self.current[0] if self.current else self.last_painted) if running else None
        if newer:
            self.current = newer
        if not self.current or not self.analysis:
            return
        seq, clock, frame = self.current
        now = time.perf_counter()
        if self.raw_camera and not 0. <= now - clock <= self.INSET_MAX_AGE:
            if not self._stale:
                self._stale = True
                win.view.set_analysis_inset(None)
                win.time_label.setText(f'相机帧 {seq} 已过期，等待新画面')
            return
        analysed, _, _, rate = self.analysis
        age = now - analysed
        # analysed is the worker frame's capture time, while clock belongs to
        # the newest frame borrowed from the camera. A recent analysis can
        # still belong to an older exposure. Never move its road mask,
        # detections or trajectory onto that newer image.
        fresh = (not self.raw_camera and math.isfinite(analysed) and analysed == clock and analysed <= now
                 and age <= self.MAX_AGE)
        expired = self._boxes_until and now > self._boxes_until
        if newer or redraw or expired or (self.overlay and not fresh):
            # In raw mode every overlay, including boxes, stays in the paired inset.
            pixels = frame
            if not self.raw_camera:
                layers = self._layers()
                aspect = win.view.width() / max(1, win.view.height())
                pixels = self.draw(frame, layers, aspect, fresh)
                if fresh and time.perf_counter() > analysed + self.MAX_AGE:
                    fresh = False
                    pixels = self.draw(frame, layers, aspect, False)
            self.overlay = fresh
            win.view.set_image(_display_image(pixels))
            self._set_camera_visible(running)
            if self.raw_camera and self._stale:
                self._stale = False
                self.last_label = 0.
                if self._snapshot:
                    self._show_analysis()
            self._paint_deadline = time.perf_counter() + 1. / 30.
        if running and now - self.last_label >= .2:
            self.last_label = now
            if self._snapshot:
                self._inset_label()
            delay = f'{self.last_delay:.0f}' if math.isfinite(self.last_delay) else '—'
            rate = rate if now - analysed < 1. else 0.
            win.time_label.setText(f'实时  相机帧 {seq}  显示 {self.fps(now):.1f}  分析 {rate:.1f}  '
                                   f'相机 {src.capture_fps():.1f} 帧/秒  显示延迟 {delay} ms')


class CameraPreview(CarlaPreview):
    """Keep slow analysis paired in an inset without slowing camera playback."""

    analysis_only = True

    def __init__(self, window, *, navigation=False):
        super().__init__(window, navigation=navigation)
        self._stale = False
        self._auto_preview = True
        self._slow_frames = 0
        # Finished renders wake Qt directly. The timer only checks for stale
        # data and acts as a fallback when the UI thread has been busy.
        self.timer.setInterval(50)

    def receive(self, data, *, superseded=False):
        count = self.analysis_count
        super().receive(data, superseded=superseded)
        if (not self._auto_preview or not self.timer.isActive() or not data.get('playing')
                or superseded or self.analysis_count == count):
            return
        source = self.window.worker.src
        rate = data['fps']
        # Ignore startup and isolated stalls. Switch only when distinct
        # exposures repeatedly arrive much faster than completed analyses.
        slow = (0. < rate < 15. and data['proc_ms'] >= 65.
                and callable(getattr(source, 'preview_after', None))
                and source.capture_fps() >= max(15., 1.5 * rate))
        self._slow_frames = self._slow_frames + 1 if slow else 0
        if self._slow_frames >= 3:
            self.window.raw_camera.setChecked(True)

    def set_raw_camera(self, enabled):
        # An explicit selection lasts for this camera session, including pauses.
        self._auto_preview = False
        if self.raw_camera == enabled:
            return
        # Capture sequences and analysis indices are independent. Never mix
        # their counters or let a camera wake-up revive an old display mode.
        running = self.timer.isActive()
        self._stop_preview()
        self.window.view.set_analysis_inset(None)
        self.current = None
        self.overlay = False
        self.paint_count = self.last_painted = self.last_label = 0
        self.raw_camera = enabled
        self.analysis_only = not enabled
        self.timer.setInterval(8 if enabled else 50)
        if running:
            self.play()
            self.refresh(redraw=True)

    def play(self):
        self._slow_frames = 0
        if self.raw_camera:
            # The fitted pause snapshot is an analysis, never a camera paint.
            self.current = None
            self._stale = True
            self.window.time_label.setText('等待新相机画面')
        super().play()

    def _show_analysis(self):
        if self.raw_camera:
            if not self._stale:
                super()._show_analysis()
            return
        sample, image = self._snapshot
        self.current = (sample.result.frame_idx, sample.clock, sample.frame)
        self.window.view.set_image(image, fit=True)
        self._stale = False
        self._label_frame(sample.result.frame_idx, time.perf_counter())

    def _label_frame(self, sequence, now):
        rate = self.analysis[3] if self.analysis else 0.
        camera = self.window.worker.src.capture_fps()
        delay = f'{self.last_delay:.0f}' if math.isfinite(self.last_delay) else '—'
        self.window.time_label.setText(
            f'识别画面  帧 {sequence}  显示 {self.fps(now):.1f}  '
            f'分析 {rate:.1f}  相机 {camera:.1f} 帧/秒  显示延迟 {delay} ms')

    def refresh(self, redraw=False):
        if self.raw_camera or not self.timer.isActive():
            return super().refresh(redraw)
        self._update_analysis(redraw)
        if (self.current and not self._stale
                and time.perf_counter() - self.current[1] > self.INSET_MAX_AGE):
            self._stale = True
            self.window.time_label.setText(f'识别画面  帧 {self.current[0]} 已过期，等待新画面')
