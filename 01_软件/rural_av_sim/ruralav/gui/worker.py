"""后台线程：读帧 → 处理 → 绘制，按播放速度推送；支持暂停、逐帧前进/后退、跳转、倍速。

跳转或后退后先静默处理若干帧（gui.seek_warmup_frames），让时域平滑恢复。
处理速度跟不上播放速度时不追帧，界面显示实际处理帧率。

实时画面（路径为 "live:<来源>"，见 ruralav.live）：不按帧率定时，处理完一帧立即取相机最新的一帧；
不能跳转、后退和倍速；“逐帧前进”= 处理一次当前画面。
"""
from __future__ import annotations

import logging
import math
import queue
import re
import threading
import time
import traceback
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import replace
from urllib.parse import unquote, urlsplit

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from ..carla_session import CAMERA_URL
from ..config import carla_live_vehicle, carla_special_perception
from ..live import LiveSource, is_live, live_config, parse_source, session_name
from ..pipeline import Pipeline
from ..video import VideoSource
from ..viz.render import DEFAULT_LAYERS, Renderer
from .camera_cpu import prefer_performance_cores
from .vehicle_panel import _fresh_carla_status, carla_display_result

log = logging.getLogger(__name__)


def _control_camera(source) -> str | None:
    """Identify the opened camera independently of the vehicle profile.

    LiveSource also accepts recordings for analysis. Reading one through
    VideoCapture gives it a new arrival time but never makes it a camera.
    """
    if source == CAMERA_URL:
        return 'carla'
    if type(source) is int or re.fullmatch(r'/dev/video[0-9]+', str(source)):
        return 'camera'
    try:
        url = urlsplit(str(source))
        if url.scheme not in ('rtsp', 'rtsps', 'http', 'https') or not url.hostname:
            return None
        path = unquote(url.path).rstrip('/').lower()
        simulator = urlsplit(CAMERA_URL)
        if url.port == simulator.port and path == simulator.path:
            return None  # A simulator alias must never be treated as a physical camera.
    except ValueError:
        return None
    if path.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpg', '.mpeg', '.wmv')):
        return None
    return 'camera'


def update_carla_speed(speed_source, snapshot: dict) -> None:
    """Feed the shared visual pipeline only fresh measured CARLA speed."""
    status, _, expired = _fresh_carla_status(snapshot)
    if expired or status is None or not status.local_lane_ready or not status.vision_tl14:
        speed_source.set_carla_speed(None, None)
        return
    speed_source.set_carla_speed(status.speed_kmh, status.frame)


def to_qimage(img) -> QImage:
    h, w = img.shape[:2]
    return QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888).copy()


class PlaybackWorker(QThread):
    opened = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    ended = pyqtSignal()

    def __init__(self, cfg: dict, video_path: str, parent=None, live_options: dict | None = None):
        super().__init__(parent)
        self.cfg, self.path = cfg, str(video_path)
        self.live = is_live(self.path)
        self.control_camera = None
        self.live_options = dict(live_options or {})
        self.cmds: queue.Queue = queue.Queue()
        self.playing, self.speed, self._quit = False, 1.0, False
        self.layers = {**DEFAULT_LAYERS, "bev": False}   # 信息面板默认显示，转向示意仍可手动开启
        self.last = None
        self.cur = -1
        self.emit_times: deque = deque(maxlen=20)
        self._due = 0.0
        self._seek_lock = threading.Lock()
        self._seek_serial = 0
        self._ahead = None
        self._live_stats: dict = {}
        self._view_aspect = None
        self._dial_key = self._dial_image = None
        self.carla_link = None
        self.carla_live = self.live and carla_live_vehicle(self.cfg.get('vehicle', {}))
        self.special_perception = self.live and carla_special_perception(self.cfg.get("vehicle", {}))
        self.lane_follower = None

    def set_view_aspect(self, aspect: float) -> None:
        # Keep only the most recent resize while the pipeline processes a frame.
        self._view_aspect = aspect

    def send(self, *cmd) -> None:
        """线程安全：界面线程通过它发送命令。"""
        if cmd[0] == "seek":
            with self._seek_lock:
                self._seek_serial += 1
                cmd = (*cmd[:2], self._seek_serial)
        self.cmds.put(cmd)

    def stop(self) -> None:
        """Stop at the next safe point, including while initializing a video."""
        self._quit = True
        self.requestInterruption()
        src = getattr(self, "src", None)
        if self.live and src is not None:
            src.interrupt()            # 正在等相机下一帧的 read() 立即返回
        self.send("quit")

    def _open_source(self):
        if not self.live:
            self.status.emit("正在读取视频信息…")
            self.src = VideoSource(self.path)
            return self.cfg, self.path
        # 配置里 live 段的缺省值（后端、超时、录像目录…），再叠加对话框 / 命令行的选择。
        self.live_options = {**{k: v for k, v in (self.cfg.get("live") or {}).items() if k != "active"},
                             **self.live_options}
        source = parse_source(self.path)
        if self.cfg.get('vehicle', {}).get('carla_local_lane'):
            if source != CAMERA_URL:
                raise ValueError('无导航仿真需要本机 CARLA 实时相机')
            self.live_options['pipelined'] = False
        elif self.carla_live:
            self.live_options['pipelined'] = False
        name = session_name(self.live_options, source)
        self.status.emit("正在打开实时画面…")
        self.live_options['carla_navigation'] = self.cfg.get('vehicle', {}).get('carla_navigation', False)
        self.src = LiveSource(self.path, self.live_options, name, cancel=lambda: self._quit)
        self.control_camera = _control_camera(self.src.source)
        return live_config(self.cfg, self.live_options), name

    def _meta(self) -> dict:
        meta = {"fps": self.src.fps, "frames": self.src.frame_count, "path": self.path,
                "size": (self.src.width, self.src.height), "info": self.pipe.describe(), "live": self.live}
        if self.live:
            meta.update(source=self.src.label, record_path=str(self.src.record_path or ""),
                        record_error=self.src.record_error, speed_kmh=self.live_options.get("speed_kmh"))
        elif getattr(self.src, "recorded_times", None) is not None:
            meta["recorded_times"] = self.src.recorded_times
        return meta

    def _period(self, *, starting=False) -> float:
        if self.live or self.speed <= 0:
            return 0.
        times = getattr(self.src, "recorded_times", None)
        if times is None:
            return 0. if starting else 1. / (self.src.fps * self.speed)
        if not 0 <= self.cur < len(times) - 1:
            return 0.
        return (times[self.cur + 1] - times[self.cur]) / self.speed

    def run(self) -> None:
        try:
            if self._quit:
                return
            cfg, name = self._open_source()
            if self._quit:
                return
            if self.live and QThread.currentThread() is self and prefer_performance_cores():
                log.info('实时视觉分析线程优先使用性能核心')
            self.status.emit("正在加载识别模型…")
            self.pipe = Pipeline(cfg, name, self.src.width, self.src.height,
                                 progress=lambda i, n: self.status.emit(f"首次打开：正在估计道路消失点 {i}/{n}"),
                                 front_process=True)
            if getattr(self.pipe, "metric_depth", None) and not self._quit:
                self.status.emit("正在预热测距模型…")
                # Capture fixed-shape GPU work before playback, instead of
                # stalling when the first obstacle appears. Discard this depth.
                _, warmup_image = self.src.read()
                if warmup_image is not None:
                    try:
                        self.pipe.metric_depth.predict(warmup_image, self.pipe.cam.fx)
                    except (RuntimeError, ValueError) as exc:
                        self.pipe.metric_depth.last_error = str(exc)
                        log.warning("测距预热失败，播放时重试：%s", exc)
                self.src.seek(0)
            if self.live and not self._quit:
                # CUDA graph capture can take seconds. Never feed that time gap to the driving FSM.
                self.status.emit("正在预热实时视觉模型…")
                idx, image = self.src.read()
                if image is not None:
                    self.pipe.process(idx, self.src.time_of(idx), image)
                    if getattr(self.pipe, "refiner", None) is not None:
                        # The first difficult frame must not stall a moving vehicle for CUDA capture.
                        self.pipe._refiner_predict(image)
                    # YOLO installs its fixed-shape wrapper after the first
                    # prediction. Capture it on a fresh, unpublished exposure
                    # and discard both observations before enabling playback.
                    graphs = [getattr(getattr(self.pipe, name, None), "inference", None)
                              for name in ("detector", "hazards")]
                    if not self._quit and any(g is not None and g.enabled and g.graph is None
                                              for g in graphs):
                        idx, image = self.src.read()
                        if image is not None and not self._quit:
                            self.pipe.process(idx, self.src.time_of(idx), image)
                    self.pipe.reset()
            self.rend = Renderer(self.pipe.cfg, self.pipe.cam)
            if self._quit:
                return
            self.opened.emit(self._meta())
            self.status.emit("正在处理首帧画面…")
            self._resync_live()                 # 加载模型期间相机出的帧不算丢帧
            if not self._advance():
                if not self._quit:
                    raise RuntimeError("实时画面没有可读取的画面，请检查摄像头或视频流。" if self.live else
                                       "视频中没有可读取的画面，请检查视频文件是否完整。")
                return
            self.status.emit("就绪：按“开始”实时分析当前画面" if self.live else "就绪")
            self._due = time.perf_counter()
            while not self._quit:
                # Wait for the actual next frame deadline, interruptibly. When
                # inference is already slower than playback, do not add a
                # fixed queue timeout to every frame.
                if not self.playing:
                    wait_s = .05
                elif self.speed <= 0 or self.live:
                    wait_s = 0.          # 实时画面：处理完立即取最新一帧（read() 自己等相机）
                else:
                    # An unusually long capture gap can exceed the OS wait limit.
                    # A queued pause, seek or stop always interrupts this wait.
                    wait_s = min(1., max(0., self._due - time.perf_counter()))
                try:
                    cmd = self.cmds.get(timeout=wait_s) if wait_s > 0 else self.cmds.get_nowait()
                    self._handle(cmd)
                    continue
                except queue.Empty:
                    pass
                if not self.playing:
                    continue
                now = time.perf_counter()
                if self.speed > 0 and not self.live and now < self._due:
                    continue
                if not self._advance():
                    self.playing = False
                    if self.live and not self._quit:
                        log.warning("实时画面中断：%s", self.src.error)
                    self.ended.emit()
                    continue
                period = self._period()
                # An expensive frame cannot leave a stale deadline that makes
                # several later frames rush to catch up. All frames still run.
                self._due = max(self._due + period, time.perf_counter())
        except Exception:
            if not self._quit:
                self.failed.emit(traceback.format_exc())
        finally:
            if hasattr(getattr(self, "pipe", None), "close"):
                self.pipe.close()
            if hasattr(self, "src"):
                self.src.close()

    def _handle(self, cmd: tuple) -> None:
        op = cmd[0]
        if op == "quit":
            self._quit = True
        elif op == "play":
            if not self.playing:
                self.emit_times.clear()
                self._due = time.perf_counter() + self._period(starting=True)
                self._resync_live()
            self.playing = True
        elif op == "pause":
            self.playing = False
            self._settle_live_lookahead()
        elif op == "toggle":
            if not self.playing:
                self.emit_times.clear()
                self._due = time.perf_counter() + self._period(starting=True)
                self._resync_live()
            self.playing = not self.playing
            if not self.playing:
                self._settle_live_lookahead()
        elif op == "speed":
            self.speed = float(cmd[1])
            self.emit_times.clear()
            self._due = time.perf_counter() + self._period(starting=True)
        elif op == "step":
            self.playing = False
            if cmd[1] > 0:
                self._resync_live()             # 暂停期间的帧不算丢帧
                self._advance()
            elif not self.live:                # 实时画面不能后退
                self._seek(self.cur - 1)
        elif op == "jump":
            if self.live:
                return
            delta = float(cmd[1])
            times = getattr(self.src, "recorded_times", None)
            if times is None:
                target = self.cur + int(round(delta * self.src.fps))
            else:
                # Across a capture gap, land in the requested direction.
                t = round(times[self.cur] + delta, 9)
                target = bisect_left(times, t) if delta >= 0. else bisect_right(times, t) - 1
            if target != self.cur:
                self._seek(target)
        elif op == "seek":
            if not self.live:
                self._seek(int(cmd[1]), cmd[2] if len(cmd) > 2 else None)
        elif op == "live_speed":
            if self.live and not self.carla_live:
                value = self.pipe.speed.set_live_kmh(cmd[1])
                self.live_options["speed_kmh"] = value
                self.status.emit(f"设定车速：{value:g} km/h" if value == value else "设定车速无效：没有车速就不给转向建议")
        elif op == "reference_scale":
            scale = float(cmd[1])
            self.pipe.ranger.set_reference_scale(scale, self.last[1].obstacles if self.last else ())
            self.cfg["obstacles"]["distance"]["reference_scale"] = scale
            self.pipe.cfg["obstacles"]["distance"]["reference_scale"] = scale
            self.opened.emit(self._meta())
            if self.last is not None:
                self._emit()
        elif op == "layers":
            self.layers.update(cmd[1])
            # The CARLA viewer redraws the exact snapshot currently on screen.
            if self.last is not None and not getattr(self, 'preview_active', False):
                self._emit()

    def _advance(self) -> bool:
        t0 = time.perf_counter()
        ahead, self._ahead = getattr(self, "_ahead", None), None
        idx, img = ahead if ahead is not None else self.src.read()
        if img is None:
            return False
        read_at = time.perf_counter()
        # The live preview borrows the capture thread's newest JPEG while the
        # slower CARLA inference pipeline processes its copy. Keep the Qt
        # image immutable for every in-flight OpenCV/model operation.
        if self.live and getattr(self, 'preview_active', False):
            captured = np.asarray(img)
            if hasattr(self.src, 'capture_clock'):
                self.pipe.preview_input = (idx, self.src.capture_clock(idx), captured)
            img = captured.copy()
        # While playing, decode the next frame now: its detector and
        # segmentation run in the front-end process while this frame is
        # finished and drawn. A seek discards it (see _seek).
        # 实时画面默认不提前取下一帧：提前取的那一帧要等这一帧处理完才轮到，画面会多滞后约一个处理周期。
        # live.pipelined: true 时照录像那样重叠处理，帧率更高、延迟更大。
        lookahead = None
        if self.playing and (not self.live or self.live_options.get("pipelined", False)):
            following = self.src.read()
            if following[1] is not None:
                self._ahead = following
                lookahead = (following[0], self.src.time_of(following[0]), following[1])
        if self.carla_live:
            link = self.carla_link
            speed_source = getattr(self.pipe, "speed", None)
            if speed_source is not None:
                paired = self.control_camera == 'carla' and link is not None
                update_carla_speed(speed_source, link.snapshot() if paired else {})
        analysis_at = time.perf_counter()
        r = (self.pipe.process(idx, self.src.time_of(idx), img, lookahead) if lookahead is not None
             else self.pipe.process(idx, self.src.time_of(idx), img))
        if self.lane_follower is not None:
            r = self.lane_follower.update(img, r, self.src.capture_age_ms(idx), self.playing)
        elif self.live:
            # The link checks the original capture age, including inference and the Qt queue.
            r.lane_capture_time = time.monotonic() - self.src.capture_age_ms(idx) / 1000.
        if self._quit:
            return False
        self.cur = idx
        finished = time.perf_counter()
        self.last = (img, r, (finished - t0) * 1e3)
        if self.live:
            self._live_stats = {"live_read_ms": (read_at - t0) * 1e3,
                                "live_prepare_ms": (analysis_at - read_at) * 1e3,
                                "live_analysis_ms": (finished - analysis_at) * 1e3,
                                "live_latency_ms": self.src.capture_age_ms(idx), "live_dropped": self.src.dropped,
                                "live_grabbed": self.src.grabbed, "live_capture_fps": self.src.capture_fps(),
                                "live_recorded": self.src.recorded,
                                "live_record_error": getattr(self.src, "record_error", ""),
                                "live_record_dropped": getattr(self.src, "record_dropped", 0)}
        self._emit()
        return True

    def _resync_live(self) -> None:
        """实时画面：开始 / 继续 / 单帧分析前，此前没分析的相机帧不计入丢帧（丢帧只指分析期间跟不上而跳过的）。"""
        if self.live and hasattr(self.src, "resync"):
            self.src.resync()

    def _settle_live_lookahead(self) -> None:
        """实时画面 + live.pipelined：暂停时提前取的那一帧，等继续时早已过时。

        继续后若先处理它，车辆会按暂停前的画面打方向。在这里把它静默处理掉（不显示、不交给车辆），
        帧号仍连续，时域状态不被重置；继续时 read() 取的是相机最新一帧。录像模式不调用。
        """
        if not self.live or self._ahead is None:
            return
        (idx, img), self._ahead = self._ahead, None
        if img is not None and not self._quit:
            self.pipe.process(idx, self.src.time_of(idx), img)

    def _current_seek(self, serial) -> bool:
        with self._seek_lock:
            return serial is None or serial == self._seek_serial

    def _seek(self, idx: int, serial=None) -> None:
        if self.live or not self._current_seek(serial):
            return
        self.emit_times.clear()
        idx = max(0, min(idx, self.src.frame_count - 1))
        warm = int(self.cfg["gui"]["seek_warmup_frames"])
        self.status.emit(f"跳转到第 {idx} 帧（先处理前 {min(warm, idx)} 帧以恢复平滑）…")
        self._ahead = None
        self.src.seek(max(0, idx - warm))
        self.pipe.reset()
        while self.src.next_idx < idx:
            if self._quit or not self._current_seek(serial):
                return
            j, img = self.src.read()
            if img is None:
                break
            self.pipe.process(j, self.src.time_of(j), img)
        if self._quit or not self._current_seek(serial):
            return
        self._advance()
        self._due = time.perf_counter() + self._period(starting=True)
        self.status.emit("就绪")

    def _dial(self, display) -> QImage:
        if not self.special_perception:
            return to_qimage(self.rend.draw_bev(display, (300, 300)))
        # The CARLA dial only shows the measured wheel angle and direction.
        # Share pixels across identical readings. A receiver writing to its
        # own QImage detaches it without changing the cached image.
        turn = display.vehicle_turn
        key = (turn.direction, turn.angle_deg if turn.valid else None)
        if key != self._dial_key:
            self._dial_image = to_qimage(self.rend.draw_bev(display, (300, 300)))
            self._dial_key = key
        return QImage(self._dial_image)

    def _emit(self, carla_snapshot=None) -> None:
        img, r, proc_ms = self.last
        t0 = time.perf_counter()
        display = r
        if self.special_perception:
            if carla_snapshot is None:
                link = self.carla_link
                carla_snapshot = link.snapshot() if link is not None else {}
            display = carla_display_result(r, carla_snapshot)
            # The route preview uses the same camera-derived turn as the
            # controller.  CARLA's measured speed remains in the explicit
            # display field added by ``carla_display_result``.
            display = replace(display, steering_wheel_turn=r.steering_wheel_turn)
        elif self.carla_live:
            # Keep the camera advice intact. The speed label is display-only
            # and must expire with the same telemetry used for this stream.
            if carla_snapshot is None:
                carla_snapshot = self.carla_link.snapshot() if self.carla_link is not None else {}
            status, _, _ = _fresh_carla_status(carla_snapshot)
            display = replace(r, carla_speed_kmh=(status.speed_kmh if status and status.speed_kmh is not None
                                                   else math.nan))
        # Send the worker-owned exposure alongside its display result. The viewer
        # can render the pair independently while inference starts the next frame.
        preview = getattr(self, 'preview_active', False)
        vis = None if preview else self.rend.draw(img, display, self.layers, proc_ms, self._view_aspect)
        bev_image = self._dial(display)
        # Layer toggles and repeated renders are not new video frames.
        if not self.emit_times or getattr(self, "_fps_frame", None) != r.frame_idx:
            self.emit_times.append(time.perf_counter())
            self._fps_frame = r.frame_idx
        n = len(self.emit_times)
        fps = (n - 1) / (self.emit_times[-1] - self.emit_times[0]) if n > 2 else 0.0
        times = getattr(self.src, "recorded_times", None)
        if times is not None and n > 2:
            # Playback visits consecutive frame numbers. A seek clears emit_times.
            span = times[r.frame_idx] - times[r.frame_idx - n + 1]
            ratio = span / (self.emit_times[-1] - self.emit_times[0])
        else:
            ratio = fps / (self._live_stats.get("live_capture_fps") or self.src.fps if self.live else self.src.fps)
        frame_image = None if preview else to_qimage(vis)
        render_ms = (time.perf_counter() - t0) * 1e3
        if self.live:
            self._live_stats['live_queued_at'] = time.perf_counter()
        # "playing": whether this picture comes from running playback. A frame shown while paused
        # (single step, a seek that stays paused, a redraw) must not drive a connected vehicle.
        self.frame_ready.emit({"image": frame_image, "bev": bev_image, "result": r, "proc_ms": proc_ms,
                               "display_result": display, "analysis_frame": img if preview else None,
                               "render_ms": render_ms, "total_ms": proc_ms + render_ms,
                               "playback_ratio": ratio,
                               "fps": fps, "playing": self.playing,
                               "live": self.live, **self._live_stats})
