"""后台线程：读帧 → 处理 → 绘制，按播放速度推送；支持暂停、逐帧前进/后退、跳转、倍速。

跳转或后退后先静默处理若干帧（gui.seek_warmup_frames），让时域平滑恢复。
处理速度跟不上播放速度时不追帧，界面显示实际处理帧率。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from collections import deque

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from ..pipeline import Pipeline
from ..video import VideoSource
from ..viz.render import DEFAULT_LAYERS, Renderer

log = logging.getLogger(__name__)


def to_qimage(img) -> QImage:
    h, w = img.shape[:2]
    return QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888).copy()


class PlaybackWorker(QThread):
    opened = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    ended = pyqtSignal()

    def __init__(self, cfg: dict, video_path: str, parent=None):
        super().__init__(parent)
        self.cfg, self.path = cfg, str(video_path)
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
        self.send("quit")

    def run(self) -> None:
        try:
            if self._quit:
                return
            self.status.emit("正在读取视频信息…")
            self.src = VideoSource(self.path)
            if self._quit:
                return
            self.status.emit("正在加载识别模型…")
            self.pipe = Pipeline(self.cfg, self.path, self.src.width, self.src.height,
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
            self.rend = Renderer(self.pipe.cfg, self.pipe.cam)
            if self._quit:
                return
            self.opened.emit({"fps": self.src.fps, "frames": self.src.frame_count, "path": self.path,
                              "size": (self.src.width, self.src.height), "info": self.pipe.describe()})
            self.status.emit("正在处理首帧画面…")
            if not self._advance():
                if not self._quit:
                    raise RuntimeError("视频中没有可读取的画面，请检查视频文件是否完整。")
                return
            self.status.emit("就绪")
            self._due = time.perf_counter()
            while not self._quit:
                # Wait for the actual next frame deadline, interruptibly. When
                # inference is already slower than playback, do not add a
                # fixed queue timeout to every frame.
                if not self.playing:
                    wait_s = .05
                elif self.speed <= 0:
                    wait_s = 0.
                else:
                    wait_s = max(0., self._due - time.perf_counter())
                try:
                    cmd = self.cmds.get(timeout=wait_s) if wait_s > 0 else self.cmds.get_nowait()
                    self._handle(cmd)
                    continue
                except queue.Empty:
                    pass
                if not self.playing:
                    continue
                now = time.perf_counter()
                if self.speed > 0 and now < self._due:
                    continue
                if not self._advance():
                    self.playing = False
                    self.ended.emit()
                    continue
                period = 0.0 if self.speed <= 0 else 1.0 / (self.src.fps * self.speed)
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
                self._due = time.perf_counter()
            self.playing = True
        elif op == "pause":
            self.playing = False
        elif op == "toggle":
            if not self.playing:
                self.emit_times.clear()
                self._due = time.perf_counter()
            self.playing = not self.playing
        elif op == "speed":
            self.speed = float(cmd[1])
            self.emit_times.clear()
            self._due = time.perf_counter()
        elif op == "step":
            self.playing = False
            if cmd[1] > 0:
                self._advance()
            else:
                self._seek(self.cur - 1)
        elif op == "jump":
            # Relative jump in seconds; playback state is kept (a jump while playing keeps playing).
            frames = int(round(float(cmd[1])*self.src.fps))
            if frames:
                self._seek(self.cur+frames)
        elif op == "seek":
            self._seek(int(cmd[1]), cmd[2] if len(cmd) > 2 else None)
        elif op == "reference_scale":
            scale = float(cmd[1])
            self.pipe.ranger.set_reference_scale(scale, self.last[1].obstacles if self.last else ())
            self.cfg["obstacles"]["distance"]["reference_scale"] = scale
            self.pipe.cfg["obstacles"]["distance"]["reference_scale"] = scale
            self.opened.emit({"fps": self.src.fps, "frames": self.src.frame_count, "path": self.path,
                              "size": (self.src.width, self.src.height), "info": self.pipe.describe()})
            if self.last is not None:
                self._emit()
        elif op == "layers":
            self.layers.update(cmd[1])
            if self.last is not None:
                self._emit()

    def _advance(self) -> bool:
        t0 = time.perf_counter()
        ahead, self._ahead = getattr(self, "_ahead", None), None
        idx, img = ahead if ahead is not None else self.src.read()
        if img is None:
            return False
        # While playing, decode the next frame now: its detector and
        # segmentation run in the front-end process while this frame is
        # finished and drawn. A seek discards it (see _seek).
        lookahead = None
        if self.playing:
            following = self.src.read()
            if following[1] is not None:
                self._ahead = following
                lookahead = (following[0], self.src.time_of(following[0]), following[1])
        r = (self.pipe.process(idx, self.src.time_of(idx), img, lookahead) if lookahead is not None
             else self.pipe.process(idx, self.src.time_of(idx), img))
        if self._quit:
            return False
        self.cur = idx
        self.last = (img, r, (time.perf_counter() - t0) * 1e3)
        self._emit()
        return True

    def _current_seek(self, serial) -> bool:
        with self._seek_lock:
            return serial is None or serial == self._seek_serial

    def _seek(self, idx: int, serial=None) -> None:
        if not self._current_seek(serial):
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
        self._due = time.perf_counter()
        self.status.emit("就绪")

    def _emit(self) -> None:
        img, r, proc_ms = self.last
        t0 = time.perf_counter()
        vis = self.rend.draw(img, r, self.layers, proc_ms)
        bev = self.rend.draw_bev(r, (300, 300))
        # Layer toggles and repeated renders are not new video frames.
        if not self.emit_times or getattr(self, "_fps_frame", None) != r.frame_idx:
            self.emit_times.append(time.perf_counter())
            self._fps_frame = r.frame_idx
        n = len(self.emit_times)
        fps = (n - 1) / (self.emit_times[-1] - self.emit_times[0]) if n > 2 else 0.0
        frame_image, bev_image = to_qimage(vis), to_qimage(bev)
        render_ms = (time.perf_counter() - t0) * 1e3
        # "playing": whether this picture comes from running playback. A frame shown while paused
        # (single step, a seek that stays paused, a redraw) must not drive a connected vehicle.
        self.frame_ready.emit({"image": frame_image, "bev": bev_image, "result": r, "proc_ms": proc_ms,
                               "render_ms": render_ms, "total_ms": proc_ms + render_ms,
                               "playback_ratio": fps / self.src.fps, "fps": fps, "playing": self.playing})
