"""实时画面：打开可取消、暂停/加载期间的帧不算丢帧、写盘不拖慢取帧、拔出摄像头后延后释放。"""
import csv
import threading
import time

import cv2
import numpy as np
import pytest

from ruralav import live
from ruralav.live import LiveSource


class FakeCapture:
    period = .005

    def __init__(self, source, api=None):
        self.n = 0
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        return 0.

    def read(self):
        time.sleep(self.period)
        self.n += 1
        return True, np.full((48, 64, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_camera(monkeypatch):
    monkeypatch.setattr(live.cv2, "VideoCapture", FakeCapture)


def test_opening_can_be_cancelled(monkeypatch):
    class NoFrames(FakeCapture):
        def read(self):
            time.sleep(.01)
            return False, None
    monkeypatch.setattr(live.cv2, "VideoCapture", NoFrames)
    stop = {"now": False}
    threading.Timer(.2, lambda: stop.update(now=True)).start()
    t0 = time.perf_counter()
    with pytest.raises(IOError, match="取消"):
        LiveSource("live:0", {"record": False, "open_timeout_s": 8.}, cancel=lambda: stop["now"])
    assert time.perf_counter() - t0 < 1.5           # 不用等满 open_timeout_s


def test_frames_before_start_or_during_pause_are_not_dropped(fake_camera):
    src = LiveSource("live:0", {"record": False})
    try:
        time.sleep(.15)                              # 加载模型：相机已经出了很多帧
        src.resync()
        src.read()
        assert src.dropped == 0
        time.sleep(.15)                              # 分析跟不上：这才算丢帧
        src.read()
        busy = src.dropped
        assert busy > 5
        time.sleep(.2)                               # 暂停
        src.resync()
        src.read()
        assert src.dropped == busy
    finally:
        src.close()


def test_slow_disk_does_not_slow_capture(fake_camera, monkeypatch, tmp_path):
    real_writer = cv2.VideoWriter

    class SlowWriter:
        def __init__(self, *a):
            self.w = real_writer(*a)

        def isOpened(self):
            return self.w.isOpened()

        def write(self, img):
            time.sleep(.03)                          # 磁盘很慢：每帧 30 ms，比取帧（5 ms）慢 6 倍
            self.w.write(img)

        def release(self):
            self.w.release()

    # 同一台机器上不录像时的取帧帧率作基准（Windows 上 sleep(.005) 实际约 15 ms，基准约 60 帧/秒）
    plain = LiveSource("live:0", {"record": False})
    time.sleep(.6)
    baseline = plain.capture_fps()
    plain.close()
    monkeypatch.setattr(live.cv2, "VideoWriter", SlowWriter)
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path), "record_fps": 30}, "live_slow")
    time.sleep(.6)
    rate = src.capture_fps()
    src.close()
    # 同步写盘时每帧多 30 ms，取帧会掉到基准的一半以下；放到写盘线程后应与基准相当
    assert rate > .8 * baseline, (rate, baseline)
    with open(next(tmp_path.glob("live_slow_*_times.csv")), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == src.recorded                 # 排进队的帧都写完了；mp4 与 CSV 一一对应
    assert len(rows) >= 10


def test_recording_drops_frames_when_backlog_is_full(fake_camera, monkeypatch, tmp_path):
    monkeypatch.setattr(LiveSource, "_REC_BUFFER_BYTES", 48 * 64 * 3 * 4)    # 只能积压 4 帧
    real_writer = cv2.VideoWriter

    class StuckWriter:
        def __init__(self, *a):
            self.w = real_writer(*a)

        def isOpened(self):
            return self.w.isOpened()

        def write(self, img):
            time.sleep(.05)
            self.w.write(img)

        def release(self):
            self.w.release()

    monkeypatch.setattr(live.cv2, "VideoWriter", StuckWriter)
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path), "record_fps": 30}, "live_full")
    time.sleep(.4)
    src.close()
    assert src.record_dropped > 0 and "少了" in src.record_note
    with open(next(tmp_path.glob("live_full_*_times.csv")), encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == src.recorded


def test_stuck_camera_is_released_after_its_thread_exits(monkeypatch):
    gate = threading.Event()

    class Unplugged(FakeCapture):
        def read(self):
            if self.n >= 3:
                gate.wait()                          # 拔出后 read 卡住
                return False, None
            return super().read()
    monkeypatch.setattr(live.cv2, "VideoCapture", Unplugged)
    monkeypatch.setattr(threading.Thread, "join", _short_join(threading.Thread.join))
    src = LiveSource("live:0", {"record": False})
    time.sleep(.1)
    src.close()
    assert not src.cap.released                      # 卡住时不在驱动里硬释放
    gate.set()                                       # 驱动终于返回
    for _ in range(100):
        if src.cap.released:
            break
        time.sleep(.02)
    assert src.cap.released                          # 取帧线程退出后自动释放，可再次打开


def _short_join(join):
    def shortened(self, timeout=None):
        return join(self, .3 if timeout == 3. else timeout)
    return shortened
