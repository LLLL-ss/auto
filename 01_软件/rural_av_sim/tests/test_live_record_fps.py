"""实时画面录制帧率（v0.35.0）：相机报 0 帧/秒时按开头实测的取帧帧率写 mp4，离线复看不快放、不慢放。

用真的 cv2.VideoWriter 写、真的 cv2.VideoCapture 读回核对；只把摄像头换成按精确节奏出帧的假摄像头。
"""
import csv
import time

import cv2
import numpy as np
import pytest

from ruralav import live
from ruralav.live import LiveSource

RealCapture = cv2.VideoCapture       # monkeypatch 会替换 cv2.VideoCapture，读回录像要用真的


class PacedCapture:
    """按 period 秒精确出帧（不依赖 Windows 上 time.sleep 的 15.6 ms 粒度）；reported_fps 是相机“报告”的帧率。"""
    period = .02
    reported_fps = 0.

    def __init__(self, source, api=None):
        self.n = 0
        self.t0 = None

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        return self.reported_fps if prop == cv2.CAP_PROP_FPS else 0.

    def read(self):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        due = self.t0 + self.n * self.period
        while time.perf_counter() < due:
            time.sleep(0)
        self.n += 1
        return True, np.full((48, 64, 3), (self.n * 7) % 256, np.uint8)

    def release(self):
        pass


def _camera(monkeypatch, period, reported):
    cls = type("Cam", (PacedCapture,), {"period": period, "reported_fps": reported})
    monkeypatch.setattr(live.cv2, "VideoCapture", cls)


def _record(tmp_path, seconds, **options):
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path), **options}, "live_fps")
    time.sleep(seconds)
    src.close()
    video = next(tmp_path.glob("live_fps_*.mp4"))
    with open(next(tmp_path.glob("live_fps_*_times.csv")), encoding="utf-8") as f:
        times = [float(r["t_s"]) for r in csv.DictReader(f)]
    cap = RealCapture(str(video))
    file_fps = cap.get(cv2.CAP_PROP_FPS)
    file_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    actual_fps = (len(times) - 1) / (times[-1] - times[0])
    return src, times, file_fps, file_frames, decoded, actual_fps


def test_camera_reporting_zero_fps_uses_measured_rate(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 50., 0.)            # 实际 50 帧/秒，相机报 0（原来会按 25 写，复看慢一倍）
    src, times, file_fps, file_frames, decoded, actual = _record(tmp_path, 1.2, record_probe_s=.3)
    assert src.camera_fps == 0. and src.record_fps_source == "measured"
    assert src.record_fps == pytest.approx(actual, rel=.05)
    assert file_fps == pytest.approx(actual, rel=.05)     # 文件里的帧率 = 实测取帧帧率
    assert decoded == file_frames == len(times) == src.recorded   # 实测期间缓存的帧一帧不少
    # mp4 时长与真实时长一致（差不到 2 帧）
    assert abs(decoded / file_fps - (times[-1] - times[0] + 1 / actual)) < 2 / actual
    assert times == sorted(times) and times[0] == 0.


def test_startup_burst_does_not_inflate_record_fps(monkeypatch, tmp_path):
    cls = type("Cam", (PacedCapture,), {"period": 1 / 25., "reported_fps": 0.})
    original = cls.read

    def bursty(self):                            # 打开后头 4 帧是驱动里积压的，几乎同时到；之后稳定 25 帧/秒
        if self.n < 4:
            self.n += 1
            return True, np.zeros((48, 64, 3), np.uint8)
        if self.t0 is None or self.n == 4:
            self.t0, self.n = time.perf_counter() - 4 / 25., 4
            self.n += 0
        return original(self)
    cls.read = bursty
    monkeypatch.setattr(live.cv2, "VideoCapture", cls)
    src, *_ = _record(tmp_path, 1.0, record_probe_s=.6)
    assert src.record_fps_source == "measured" and src.record_fps == pytest.approx(25., rel=.05)


def test_close_before_probe_finishes_still_writes_all_frames(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 40., 0.)
    src, times, file_fps, _, decoded, actual = _record(tmp_path, .25, record_probe_s=5.)
    assert decoded == len(times) == src.recorded >= 4
    assert src.record_fps_source == "measured" and file_fps == pytest.approx(actual, rel=.1)


def test_low_fps_camera_waits_for_enough_frames(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 8., 0.)            # 8 帧/秒：1 秒只有 8 帧，要攒够 record_probe_frames 帧再定
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path), "record_probe_s": .5,
                                "record_probe_frames": 12}, "live_fps")
    try:
        time.sleep(1.0)
        assert src.record_fps == 0. and src.recorded >= 8     # 还在攒帧，一帧没丢
        time.sleep(.8)
        assert src.record_fps == pytest.approx(8., rel=.05)
    finally:
        src.close()


def test_reported_fps_kept_only_when_it_matches(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 30., 30.)           # 相机报 30，实际也是 30：用报告值
    src, *_ = _record(tmp_path, .8, record_probe_s=.4)
    assert src.record_fps_source == "camera" and src.record_fps == 30.


def test_wrong_reported_fps_is_overridden(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 10., 30.)           # 相机报 30，实际只有 10（如暗处自动曝光）：按实测
    src, times, file_fps, *_ , actual = _record(tmp_path, 1.0, record_probe_s=.5)
    assert src.record_fps_source == "measured"
    assert file_fps == pytest.approx(actual, rel=.05) and file_fps < 15.


def test_fixed_record_fps(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 50., 0.)
    src, _, file_fps, *_ = _record(tmp_path, .3, record_fps=12)
    assert src.record_fps_source == "fixed" and file_fps == pytest.approx(12., abs=.01)


def test_rate_change_after_probe_is_reported(monkeypatch, tmp_path):
    cls = type("Cam", (PacedCapture,), {"period": 1 / 50., "reported_fps": 0.})
    original = cls.read

    def slower(self):                            # 0.3 秒后帧率掉到 1/3：mp4 只能存一个帧率，要提示以 CSV 为准
        if self.t0 is not None and time.perf_counter() - self.t0 > .3:
            self.period = 3 / 50.
            self.t0, self.n = time.perf_counter(), 1
            cls.read = original
        return original(self)
    cls.read = slower
    monkeypatch.setattr(live.cv2, "VideoCapture", cls)
    src, *_ = _record(tmp_path, 1.5, record_probe_s=.2, record_probe_frames=5)
    assert src.record_fps_source == "measured" and src.record_fps > 30.
    assert "CSV" in src.record_note


def test_bad_record_fps_disables_recording_only(monkeypatch, tmp_path):
    _camera(monkeypatch, 1 / 50., 0.)
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path), "record_fps": "fast"}, "live_bad")
    try:
        assert "record_fps" in src.record_error and src.record_path is None
        assert src.read()[1] is not None       # 录不了不影响实时分析
    finally:
        src.close()
