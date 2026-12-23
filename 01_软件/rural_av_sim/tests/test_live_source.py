"""实时画面模式：取最新帧、丢旧帧、真实时刻、录制，以及操作员设定车速。"""
import csv
import io
import math
import struct
import time
from email.message import Message

import cv2
import numpy as np
import pytest

from ruralav import live
from ruralav.config import load_config
from ruralav.geometry.horizon import load_or_estimate
from ruralav.live import LiveSource, is_live, live_config, live_path, parse_source, session_name
from ruralav.planning.steering_wheel import SteeringWheelEstimator
from ruralav.speed import SpeedSource


class FakeCapture:
    """按固定节奏出帧的假摄像头；画面亮度 = 取帧序号 % 256，便于核对交出的是哪一帧。"""
    period = .005

    def __init__(self, source, api=None):
        self.n = 0
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        return 30. if prop == cv2.CAP_PROP_FPS else 0.

    def read(self):
        time.sleep(self.period)
        self.n += 1
        return True, np.full((48, 64, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_camera(monkeypatch):
    monkeypatch.setattr(live.cv2, "VideoCapture", FakeCapture)


def test_source_parsing_and_names():
    assert is_live("live:0") and is_live(" LIVE:rtsp://x") and not is_live("D:/a.mp4") and not is_live(None)
    assert parse_source("live:1") == 1 and parse_source("0") == 0
    url = "rtsp" + "://" + "admin" + ":" + "pw" + "@10.0.0.2/s"
    assert parse_source("live:" + url) == url
    assert "pw@" not in live.describe_source(url) and "10.0.0.2/s" in live.describe_source(url)
    assert live_path(0) == "live:0"
    with pytest.raises(ValueError):
        parse_source("live:  ")
    assert session_name({}, 0) == "live_camera0"
    assert session_name({"name": "云E29729 前"}, 0) == "live_云E29729_前"


def test_read_returns_newest_frame_and_counts_dropped(fake_camera):
    src = LiveSource("live:0", {"record": False})
    try:
        assert (src.width, src.height, src.fps) == (64, 48, 30.)
        i0, a = src.read()
        time.sleep(.17)                      # 留出线程取帧调度余量；处理慢时中间旧帧会被丢弃
        i1, b = src.read()
        assert (i0, i1) == (0, 1)            # 帧号连续：按交出的顺序编号
        assert src.dropped > 5               # 中间的旧帧丢掉，不排队
        assert int(b[0, 0, 0]) == src.grabbed % 256 or src.grabbed - int(b[0, 0, 0]) <= 2
        assert src.time_of(i1) - src.time_of(i0) >= .14   # 帧时间是真实间隔，不是 1/帧率
        assert src.capture_age_ms(i1) >= 0
        before = src.next_idx
        src.seek(0)                          # 不能跳转
        assert src.next_idx == before
    finally:
        src.close()
    assert src.cap.released


@pytest.mark.parametrize('source,navigation,decode', [
    ('http://127.0.0.1:18080/video', True, True),
    ('http://127.0.0.1:18080/video', False, True),
    ('http://127.0.0.1:18081/video', True, False),
    ('0', True, False),
])
def test_raw_mjpeg_is_camera_pixels_for_every_carla_profile(monkeypatch, source, navigation, decode):
    jpeg = cv2.imencode('.jpg', np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    comment = b'CARLA-LAMP-2' + struct.pack('>BH', 1, 150)
    marker = b'\xff\xfe' + struct.pack('>H', len(comment) + 2) + comment
    jpeg = jpeg[:2] + marker + jpeg[2:]
    part = (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode()
            + b'\r\n\r\n' + jpeg + b'\r\n')

    class Response(io.BytesIO):
        def __init__(self):
            super().__init__(part * 2 + b'--frame--\r\n')
            self.headers = Message()
            self.headers['Content-Type'] = 'multipart/x-mixed-replace; boundary=frame'

    monkeypatch.setattr(live, 'urlopen', lambda *args, **kwargs: Response())
    monkeypatch.setattr(live.cv2, 'VideoCapture', FakeCapture)
    src = LiveSource(source, {'carla_navigation': navigation})
    try:
        _, image = src.read()
        assert image.shape == (48, 64, 3)
        assert type(image) is np.ndarray
        assert src._carla_packets == decode
        if decode:
            assert not hasattr(image, 'carla_signal') and not image.any()
    finally:
        src.close()


def test_read_times_out_without_new_frames(fake_camera, monkeypatch):
    src = LiveSource("live:0", {"record": False, "frame_timeout_s": .3})
    try:
        src.read()
        monkeypatch.setattr(FakeCapture, "read", lambda self: (time.sleep(.01), (False, None))[1])
        time.sleep(.05)
        src.read()                           # 可能还有一帧在途
        t0 = time.perf_counter()
        idx, img = src.read()
        assert img is None and time.perf_counter() - t0 < 1.
        assert src.error
    finally:
        src.close()


def test_interrupt_wakes_waiting_read(fake_camera, monkeypatch):
    src = LiveSource("live:0", {"record": False, "frame_timeout_s": 5.})
    src.read()
    monkeypatch.setattr(FakeCapture, "read", lambda self: (time.sleep(.01), (False, None))[1])
    time.sleep(.05)
    src.read()
    src.interrupt()
    t0 = time.perf_counter()
    _, img = src.read()
    assert img is None and time.perf_counter() - t0 < .5
    src.close()


def test_recording_writes_video_and_times(fake_camera, tmp_path):
    src = LiveSource("live:0", {"record": True, "record_dir": str(tmp_path)}, "live_test")
    time.sleep(.1)
    src.close()
    videos = list(tmp_path.glob("live_test_*.mp4"))
    assert len(videos) == 1 and videos[0].stat().st_size > 0
    with open(next(tmp_path.glob("live_test_*_times.csv")), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == src.recorded >= 2
    times = [float(r["t_s"]) for r in rows]
    assert times == sorted(times) and times[0] == 0.


def test_open_failure_is_readable(monkeypatch):
    class Closed(FakeCapture):
        def isOpened(self):
            return False
    monkeypatch.setattr(live.cv2, "VideoCapture", Closed)
    with pytest.raises(IOError, match="无法打开实时画面"):
        LiveSource("live:3")


def test_live_config_and_operator_speed():
    cfg = live_config(load_config(), {"speed_kmh": 18, "name": "x"})
    assert cfg["live"]["active"] and not cfg["camera"]["auto_horizon"]
    assert cfg["steering_wheel"]["sensor_csv"] is None
    speed = SpeedSource(cfg, "live_x")
    v, source = speed.observed_at(12.3)
    assert math.isclose(v, 5.) and source == "live_operator"
    assert source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES
    assert speed.observation_key_at(12.3) is None
    assert "不是实测" in speed.prediction_label
    assert speed.set_live_kmh(0) == 0 and speed.observed_at(1.)[0] == 0.
    assert math.isnan(speed.set_live_kmh(-1)) and speed.observed_at(1.) == (pytest.approx(math.nan, nan_ok=True), "unavailable")
    assert math.isnan(speed.set_live_kmh("abc"))


def test_latest_frame_live_config_skips_an_unused_frontend_process():
    base = load_config()
    latest = live_config(base, {"pipelined": False})
    pipelined = live_config(base, {"pipelined": True})
    assert latest["live"]["active"] and not latest["live"]["pipelined"]
    assert latest["frontend_process"] is False
    assert pipelined["frontend_process"] is True
    assert base["frontend_process"] is True


def test_recorded_video_speed_unchanged():
    # 录像模式不受影响：没有 live.active 时仍走 OSD / 常数逻辑。
    speed = SpeedSource(load_config(), "D:/nowhere/clip.mp4")
    assert not speed.live and speed.observed_at(1.) == (pytest.approx(math.nan, nan_ok=True), "unavailable")


def test_horizon_skips_non_file_sources():
    assert load_or_estimate(load_config(), "live_camera0", None, None) is None
