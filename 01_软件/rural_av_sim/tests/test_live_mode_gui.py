"""实时画面模式的主窗口 / 工作线程，以及录像（离线）模式与修改前一致。

不打开真实摄像头：ruralav.live 的 cv2.VideoCapture 换成假摄像头；识别流水线和绘制换成轻量替身。
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
import importlib.util  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav import config, live  # noqa: E402
from ruralav.gui import main_window, worker as worker_module  # noqa: E402
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput  # noqa: E402

BACKUP = Path("D:/codex_paper/自动驾驶项目/07_整理记录/实时画面模式_v0.35.0_20261211/修改前备份")
INFO = {"calibrated": False, "camera_note": "参考值", "horizon_v_px": 20, "pitch_deg": 4, "yaw_deg": 0,
        "segmenter": "SegFormer", "device": "cpu", "profile": "测试"}


class FakeCamera:
    """假摄像头：fail=True 时 read() 取不到画面（模拟拔线 / 断流）。"""
    fail = False
    opened = []

    def __init__(self, source, api=None):
        self.n = 0
        FakeCamera.opened.append(source)

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        return 30. if prop == cv2.CAP_PROP_FPS else 0.

    def read(self):
        time.sleep(.01)
        if FakeCamera.fail:
            return False, None
        self.n += 1
        return True, np.full((48, 64, 3), self.n % 256, np.uint8)

    def release(self):
        pass


class FakeSpeed:
    def __init__(self, kmh):
        self.values = [kmh]

    def set_live_kmh(self, kmh):
        value = float(kmh)
        self.values.append(value)
        return value


class FakePipe:
    instances = []

    def __init__(self, cfg, name, width, height, progress=None, front_process=False):
        self.cfg, self.name, self.cam = cfg, name, None
        self.metric_depth = None
        self.speed = FakeSpeed((cfg.get("live") or {}).get("speed_kmh"))
        self.processed = []
        self.closed = False
        FakePipe.instances.append(self)

    def describe(self):
        return dict(INFO)

    def process(self, idx, t, img, lookahead=None):
        self.processed.append(idx)
        return FrameResult(idx, t, RoadGeometry(), SteeringOutput())

    def reset(self):
        pass

    def close(self):
        self.closed = True


class FakeRenderer:
    def __init__(self, *_):
        pass

    def draw(self, img, *_):
        return np.ascontiguousarray(img)

    def draw_bev(self, *_):
        return np.zeros((30, 30, 3), np.uint8)


class FakeVideo:
    """录像替身：16 帧/秒、160 帧。"""
    width, height, fps, frame_count = 64, 48, 16., 160

    def __init__(self, path):
        self.path, self.next_idx = path, 0

    def read(self):
        if self.next_idx >= self.frame_count:
            return self.next_idx, None
        idx, self.next_idx = self.next_idx, self.next_idx + 1
        return idx, np.zeros((48, 64, 3), np.uint8)

    def time_of(self, idx):
        return idx / self.fps

    def seek(self, idx):
        self.next_idx = idx

    def close(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    FakeCamera.fail, FakeCamera.opened = False, []
    FakePipe.instances = []
    monkeypatch.setattr(live.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(worker_module, "Pipeline", FakePipe)
    monkeypatch.setattr(worker_module, "Renderer", FakeRenderer)
    monkeypatch.setattr(worker_module, "VideoSource", FakeVideo)
    # 操作员保存的实时画面选择（configs/live_adjustment.json）不能进测试，测试也不能写它。
    monkeypatch.setattr(config, "live_settings_path", lambda: tmp_path / "live_adjustment.json")


def until(app, condition, timeout=10.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(.01)
    app.processEvents()
    return condition()


@pytest.fixture
def window(app, fakes, monkeypatch):
    win = main_window.MainWindow()
    holds = []
    monkeypatch.setattr(win.vehicle, "hold", holds.append)
    win.holds = holds
    win.resize(1280, 720)
    win.show()
    app.processEvents()
    yield win
    win._pending_path = None
    win.close()
    # 退出不能卡住：工作线程收到 stop 后应很快结束，窗口随之关闭。
    assert until(app, lambda: win.worker is None and not win.isVisible(), 10.)


def open_live(app, win, **options):
    win._live_overrides.update({"source": 0, "record": False, "frame_timeout_s": .5, **options})
    win._rebuild_live_options()
    win.open_video(live.live_path(0))
    assert until(app, lambda: win.meta is not None and not win._loading and win.worker is not None)
    return win.worker


def open_recording(app, win, path="test.mp4"):
    win.open_video(path)
    assert until(app, lambda: win.meta is not None and not win._loading and win.worker is not None
                 and win.worker.path == path)
    return win.worker


def test_live_mode_controls_export_and_switch_back_to_recording(app, window, monkeypatch):
    messages = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: messages.append(args[1:]))
    current = open_live(app, window, speed_kmh=12.)
    assert current.live and FakeCamera.opened == [0]
    for w in (window.slider, window.btn_prev, window.btn_next, window.speed, window.btn_export):
        assert not w.isEnabled()
    assert not window.export_action.isEnabled()
    assert window.live_speed.isVisible() and window.live_speed.value() == 12.
    assert window.btn_play.text() == "开始 (空格)"
    assert "实时画面" in window.windowTitle() and "离线分析" not in window.windowTitle()
    assert window.time_label.text().startswith("实时 ")
    window.export()
    assert messages and "不能导出" in messages[-1][1] and window.exporter is None

    window.open_video("test.mp4")
    assert until(app, lambda: window.meta is not None and not window._loading and window.worker is not current)
    assert not window.worker.live and FakePipe.instances[-1].name == "test.mp4"
    for w in (window.slider, window.btn_prev, window.btn_next, window.speed, window.btn_export):
        assert w.isEnabled()
    assert window.export_action.isEnabled() and not window.live_speed.isVisible()
    assert window.btn_play.text() == "播放 (空格)"
    assert window.windowTitle().endswith("（离线分析）")
    assert "/" in window.time_label.text()


def test_live_keys_never_pause_silently_and_speed_box_reaches_worker(app, window):
    current = open_live(app, window, speed_kmh=10.)
    pipe = FakePipe.instances[-1]
    initial_speed = current.speed
    window._send("toggle")
    assert until(app, lambda: current.playing and window.btn_play.text() == "暂停 (空格)")
    for cmd in (("step", -1), ("jump", -2.), ("jump", 2.), ("seek", 0), ("speed", 4.)):
        window._send(*cmd)
    count = len(pipe.processed)
    assert until(app, lambda: len(pipe.processed) > count + 3)
    assert current.playing and current.speed == initial_speed   # 没被 Shift+← 悄悄暂停，也没改倍速
    window.live_speed.setValue(25.)
    assert until(app, lambda: pipe.speed.values[-1] == 25.)
    assert window._live_options["speed_kmh"] == 25. and window._live_overrides["speed_kmh"] == 25.
    window._send("toggle")
    assert until(app, lambda: not current.playing)
    assert window.holds[-1] == "播放暂停"


def test_speed_box_shows_what_the_worker_uses(app, window):
    open_live(app, window, speed_kmh=80.)                     # main.py live --speed 80：不能显示成 60
    pipe = FakePipe.instances[-1]
    assert window.live_speed.value() == 80. and pipe.speed.values == [80.]


def test_invalid_speed_is_shown_and_sent_as_stop(app, window):
    open_live(app, window, speed_kmh=None)
    pipe = FakePipe.instances[-1]
    assert window.live_speed.value() == 0.
    assert until(app, lambda: pipe.speed.values[-1] == 0.)


def test_camera_loss_holds_vehicle_and_start_resumes(app, window):
    current = open_live(app, window)
    window._send("toggle")
    assert until(app, lambda: current.playing)
    FakeCamera.fail = True
    assert until(app, lambda: "实时画面中断" in window.holds, 5.)
    assert not current.playing and window.btn_play.text() == "开始 (空格)"
    assert "实时画面中断" in window.statusBar().currentMessage()
    FakeCamera.fail = False
    pipe = FakePipe.instances[-1]
    count = len(pipe.processed)
    window._send("toggle")
    assert until(app, lambda: current.playing and len(pipe.processed) > count + 2)


def test_reloading_config_keeps_choices_and_applies_new_live_section(app, window, monkeypatch, tmp_path):
    current = open_live(app, window, speed_kmh=15.)
    overlay = tmp_path / "other.yaml"
    overlay.write_text("live:\n  frame_timeout_s: 0.7\n  backend: msmf\n", encoding="utf-8")
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (str(overlay), ""))
    window.choose_config()
    assert window._live_options["backend"] == "msmf" and window._live_options["frame_timeout_s"] == .5
    assert window._live_options["record"] is False and window._live_options["speed_kmh"] == 15.
    assert until(app, lambda: window.worker is not None and window.worker is not current and window.meta is not None
                 and not window._loading)
    assert window.worker.live and window.worker.live_options["backend"] == "msmf"
    assert window.live_speed.value() == 15.


def test_steering_csv_cannot_bind_to_live_source(app, window, monkeypatch):
    messages, saved = [], []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: messages.append(args[1:]))
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *a, **k: ("x.csv", ""))
    monkeypatch.setattr(window, "_save_steering_options", saved.append)
    open_live(app, window)
    window.choose_steering_csv()
    assert messages and not saved


def test_worker_drops_stale_live_lookahead_on_pause_only_in_live_mode(fakes):
    cfg = config.load_config()
    live_worker = worker_module.PlaybackWorker(cfg, "live:0", live_options={"pipelined": True})
    live_worker.pipe = FakePipe(cfg, "live_camera0", 64, 48)
    live_worker.src = FakeVideo("x")
    live_worker.playing, live_worker._ahead = True, (7, np.zeros((48, 64, 3), np.uint8))
    live_worker._handle(("toggle",))
    assert not live_worker.playing and live_worker._ahead is None and live_worker.pipe.processed == [7]

    recording = worker_module.PlaybackWorker(cfg, "test.mp4")
    recording.pipe = FakePipe(cfg, "test.mp4", 64, 48)
    ahead = (7, np.zeros((48, 64, 3), np.uint8))
    recording.playing, recording._ahead = True, ahead
    recording._handle(("pause",))
    assert recording._ahead is ahead and recording.pipe.processed == []     # 录像：与修改前相同


def test_recording_worker_ignores_live_paths():
    w = worker_module.PlaybackWorker(config.load_config(), "D:/videos/clip.mp4")
    assert not w.live and w.live_options == {}


# ---------------------------------------------------------------- 与修改前的源码逐项比较（录像模式）
def _baseline(module_name, relative):
    path = BACKUP / relative
    if not path.is_file():
        pytest.skip("没有修改前备份")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recording_speed_source_matches_pre_change_code(tmp_path):
    old = _baseline("ruralav._baseline_speed", "ruralav/speed.py")
    from ruralav.speed import SpeedSource
    speed_csv = tmp_path / "speed.csv"
    speed_csv.write_text("t_s,speed_kmh\n0,10\n1,20\n2,\n3,35\n", encoding="utf-8")
    osd = tmp_path / "clip_osd.csv"
    osd.write_text("t_s,speed_kmh,raw_speed\n0,10,10KM/H\n0.5,,11RM/H\n1,12,12KM/H\n3,40,40KM/H\n", encoding="utf-8")
    cases = []
    base = config.load_config()
    assert "live" in base and not base["live"].get("active")
    for speed, prediction in (({"source": "osd_csv", "osd_csv": str(speed_csv)}, {"osd_csv": str(osd)}),
                              ({"source": "constant"}, {"osd_csv": str(osd), "speed_source": "constant"}),
                              ({"source": "constant"}, {"osd_csv": None})):
        cfg = config.deep_merge(base, {"speed": speed, "prediction": prediction})
        cases.append(cfg)
    for cfg in cases:
        a, b = SpeedSource(cfg, "D:/videos/clip.mp4"), old.SpeedSource(cfg, "D:/videos/clip.mp4")
        assert (a.label, a.prediction_label) == (b.label, b.prediction_label)
        for t in (-1., 0., .25, .5, .9, 1., 1.7, 2.6, 3., 5., math.nan):
            assert a.at(t) == pytest.approx(b.at(t), nan_ok=True)
            va, sa = a.observed_at(t)
            vb, sb = b.observed_at(t)
            assert sa == sb and va == pytest.approx(vb, nan_ok=True)
            assert a.observation_key_at(t) == b.observation_key_at(t)


def test_recording_horizon_cache_matches_pre_change_code(tmp_path):
    old = _baseline("ruralav.geometry._baseline_horizon", "ruralav/geometry/horizon.py")
    from ruralav.geometry import horizon
    cfg = config.load_config(overrides={"device": "cpu", "camera": {"auto_horizon_dir": str(tmp_path / "cache")}})
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clip")
    assert horizon.cache_path(cfg, video) == old.cache_path(cfg, video)
    off = config.deep_merge(cfg, {"camera": {"auto_horizon": False}})
    assert horizon.load_or_estimate(off, video, None, None) is None and old.load_or_estimate(off, video, None, None) is None
    with pytest.raises(RuntimeError):
        horizon.load_or_estimate(cfg, video, None, None)
    with pytest.raises(RuntimeError):
        old.load_or_estimate(cfg, video, None, None)
    p = horizon.cache_path(cfg, video)
    p.parent.mkdir(parents=True)
    p.write_text('{"vp_u": 1, "vp_v": 2}', encoding="utf-8")
    assert horizon.load_or_estimate(cfg, video, None, None) == old.load_or_estimate(cfg, video, None, None) == {
        "vp_u": 1, "vp_v": 2}
