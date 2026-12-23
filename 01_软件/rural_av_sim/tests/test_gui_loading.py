"""Opening must be visible immediately and remain busy until an actual frame arrives."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
import pytest  # noqa: E402
from PyQt5.QtCore import QObject, QTimer, pyqtSignal  # noqa: E402
from PyQt5.QtGui import QImage  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from ruralav.gui import main_window, worker as worker_module  # noqa: E402
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput  # noqa: E402


class ControlledWorker(QObject):
    opened = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    ended = pyqtSignal()
    finished = pyqtSignal()

    def __init__(self, cfg, path, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.path, self.layers, self.playing = path, {}, False
        self.running, self.stopped = False, False

    def start(self):
        self.running = True

    def stop(self):
        self.stopped = True

    def isRunning(self):
        return self.running

    def send(self, *cmd):
        pass

    def wait(self, *_):
        raise AssertionError("Opening/closing must not block the GUI thread")

    def finish(self):
        self.running = False
        self.finished.emit()


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    monkeypatch.setattr(main_window, "PlaybackWorker", ControlledWorker)
    win = main_window.MainWindow()
    win.resize(1280, 720)
    win.show()
    app.processEvents()
    yield win
    win._pending_path = None
    if win.worker:
        win.worker.finish()
    win.close()
    app.processEvents()


def metadata(path="test.mp4"):
    return {"fps": 16, "frames": 160, "path": path, "info": {
        "calibrated": False, "camera_note": "参考值", "horizon_v_px": 200,
        "pitch_deg": 4, "yaw_deg": 0, "segmenter": "SegFormer", "device": "cpu", "profile": "测试"}}


def frame():
    img = QImage(1280, 720, QImage.Format_RGB32)
    img.fill(0)
    return {"image": img, "bev": img, "result": FrameResult(0, 0, RoadGeometry(), SteeringOutput()),
            "proc_ms": 10, "fps": 16}


def test_loading_immediate_and_not_finished_at_metadata(app, window):
    window.open_video("test.mp4")
    assert window.worker is None  # the busy state precedes asynchronous startup
    assert window.view.loading and window.view.loading_overlay.isVisible()
    assert not window.controls.isEnabled() and not window.export_action.isEnabled()
    app.processEvents()
    current = window.worker
    current.opened.emit(metadata())
    current.status.emit("正在处理首帧画面…")
    assert window.meta is not None and window.view.loading
    assert window.view.loading_timer.isActive()
    assert window.view.loading_stage.text() == "正在处理首帧画面…"
    current.frame_ready.emit(frame())
    assert not window.view.loading and not window.view.loading_overlay.isVisible()
    assert not window.view.loading_timer.isActive()
    assert window.controls.isEnabled() and window.export_action.isEnabled()


def test_switch_waits_asynchronously_and_ignores_previous_signals(app, window):
    window.open_video("first.mp4")
    app.processEvents()
    old = window.worker
    old.opened.emit(metadata("first.mp4"))
    old.frame_ready.emit(frame())
    window.open_video("second.mp4")
    assert window.plot.cur is None and not window.plot.data
    assert window.panel.vals["status"].text() == "正在加载视频"
    assert old.stopped and window.worker is old
    assert window.view.loading and window.meta is None
    ticks = []
    QTimer.singleShot(0, lambda: ticks.append(True))
    app.processEvents()
    assert ticks  # the UI event loop is free while the old worker finishes
    old.frame_ready.emit(frame())
    old.status.emit("就绪")
    assert window.view.loading and window.view._img is None
    assert window.view.loading_stage.text() == "正在结束上一个视频的处理…"
    old.finish()
    app.processEvents()
    assert window.worker is not old and window.worker.path == "second.mp4"
    assert window.view.loading


def test_failure_stops_loading_and_allows_retry(app, window, monkeypatch):
    messages = []
    monkeypatch.setattr(main_window.QMessageBox, "critical", lambda *args: messages.append(args))
    window.open_video("broken.mp4")
    app.processEvents()
    current = window.worker
    current.failed.emit("RuntimeError: 视频文件损坏")
    assert messages and not window.view.loading
    assert window.view.loading_overlay.isVisible()
    assert window.view.loading_title.text() == "视频加载失败"
    assert not window.view.loading_timer.isActive()
    assert not window.controls.isEnabled() and window.meta is None
    current.finish()
    window.open_video("retry.mp4")
    app.processEvents()
    assert window.view.loading and window.worker.path == "retry.mp4"


def test_closing_during_initialization_keeps_worker_alive_until_finished(app, window):
    window.open_video("test.mp4")
    app.processEvents()
    current = window.worker
    window.close()
    assert current.stopped and window.isVisible()
    assert window.worker is current
    current.finish()
    app.processEvents()
    assert window.worker is None and not window.isVisible()


@pytest.mark.parametrize("first_frame", [True, False])
def test_worker_ready_follows_first_frame_and_empty_video_fails(monkeypatch, first_frame):
    class Source:
        width, height, fps, frame_count = 1280, 720, 16, 160
        def __init__(self, *_):
            self.closed = False
        def close(self):
            self.closed = True

    class Pipe:
        def __init__(self, cfg, *_args, **_kwargs):
            self.cfg, self.cam = cfg, None
        def describe(self):
            return {}

    monkeypatch.setattr(worker_module, "VideoSource", Source)
    monkeypatch.setattr(worker_module, "Pipeline", Pipe)
    monkeypatch.setattr(worker_module, "Renderer", lambda *_: None)
    current = worker_module.PlaybackWorker({}, "test.mp4")
    events = []
    current.status.connect(events.append)
    current.opened.connect(lambda _: events.append("opened"))
    current.failed.connect(lambda _: events.append("failed"))

    def advance():
        if first_frame:
            events.append("first_frame")
            current._quit = True
        return first_frame

    monkeypatch.setattr(current, "_advance", advance)
    current.run()
    if first_frame:
        assert events.index("opened") < events.index("正在处理首帧画面…") < events.index("first_frame") < events.index("就绪")
        assert "failed" not in events
    else:
        assert "failed" in events and "就绪" not in events
    assert current.src.closed
