"""Child process of test_vehicle_gui: the real entry point run_gui() with auto output on (dry run) and frames
arriving at 20 Hz. Once the vehicle is rolling, the info panel raises on every frame, as a display bug would.

  python slot_error_session.py <folder for the command record>

Prints "name: value" lines for the test. Without the error reporter PyQt5 ends the process at the first failing
frame (exit code 0xC0000409 on Windows) and nothing after "before the error" is printed.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtCore import QObject, QTimer, pyqtSignal  # noqa: E402
from PyQt5.QtGui import QImage  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav import config as settings  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.gui import app as gui_app  # noqa: E402
from ruralav.gui import main_window  # noqa: E402
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402

AFTER_FRAMES = 50          # 2.5 s after the first error: time to park and select neutral


class Worker(QObject):
    """Stands in for the playback thread; like a thread, it reports "finished" after stop() has returned."""
    opened = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    ended = pyqtSignal()
    finished = pyqtSignal()

    def __init__(self, cfg, path, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.path, self.layers, self.playing, self.running = path, {}, True, False

    def start(self):
        self.running = True

    def stop(self):
        if self.running:
            QTimer.singleShot(0, self._finish)

    def _finish(self):
        self.running = False
        self.finished.emit()

    def isRunning(self):
        return self.running

    def send(self, *cmd):
        pass


def main(log_dir: str) -> int:
    # This subprocess does not inherit the pytest fixtures that isolate the operator's settings.
    settings.vehicle_settings_path = lambda: Path(log_dir) / 'vehicle_adjustment.json'
    settings.vehicle_history_path = lambda: Path(log_dir) / 'vehicle_history.json'

    def config(path=None):
        cfg = load_config()
        # Never the operator's saved link: this session only records the commands.
        cfg["vehicle"]["transport"]["dry_run"] = True
        cfg["vehicle"]["log"]["dir"] = log_dir
        return cfg

    windows = []

    class Window(main_window.MainWindow):
        def __init__(self, *args):
            super().__init__(*args)
            windows.append(self)

    main_window.PlaybackWorker, main_window.load_config, main_window.MainWindow = Worker, config, Window
    image = QImage(64, 36, QImage.Format_RGB32)
    image.fill(0)
    state = {"stage": "open", "frame": 0, "faults": 0, "end_at": None}

    def say(name, value):
        print(f"{name}: {value}", flush=True)

    def step():
        win = windows[0]
        if win.worker is None or state["stage"] == "closed":
            return
        link = win.vehicle.link
        if state["stage"] == "open":
            win.worker.opened.emit({"fps": 20, "frames": 20000, "path": "test.mp4", "info": {
                "calibrated": False, "camera_note": "参考值", "horizon_v_px": 200, "pitch_deg": 4, "yaw_deg": 0,
                "segmenter": "SegFormer", "device": "cpu", "profile": "测试"}})
            win.vehicle.connect_button.click()
            state["stage"] = "connect"
            return
        if state["stage"] == "connect":
            if not link.snapshot()["usable"]:
                return
            win.vehicle.refresh()
            win.vehicle.auto_button.click()
            state["stage"] = "drive"
        if state["stage"] == "drive" and link.snapshot()["motion"] == "rolling":
            snapshot = link.snapshot()
            say("before the error", f"engaged {snapshot['engaged']}, motion {snapshot['motion']}")

            def broken(packet):
                state["faults"] += 1
                raise RuntimeError("测试：信息栏出错")

            win.panel.update_result = broken
            state["stage"], state["end_at"] = "after", state["frame"] + AFTER_FRAMES
        index = state["frame"]
        state["frame"] += 1
        turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
        result = FrameResult(index, index / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                             steering_wheel_turn=turn)
        win.worker.frame_ready.emit({"image": image, "bev": image, "result": result, "proc_ms": 10, "fps": 20,
                                     "playing": True})
        if state["stage"] == "after" and state["frame"] >= state["end_at"]:
            state["stage"] = "closed"
            snapshot = link.snapshot()
            say("frames that failed", state["faults"])
            say("after the error", f"engaged {snapshot['engaged']}, motion {snapshot['motion']}, gear {snapshot['gear']}")
            from ruralav.vehicle import protocol

            driving = [command.text for command in link.transport.sent if command is not protocol.STATUS_POLL]
            say("last commands", " ".join(driving[-4:]))
            from ruralav.gui.errors import ErrorDialog

            boxes = [w for w in QApplication.topLevelWidgets() if isinstance(w, ErrorDialog) and w.isVisible()]
            say("message", " | ".join([boxes[0].windowTitle(), boxes[0].message.text().replace("\n", " ")]) if boxes
                else "none")
            for box in boxes:                       # the operator reads it and clicks OK
                box.close()
            win.close()

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(step)
    QTimer.singleShot(0, timer.start)
    code = gui_app.run_gui("test.mp4")
    say("run_gui returned", code)
    return code


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main(sys.argv[1]))
