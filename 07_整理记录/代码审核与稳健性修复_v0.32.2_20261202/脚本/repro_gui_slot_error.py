"""Reproduce: auto output is on, the vehicle is rolling, and a slot of the main window raises
(here: the info panel fails on a frame, as a display bug would). What happens to the vehicle?

  python <this file> [--fault once|always]          run from 01_软件/rural_av_sim

The simulated vehicle (tools/sim_vehicle.py, UDP) runs in this process. The real main window, started
through ruralav.gui.app.run_gui, runs in a child process on a worker that delivers frames at 20 Hz and is
connected to the simulated vehicle by UDP.
"""
import argparse
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def child(port: int, fault: str) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ruralav import pipeline  # noqa: F401  (torch before Qt on Windows)
    from PyQt5.QtCore import QObject, QTimer, pyqtSignal
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication

    from ruralav.config import load_config
    from ruralav.gui import app as gui_app
    from ruralav.gui import main_window
    from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput, VehicleTurn

    class Worker(QObject):
        opened = pyqtSignal(object)
        frame_ready = pyqtSignal(object)
        status = pyqtSignal(str)
        failed = pyqtSignal(str)
        ended = pyqtSignal()
        finished = pyqtSignal()

        def __init__(self, cfg, path, parent=None):
            super().__init__(parent)
            self.path, self.layers, self.playing, self.running = path, {}, True, False

        def start(self):
            self.running = True

        def stop(self):
            self.running = False
            self.finished.emit()

        def isRunning(self):
            return self.running

        def send(self, *cmd):
            pass

    def config(path=None):
        cfg = load_config()
        cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=port, dry_run=False)
        cfg["vehicle"]["log"]["dir"] = tempfile.mkdtemp(prefix="ruralav_repro_")
        return cfg

    windows = []

    class Window(main_window.MainWindow):
        def __init__(self, *args):
            super().__init__(*args)
            windows.append(self)

    main_window.PlaybackWorker, main_window.load_config, main_window.MainWindow = Worker, config, Window
    image = QImage(64, 36, QImage.Format_RGB32)
    image.fill(0)
    state = {"tick": 0, "frame": 0, "fault_at": None, "stage": "open", "faults": 0}

    def say(text):
        print(f"child {time.strftime('%H:%M:%S')}  {text}", flush=True)

    def step():
        state["tick"] += 1
        win = windows[0]
        if win.worker is None:
            return
        if state["stage"] == "open":
            win.worker.opened.emit({"fps": 20, "frames": 20000, "path": "test.mp4", "info": {
                "calibrated": False, "camera_note": "参考值", "horizon_v_px": 200, "pitch_deg": 4, "yaw_deg": 0,
                "segmenter": "SegFormer", "device": "cpu", "profile": "测试"}})
            win.vehicle.connect_button.click()
            state["stage"] = "connect"
        elif state["stage"] == "connect":
            if win.vehicle.link.snapshot()["usable"]:
                win.vehicle.refresh()
                win.vehicle.auto_button.click()
                state["stage"], state["fault_at"] = "drive", state["frame"] + 80       # 4 s of driving
                say("auto output on")
        if state["stage"] in ("drive", "after"):
            if state["stage"] == "drive" and state["frame"] == state["fault_at"]:
                say(f"vehicle before the error: motion {win.vehicle.link.snapshot()['motion']}; "
                    f"now the info panel starts to fail ({fault})")
                original = win.panel.update_result

                def broken(packet):
                    state["faults"] += 1
                    if fault == "once":
                        win.panel.update_result = original
                    raise RuntimeError("测试：信息栏在这一帧出错")

                win.panel.update_result = broken
                state["stage"], state["end_at"] = "after", state["frame"] + 60        # 3 s more
            index = state["frame"]
            state["frame"] += 1
            turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
            result = FrameResult(index, index / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                 steering_wheel_turn=turn)
            win.worker.frame_ready.emit({"image": image, "bev": image, "result": result, "proc_ms": 10, "fps": 20,
                                         "playing": True})
            if state["stage"] == "after" and state["frame"] >= state["end_at"]:
                snapshot = win.vehicle.link.snapshot() if win.vehicle.link else {}
                say(f"3 s after the error the window is still running: frames that failed {state['faults']}; "
                    f"auto output {snapshot.get('engaged')}; motion {snapshot.get('motion')}; note {snapshot.get('note')}")
                state["stage"] = "close"
                for widget in QApplication.topLevelWidgets():       # the operator dismisses any message box
                    if widget.isModal() and widget.isVisible():
                        texts = [getattr(widget, name).text().replace("\n", " ") for name in ("message", "informative")
                                 if hasattr(widget, name)]
                        say(f"message shown: {widget.windowTitle()} | " + " | ".join(texts))
                        widget.close()
                win.close()
                say("main window closed by the operator")

    QApplication.setQuitOnLastWindowClosed(True)
    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(step)
    QTimer.singleShot(0, timer.start)
    code = gui_app.run_gui("test.mp4")
    say(f"run_gui returned {code}")
    return code


def parent(fault: str) -> None:
    from tools import sim_vehicle

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    station = sim_vehicle.Station(quiet=True)
    station.say = lambda text: None
    thread = threading.Thread(target=sim_vehicle.serve_udp, args=(station, port), daemon=True)
    thread.start()
    time.sleep(.3)

    def vehicle():
        with station.lock:
            station.vehicle.advance(time.monotonic())
            return station.vehicle.status()

    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="offscreen")
    process = subprocess.Popen([sys.executable, __file__, "--child", str(port), "--fault", fault], cwd=Path.cwd(), env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        out, err = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        process.kill()
        out, err = process.communicate()
        out += "\n(child killed after 120 s)"
    print(f"--- fault: {fault}")
    print(out.strip())
    errors = [line for line in err.splitlines() if "RuntimeError" in line or "Fatal" in line or "Aborted" in line]
    print("child stderr (errors):", errors[-3:])
    print(f"child exit code: {process.returncode} ({process.returncode & 0xFFFFFFFF:#010x})")
    with station.lock:
        received = [text for _, text in station.vehicle.received]
    print("last commands the vehicle received:", received[-6:])
    print("vehicle when the software is gone:", vehicle())
    time.sleep(3.)
    print("vehicle 3 s later:                ", vehicle())
    print("protocol violations:", station.vehicle.violations)
    station.stop.set()
    thread.join(2)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--child", type=int)
    a.add_argument("--fault", choices=("once", "always"), default="always")
    args = a.parse_args()
    if args.child:
        import multiprocessing
        multiprocessing.freeze_support()
        sys.exit(child(args.child, args.fault))
    parent(args.fault)
