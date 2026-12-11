"""The real application on the real Windows display backend, without putting its windows on the screen.

  python gui_session_windows_backend.py <pid of a simulated vehicle listening on UDP 8080>     run from 01_软件/rural_av_sim

What is real: the entry point run_gui(), the main window, the playback thread, the recognition pipeline with
its models on a recording, the vehicle window, the link by UDP to the simulated vehicle (tools/sim_vehicle.py),
Qt's Windows platform plugin with this display's scaling and fonts. The windows carry WA_DontShowOnScreen, so
nothing appears on the desktop and no focus is taken; they are rendered to PNG files instead.

What is not: mouse and keyboard. Buttons are clicked and actions triggered from inside the program, so this
does not show that a real key press reaches the right window.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = Path.cwd()
PROJECT = APP.parents[1]
RECORD = Path(__file__).resolve().parents[1] / "联调"
VIDEO = PROJECT / "02_原始数据" / "行车录像" / "云E29415_1.mp4"
START_FRAME = 14400                       # 900 s: straight road, the stretch used in the earlier sessions
sys.path.insert(0, str(APP))
os.environ.pop("QT_QPA_PLATFORM", None)

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtCore import QObject, Qt, QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui import app as gui_app  # noqa: E402
from ruralav.gui import errors, main_window, vehicle_panel  # noqa: E402

lines = []


def say(text):
    lines.append(f"{time.strftime('%H:%M:%S')}  {text}")
    print(lines[-1], flush=True)


def config(path=None):
    cfg = load_config()
    # The operator's saved link (UDP to 127.0.0.1:8080, sending), set here so that nothing is read from or
    # written to configs/vehicle_adjustment.json.
    cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=8080, dry_run=False)
    cfg["vehicle"]["log"]["dir"] = log_dir
    return cfg


class Window(main_window.MainWindow):
    def __init__(self, *args):
        super().__init__(*args)
        for widget in (self, self.vehicle):
            widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        windows.append(self)


class Dialog(errors.ErrorDialog):
    def __init__(self, *args):
        super().__init__(*args)
        self.setAttribute(Qt.WA_DontShowOnScreen, True)


def picture(widget, name):
    path = RECORD / f"D_实屏后端_{name}.png"
    image = widget.grab()
    image.save(str(path))
    say(f"    rendered {path.name}: {image.width()}x{image.height()} px")


def scenario(win):
    vehicle = win.vehicle
    link = lambda: vehicle.link.snapshot()                                   # noqa: E731
    screen = QApplication.primaryScreen()
    say(f"platform {QApplication.platformName()}; screen {screen.size().width()}x{screen.size().height()} logical px, "
        f"device pixel ratio {screen.devicePixelRatio():g}; version {__import__('ruralav').__version__}")
    yield lambda: win.meta is not None and not win._loading, 180, "the recording is open and its first frame shown"
    say(f"    window title: {win.windowTitle()} | controls enabled: {win.controls.isEnabled()}")
    win.slider.setValue(START_FRAME)                                         # as a key press on the slider does
    win._seek_keyboard(START_FRAME)
    yield lambda: win._seek_target is None and win.slider.value() == START_FRAME, 120, "jumped to 900 s"
    vehicle.show()
    vehicle.connect_button.click()
    yield lambda: link()["usable"], 10, "connected to the simulated vehicle"
    yield lambda: link()["connection"] == "online", 5, "the vehicle answered the status query"
    say(f"    link label: {vehicle.link_label.text()} | state: {vehicle.state_label.text()} | reply: {vehicle.vals['reply'].text()}")
    vehicle.auto_button.click()
    win.btn_play.click()
    yield lambda: link()["motion"] == "rolling" and link()["throttle"] == 185, 60, "playing: the vehicle started and cruises"
    yield lambda: False, 5, None                                             # five more seconds of cruising
    say(f"    status bar: {win.vehicle_status.text()} | frame {win.slider.value()} | {win.time_label.text()}")
    say(f"    panel: 转向 {win.angle_tabs.tabText(0)} | 状态 {win.panel.vals['status'].text()}")
    picture(win, "主窗口_行驶中")
    picture(vehicle, "车辆窗口_行驶中")

    subprocess.run(["taskkill", "/PID", sys.argv[1], "/F"], capture_output=True)
    gone = time.monotonic()
    say("-- the simulated vehicle's program is closed while the vehicle cruises")
    yield lambda: not link()["usable"], 10, "the link noticed"
    noticed = time.monotonic() - gone
    yield lambda: False, .4, None                                            # the window refreshes every 150 ms
    say(f"    {noticed:.1f} s after it was closed | state: {vehicle.state_label.text()} | "
        f"status bar: {win.vehicle_status.text()}")
    say(f"    auto output button checked {vehicle.auto_button.isChecked()}, enabled {vehicle.auto_button.isEnabled()}; "
        f"emergency stop enabled {vehicle.stop_button.isEnabled()}; connect enabled {vehicle.connect_button.isEnabled()}")
    picture(vehicle, "车辆窗口_链路不通")
    seen = set()
    yield lambda: seen.add(vehicle.state_label.text()), 3, None
    say(f"    over the next 3 s the state label read: {sorted(seen)}")

    second = subprocess.Popen([sys.executable, "tools/sim_vehicle.py", "--udp", "8080", "--log",
                               str(RECORD / "D_实屏后端_模拟车辆_第2次_指令记录.csv")], cwd=APP,
                              stdout=open(RECORD / "D_实屏后端_模拟车辆_第2次_终端输出.log", "w", encoding="utf-8"),
                              stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    children.append(second)
    back = time.monotonic()
    say("-- the simulated vehicle's program is started again; nobody clicks 连接")
    yield lambda: link()["connection"] == "online", 15, "the link is back"
    returned = time.monotonic() - back
    yield lambda: vehicle.auto_button.isEnabled(), 3, None                   # the window refreshes every 150 ms
    say(f"    {returned:.1f} s after it was started | state: {vehicle.state_label.text()} | "
        f"status bar: {win.vehicle_status.text()} | 当前动作: {vehicle.vals['note'].text()} | auto output {link()['engaged']}")
    vehicle.auto_button.click()
    yield lambda: link()["motion"] == "rolling", 30, "auto output switched on again: the vehicle drives"

    win.btn_play.click()                                                      # pause
    yield lambda: link()["motion"] == "braked", 10, "paused: the watchdog braked"
    win.layer_boxes["obstacles"].click()
    win.layer_boxes["obstacles"].click()
    yield lambda: False, 2.5, None
    say(f"    two layer switches while paused; vehicle {link()['motion']}; note: {link()['note']}")
    win.btn_play.click()
    yield lambda: link()["motion"] == "rolling", 30, "playing again: the vehicle started again"
    win.vehicle_stop_action.trigger()                                         # what Esc in the main window triggers
    yield lambda: link()["motion"] == "estop" and not link()["busy"], 5, "emergency stop"
    yield lambda: False, .4, None
    say(f"    state: {vehicle.vals['motion'].text()} | note: {vehicle.vals['note'].text()} | status bar: {win.vehicle_status.text()}")
    vehicle.reset_button.click()
    yield lambda: vehicle.auto_button.isEnabled(), 3, None
    vehicle.auto_button.click()
    yield lambda: link()["motion"] == "rolling", 30, "released and switched on again: the vehicle drives"

    dialog = vehicle_panel.VehicleSettingsDialog(vehicle.options)
    dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
    dialog.show()
    say(f"    settings dialog: 链路检查间隔 = {dialog.status_interval.text()}; values()['timing'] = {dialog.values()['timing']}")
    picture(dialog, "设置窗口")
    dialog.close()
    box = QMessageBox(QMessageBox.Information, "角度定义", main_window.ANGLE_HELP, QMessageBox.Ok, win)
    box.setAttribute(Qt.WA_DontShowOnScreen, True)
    box.open()
    yield lambda: box.isVisible(), 3, "a message box of the application opens on this backend"
    box.close()

    reporter = win.findChild(errors.ErrorReporter)
    QTimer.singleShot(0, lambda: {}["测试：槽函数出错"])
    yield lambda: reporter.box is not None, 5, "an error in a slot: the program goes on and reports it"
    yield lambda: not link()["busy"], 10, None
    say(f"    auto output {link()['engaged']}; vehicle {link()['motion']}, gear {link()['gear']}; "
        f"message: {reporter.box.message.text().splitlines()[-1]}")
    picture(reporter.box, "出错提示")
    reporter.box.close()
    picture(vehicle, "车辆窗口_出错后已停车")
    say(f"    commands sent {link()['sent']}, failed {link()['failed']}")
    kept["record"] = link()["log_path"]
    say("-- closing the main window")
    win.close()
    yield lambda: not win.isVisible() and vehicle.link is None, 30, "main window closed"


class Runner(QObject):
    def __init__(self):
        super().__init__()
        self.steps, self.wait, self.started = None, None, time.monotonic()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def tick(self):
        if not windows:
            return
        if self.steps is None:
            self.steps = scenario(windows[0])
            self.advance(None)
            return
        condition, deadline, label, since = self.wait
        met = bool(condition())
        if met or time.monotonic() >= deadline:
            if label:
                say(f"{'ok ' if met else 'TIMED OUT '} {label} ({time.monotonic() - since:.1f} s)")
            self.advance(met)
        elif time.monotonic() - self.started > 600:
            say("TIMED OUT  the whole session")
            QApplication.quit()

    def advance(self, result):
        try:
            condition, timeout, label = self.steps.send(result)
            self.wait = (condition, time.monotonic() + timeout, label, time.monotonic())
        except StopIteration:
            self.timer.stop()
            QTimer.singleShot(500, QApplication.quit)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    import shutil

    RECORD.mkdir(parents=True, exist_ok=True)
    log_dir, windows, children, kept = tempfile.mkdtemp(prefix="ruralav_gui_"), [], [], {}
    main_window.load_config, main_window.MainWindow, errors.ErrorDialog = config, Window, Dialog
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)             # as run_gui does, before the application exists
    application = QApplication(sys.argv)
    runner = Runner()
    try:
        code = gui_app.run_gui(str(VIDEO))
        say(f"run_gui returned {code}")
    finally:
        time.sleep(1.)
        for child in children:
            child.kill()
        if kept.get("record"):
            shutil.copyfile(kept["record"], RECORD / "D_实屏后端_软件指令记录.csv")
        (RECORD / "D_实屏后端_界面会话.txt").write_text("\n".join(lines) + "\n", "utf8")
