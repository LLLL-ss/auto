"""The vehicle window: nothing is sent until the operator connects and enables auto output."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
import csv  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from PyQt5.QtCore import QObject, pyqtSignal  # noqa: E402
from PyQt5.QtGui import QImage  # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui import main_window, vehicle_panel  # noqa: E402
from ruralav.types import (Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput,  # noqa: E402
                           VehicleTurn)
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.transport import DryRunTransport, SendResult  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def quick_config(tmp_path):
    cfg = load_config()
    cfg["vehicle"]["timing"].update(command_interval_s=.02, watchdog_s=.5)
    cfg["vehicle"]["log"]["dir"] = str(tmp_path)
    return cfg


def result(idx, t, state="CRUISE", angle=0., kmh=None):
    """kmh: the recorded car's speed as read from the picture; None = it could not be read."""
    turn = VehicleTurn(valid=True, angle_deg=angle, measurement_kind="suggested", steering_ratio=15.)
    prediction = PredictionOutput() if kmh is None else PredictionOutput(raw_speed_mps=kmh / 3.6)
    return FrameResult(idx, t, RoadGeometry(), SteeringOutput(), advisory=Advisory(state), steering_wheel_turn=turn,
                       prediction=prediction)


def commands(transport):
    """What went out, without the periodic status query (AT+STA once a second while nothing else is sent)."""
    return [c.text for c in transport.sent if c is not protocol.STATUS_POLL]


def pump(app, window, seconds, start=0, **frame):
    """Feed frames at 20 Hz while the Qt event loop and the window refresh run."""
    count = int(seconds * 20)
    for i in range(count):
        window.on_frame(result(start + i, (start + i) / 20., **frame))
        app.processEvents()
        time.sleep(.05)
    window.refresh()
    return start + count


def until(app, window, condition, timeout=5.):
    """Wait for the link thread, then let the window show that state (the product refreshes on a timer)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        window.refresh()
        app.processEvents()
        if condition():
            window.refresh()
            app.processEvents()
            return True
        time.sleep(.02)
    return False


@pytest.fixture
def window(app, tmp_path):
    saved = []
    win = vehicle_panel.VehicleWindow(quick_config(tmp_path), saved.append)
    win.saved = saved
    win.show()
    app.processEvents()
    yield win
    win.shutdown()
    win.close()
    app.processEvents()


def test_idle_window_only_offers_connect_and_settings(app, window):
    assert window.link is None and not window.timer.isActive()
    assert window.connect_button.isEnabled() and window.settings_button.isEnabled()
    for widget in (window.disconnect_button, window.auto_button, window.stop_button, window.reset_button,
                   window.manual, window.manual_button, window.status_button):
        assert not widget.isEnabled()
    assert "192.168.1.9:8002" in window.link_label.text() and "演练" in window.link_label.text()
    window.on_frame(result(0, 0.))                       # frames before connecting are ignored
    window.emergency_stop()
    assert window.link is None


def test_relay_mode_warns_that_yunweb_turns_arrow_keys_into_vehicle_commands(app, window):
    assert window.relay_caution.isHidden()               # direct UDP by default: yunweb is not involved
    cfg = window.cfg
    cfg["vehicle"]["transport"].update(kind="http_relay", host="127.0.0.1", port=8080)
    window.set_config(cfg)
    assert not window.relay_caution.isHidden()
    assert "方向键" in window.relay_caution.text() and "yunweb.exe" in window.relay_caution.text()
    assert "yunweb 中继 http://127.0.0.1:8080/AutoID:255" in window.link_label.text()


def test_connect_enable_drive_stop_and_disconnect_in_dry_run(app, window):
    statuses = []
    window.status_text.connect(statuses.append)
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    assert isinstance(window.link.transport, DryRunTransport)
    assert window.state_label.text().startswith("演练模式") and window.auto_button.isEnabled()
    assert not window.settings_button.isEnabled() and window.manual.isEnabled()
    pump(app, window, .4, angle=60.)
    assert commands(window.link.transport) == ["AT+STA"]      # connected, auto output still off
    window.auto_button.click()
    assert window.auto_button.isChecked() and not window.manual.isEnabled()
    frames = pump(app, window, 2.6, angle=60.)
    sent = commands(window.link.transport)
    start = sent.index("AT+C200")
    # set_before_start: steered to the suggestion while the gears are selected; the start command follows.
    assert [c for c in sent[:start + 1] if not c.startswith("AT+T")] == [
        "AT+STA", "AT+Y254", "AT+X200", "AT+B249", "AT+D249", "AT+C200"]
    assert [c for c in sent[:start] if c.startswith("AT+T")] == ["AT+TM", "AT+TL2", "AT+TL4"]
    assert window.vals["gear"].text() == "前进挡" and window.vals["steer"].text() == "向左 4"
    assert "正常 → 巡航" in window.vals["target"].text()
    assert statuses[-1].startswith("车辆（演练）自动输出：前进挡 · 行驶")
    assert "AT+C200" in window.log.toPlainText()
    window.stop_button.click()
    assert until(app, window, lambda: commands(window.link.transport)[-1] == "AT+B1")
    pump(app, window, .3, start=frames)
    assert not window.auto_button.isEnabled() and window.reset_button.isEnabled()
    assert "急停锁定" in window.vals["motion"].text() and statuses[-1] == "车辆（演练）：急停锁定"
    window.reset_button.click()
    assert window.auto_button.isEnabled() and not window.auto_button.isChecked()
    link = window.link
    window.disconnect_button.click()
    assert until(app, window, lambda: window.link is None)
    assert link.snapshot()["connection"] == "idle" and statuses[-1] == ""
    assert window.connect_button.isEnabled() and not window.timer.isActive()


def test_the_window_says_why_the_vehicle_waits_when_the_picture_gives_no_steering_suggestion(app, window):
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    for i in range(50):                                  # 2.5 s of "正常" without a suggestion (a parked recording)
        window.on_frame(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=VehicleTurn()))
        app.processEvents()
        time.sleep(.05)
    window.refresh()
    assert commands(window.link.transport) == ["AT+STA", "AT+Y254", "AT+X200"]       # braked, never started
    assert window.vals["target"].text() == "正常 → 巡航；转向 —（没有转向建议，刹车等待）"
    assert window.vals["note"].text() == "没有转向建议：松油门并刹车（行驶建议：正常）"
    assert window.vals["motion"].text() == "刹车" and window.auto_button.isChecked()
    pump(app, window, 2.8, start=50, angle=60.)
    assert "AT+C200" in commands(window.link.transport)
    assert window.vals["target"].text() == "正常 → 巡航；转向 +4.00" and window.vals["motion"].text() == "行驶"


def test_the_window_says_that_the_vehicle_waits_because_the_recorded_car_stands_still(app, window):
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    count = pump(app, window, 2.4, angle=60., kmh=20.)
    assert window.vals["motion"].text() == "行驶" and window.vals["target"].text() == "正常 → 巡航；转向 +4.00"
    count = pump(app, window, .5, start=count, angle=60., kmh=0.)      # stopped, with a suggestion still shown
    assert commands(window.link.transport)[-2:] == ["AT+Y254", "AT+X200"]
    assert window.vals["target"].text() == "画面车速为 0（行驶建议：正常） → 刹车等待；转向 +4.00"
    assert window.vals["note"].text() == "刹车等待：画面车速为 0（行驶建议：正常）"
    assert window.vals["motion"].text() == "刹车" and window.auto_button.isChecked()
    pump(app, window, .8, start=count, angle=60., kmh=6.)
    assert commands(window.link.transport)[-1] != "AT+X200" and "AT+C200" in commands(window.link.transport)[-5:]
    assert window.vals["motion"].text() == "行驶" and window.vals["target"].text() == "正常 → 巡航；转向 +4.00"


def test_disconnect_parks_the_vehicle_without_blocking_the_event_loop(app, window):
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    pump(app, window, 2.4, angle=30.)
    link, transport = window.link, window.link.transport
    assert link.snapshot()["motion"] == "rolling"
    started = time.monotonic()
    window.disconnect_button.click()
    assert time.monotonic() - started < .2 and window.link is link       # returns at once; parking continues
    assert window.state_label.text() == "正在停车并断开…" and not window.auto_button.isEnabled()
    assert until(app, window, lambda: window.link is None)
    assert commands(transport)[-4:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"]


class Outage:
    """A link that confirms delivery and can be cut and restored."""
    kind, confirms_delivery = "tcp", True

    def __init__(self):
        self.sent, self.down = [], False

    def describe(self):
        return "测试链路"

    def send(self, command):
        if self.down:
            return SendResult(False, error="测试：链路断开")
        if command is not protocol.STATUS_POLL:
            self.sent.append(command.text)
        return SendResult(True)

    def read_reply(self):
        return ""

    def close(self):
        pass


def test_emergency_stop_stays_available_during_a_link_outage_and_is_delivered_afterwards(app, window, tmp_path):
    statuses = []
    window.status_text.connect(statuses.append)
    window.cfg["vehicle"]["timing"]["retry_s"] = .1
    transport = Outage()
    window.link = VehicleLink(window.cfg, transport, log_dir=tmp_path)
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    frames = pump(app, window, 3.)
    assert window.link.snapshot()["motion"] == "rolling" and window.stop_button.isEnabled()
    transport.down = True
    pump(app, window, .3, start=frames)
    window.stop_button.click()
    assert until(app, window, lambda: window.link.snapshot()["connection"] == "lost")
    assert window.stop_button.isEnabled() and not window.auto_button.isEnabled()
    assert window.state_label.text().startswith("链路中断") and "急停尚未送达" in window.vals["motion"].text()
    assert "尚未送达" in window.vals["note"].text() and statuses[-1] == "车辆：链路中断，急停尚未送达"
    transport.down = False                               # the link returns; the operator does nothing
    assert until(app, window, lambda: transport.sent[-1] == "AT+B1")
    assert until(app, window, lambda: not window.link.snapshot()["busy"])
    assert window.state_label.text() == "已连接" and "急停锁定" in window.vals["motion"].text()
    assert statuses[-1] == "车辆（实发）：急停锁定" and transport.sent.count("AT+B1") == 1


class Deaf(Outage):
    """Answers the status query until it goes deaf; what is sent to it still leaves without an error."""

    def __init__(self):
        super().__init__()
        self.deaf = False

    def read_reply(self):
        return "" if self.deaf else "STA 测试"


def test_the_window_says_when_the_vehicle_stops_answering_and_shows_the_link_again_once_it_answers(app, window, tmp_path):
    statuses = []
    window.status_text.connect(statuses.append)
    window.cfg["vehicle"]["timing"]["status_interval_s"] = .2
    window.cfg["vehicle"]["transport"]["return_delay_s"] = .05
    transport = Deaf()
    window.link = VehicleLink(window.cfg, transport, log_dir=tmp_path)
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    frames = pump(app, window, 3.)
    assert window.link.snapshot()["motion"] == "rolling" and window.vals["reply"].text() == "STA 测试"
    transport.deaf = True                                # cruising: no command is due, the window must still notice
    frames = pump(app, window, 1.5, start=frames)
    assert window.state_label.text() == "链路中断：车辆不再回传：连续 3 次状态查询没有应答"
    assert statuses[-1] == "车辆：链路中断" and not window.auto_button.isChecked()
    assert not window.auto_button.isEnabled() and window.connect_button.isEnabled() and window.stop_button.isEnabled()
    shown = window.log.toPlainText()
    assert shown.count("车辆不再回传") == 1 and "定时查询状态" not in shown      # the queries are not listed one by one
    transport.deaf = False
    pump(app, window, 1., start=frames)
    assert window.state_label.text() == "已连接" and statuses[-1] == "车辆（实发）：已连接，自动输出关闭"
    assert "链路恢复：已连接" in window.log.toPlainText() and window.auto_button.isEnabled()


def test_manual_commands_only_while_auto_output_is_off(app, window, monkeypatch):
    warnings = []
    monkeypatch.setattr(vehicle_panel.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"] and not window.link.snapshot()["busy"])
    window.manual.setText("tl5")
    window.manual_button.click()
    assert until(app, window, lambda: window.vals["steer"].text() == "向左 5")
    assert window.manual.text() == "" and commands(window.link.transport)[-1] == "AT+TL5"
    window.manual.setText("AT+TL5 B1")
    window.manual_button.click()
    assert warnings and "指令格式无效" in warnings[-1] and window.manual.text() == "AT+TL5 B1"


def test_settings_dialog_returns_the_link_and_is_blocked_while_connected(app, window, monkeypatch):
    dialog = vehicle_panel.VehicleSettingsDialog(window.options)
    dialog.kind.setCurrentIndex(dialog.kind.findData("http_relay"))
    dialog.host.setText(" 127.0.0.1 ")
    dialog.port.setValue(8080)
    dialog.dry_run.setChecked(False)
    dialog.max_units.setValue(12)
    assert dialog.auto_id.isEnabled()
    values = dialog.values()
    assert values["transport"] == {"kind": "http_relay", "host": "127.0.0.1", "port": 8080, "auto_id": 255,
                                   "dry_run": False}
    assert values["steering"]["max_units"] == 12 and values["enabled"] is False
    assert values["timing"] == {"status_interval_s": 1.}           # the link check, once a second as shipped
    dialog.status_interval.setValue(0.)
    assert dialog.status_interval.text() == "不检查" and dialog.values()["timing"] == {"status_interval_s": 0.}
    dialog.status_interval.setValue(2.)
    dialog.kind.setCurrentIndex(dialog.kind.findData("udp"))
    assert not dialog.auto_id.isEnabled()
    monkeypatch.setattr(vehicle_panel.VehicleSettingsDialog, "exec_", lambda self: QDialog.Accepted)
    window.choose_settings()
    assert len(window.saved) == 1 and window.saved[0]["transport"]["host"] == "192.168.1.9"
    infos = []
    monkeypatch.setattr(vehicle_panel.QMessageBox, "information", lambda *args: infos.append(args[2]))
    window.connect_button.click()
    window.choose_settings()
    assert infos and len(window.saved) == 1


class ControlledWorker(QObject):
    opened = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    ended = pyqtSignal()
    finished = pyqtSignal()

    def __init__(self, cfg, path, parent=None):
        super().__init__(parent)
        self.path, self.layers, self.playing, self.running = path, {}, False, False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False
        self.finished.emit()

    def isRunning(self):
        return self.running

    def send(self, *cmd):
        pass


def opened_main_window(app, tmp_path, monkeypatch):
    """The real main window on a worker the test drives; emit(index, playing=...) delivers one frame."""
    monkeypatch.setattr(main_window, "PlaybackWorker", ControlledWorker)
    monkeypatch.setattr(main_window, "load_config", lambda path=None: quick_config(tmp_path))
    win = main_window.MainWindow()
    win.show()
    app.processEvents()
    win.open_video("test.mp4")
    app.processEvents()
    worker = win.worker
    worker.opened.emit({"fps": 20, "frames": 2000, "path": "test.mp4", "info": {
        "calibrated": False, "camera_note": "参考值", "horizon_v_px": 200, "pitch_deg": 4, "yaw_deg": 0,
        "segmenter": "SegFormer", "device": "cpu", "profile": "测试"}})
    image = QImage(64, 36, QImage.Format_RGB32)
    image.fill(0)

    def emit(index, playing=True, **frame):
        packet = {"image": image, "bev": image, "result": result(index, index / 20., **frame), "proc_ms": 10, "fps": 20}
        if playing is not None:
            packet["playing"] = playing
        worker.frame_ready.emit(packet)

    return win, emit


def test_main_window_forwards_frames_and_parks_the_vehicle_on_close(app, tmp_path, monkeypatch, capfd):
    win, emit = opened_main_window(app, tmp_path, monkeypatch)
    assert [a.text() for a in win.menuBar().actions()] == ["文件", "设置", "车辆", "帮助"]
    assert not win.vehicle.isVisible() and not win.vehicle_status.isVisible()      # disabled by default
    win.vehicle_window_action.trigger()
    assert win.vehicle.isVisible()
    emit(0)
    assert win.vehicle.link is None                                             # no link: frames go nowhere
    win.vehicle.connect_button.click()
    assert until(app, win.vehicle, lambda: win.vehicle.link.snapshot()["usable"])
    win.vehicle.auto_button.click()
    for index in range(1, 50):
        emit(index, angle=-45.)
        app.processEvents()
        time.sleep(.05)
    win.vehicle.refresh()
    link, transport = win.vehicle.link, win.vehicle.link.transport
    assert link.snapshot()["motion"] == "rolling" and link.snapshot()["steer"] == -3
    assert win.vehicle_status.isVisible() and "自动输出" in win.vehicle_status.text()
    win.vehicle_stop_action.trigger()                                           # Esc
    assert until(app, win.vehicle, lambda: commands(transport)[-1] == "AT+B1")
    link.reset_emergency()
    link.set_auto(True)
    for index in range(50, 100):
        emit(index, angle=-45.)
        app.processEvents()
        time.sleep(.05)
    assert link.snapshot()["motion"] == "rolling"
    win.close()
    app.processEvents()
    assert commands(transport)[-4:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"]
    assert win.vehicle.link is None and link.snapshot()["connection"] == "idle"
    assert not win.vehicle.isVisible() and not win.isVisible()
    # This worker reports "finished" from inside stop(); closing must cope with that, not raise.
    assert "Traceback" not in capfd.readouterr().err


def test_main_window_hands_each_frame_to_the_vehicle_before_drawing_it(app, tmp_path, monkeypatch):
    """The steering command does not wait for the picture, the panel and the plot to be drawn (v0.32.5)."""
    win, emit = opened_main_window(app, tmp_path, monkeypatch)
    calls = []
    for owner, name, label in ((win.vehicle, "on_frame", "vehicle"), (win.view, "set_image", "picture"),
                               (win.panel, "update_result", "panel"), (win.plot, "add", "plot")):
        def traced(*args, _call=getattr(owner, name), _label=label, **kwargs):
            calls.append(_label)
            return _call(*args, **kwargs)
        monkeypatch.setattr(owner, name, traced)
    for index in range(3):
        emit(index)
        app.processEvents()
    assert calls == ["vehicle", "picture", "panel", "plot"] * 3
    win.close()
    app.processEvents()


def raised(error):
    try:
        raise error
    except BaseException:
        return sys.exc_info()


def test_an_unhandled_error_switches_auto_output_off_and_is_shown_once(app, tmp_path, monkeypatch):
    from ruralav.gui.errors import ErrorReporter

    win, emit = opened_main_window(app, tmp_path, monkeypatch)
    reporter = ErrorReporter(win)                    # handle() is what sys.excepthook calls once installed
    win.vehicle.connect_button.click()
    assert until(app, win.vehicle, lambda: win.vehicle.link.snapshot()["usable"])
    win.vehicle.auto_button.click()
    for index in range(50):
        emit(index, angle=-45.)
        app.processEvents()
        time.sleep(.05)
    link, transport = win.vehicle.link, win.vehicle.link.transport
    assert link.snapshot()["motion"] == "rolling"
    reporter.handle(*raised(RuntimeError("测试：信息栏出错")))
    assert not link.snapshot()["engaged"] and reporter.box is None      # the vehicle first, then the message
    app.processEvents()
    first = reporter.box
    assert first is not None and first.isVisible() and first.windowTitle() == "软件内部错误"
    assert "软件没有退出" in first.message.text() and "RuntimeError: 测试：信息栏出错" in first.message.text()
    assert "车辆自动输出已关闭" in first.informative.text() and "Traceback" in first.detail.toPlainText()
    for index in range(50, 60):                      # playback goes on behind the message
        emit(index, angle=-45.)
        app.processEvents()
        time.sleep(.05)
    assert until(app, win.vehicle, lambda: not link.snapshot()["busy"])
    assert commands(transport)[-4:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"]
    assert not win.vehicle.auto_button.isChecked() and link.snapshot()["gear"] == "N"
    rows = list(csv.DictReader(link.log_path.open(encoding="utf-8-sig")))
    assert sum(row["detail"] == "关闭自动输出：停车并挂空挡（软件内部出错）" for row in rows) == 1
    reporter.handle(*raised(KeyError("again")))      # while the message is open: counted, no second window
    app.processEvents()
    assert reporter.box is first and reporter.count == 2 and "此后又出现 1 次错误" in first.informative.text()
    first.close()
    app.processEvents()
    assert reporter.box is None
    reporter.handle(*raised(ValueError("later")))    # auto output is off: nothing to switch off, still shown
    app.processEvents()
    assert reporter.box is not None and "车辆自动输出已关闭" not in reporter.box.informative.text()
    reporter.box.close()
    passed_on = []
    reporter._previous = lambda kind, value, trace: passed_on.append(kind)
    reporter.handle(*raised(KeyboardInterrupt()))    # not an error of the program
    assert passed_on == [KeyboardInterrupt] and reporter.count == 3
    original = sys.excepthook
    installed = ErrorReporter(win).install()
    assert sys.excepthook == installed.handle
    installed.uninstall()
    assert sys.excepthook is original
    win.close()
    app.processEvents()


def test_an_error_in_a_slot_no_longer_ends_the_program_and_the_vehicle_is_parked(tmp_path):
    """The real entry point (run_gui) in its own process: without the reporter PyQt5 aborts the process."""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    session = Path(__file__).with_name("slot_error_session.py")
    done = subprocess.run([sys.executable, str(session), str(tmp_path)], env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=180)
    assert done.returncode == 0, f"exit code {done.returncode:#x}\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
    lines = dict(line.split(": ", 1) for line in done.stdout.splitlines() if ": " in line)
    assert lines["before the error"] == "engaged True, motion rolling"
    assert int(lines["frames that failed"]) >= 20
    assert lines["after the error"] == "engaged False, motion braked, gear N"
    assert lines["last commands"] == "AT+Y254 AT+X200 AT+TM AT+B249"
    assert lines["message"].startswith("软件内部错误 | ") and "RuntimeError: 测试：信息栏出错" in lines["message"]
    assert lines["run_gui returned"] == "0"


def test_frames_shown_while_playback_is_paused_do_not_drive_the_vehicle(app, tmp_path, monkeypatch):
    win, emit = opened_main_window(app, tmp_path, monkeypatch)
    emit(0, playing=False)
    win.vehicle.connect_button.click()
    assert until(app, win.vehicle, lambda: win.vehicle.link.snapshot()["usable"])
    win.vehicle.auto_button.click()
    link, transport = win.vehicle.link, win.vehicle.link.transport
    for index in range(1, 30):                       # Shift+→ held down: new frames, playback still paused
        emit(index, playing=False)
        if index % 5 == 0:
            emit(index, playing=False)               # a layer checkbox redraws the frame on screen
        app.processEvents()
        time.sleep(.05)
    emit(30, playing=None)                           # a frame that does not say: treated as paused
    time.sleep(.1)
    win.vehicle.refresh()
    assert commands(transport) == ["AT+STA", "AT+Y254", "AT+X200"]
    assert link.snapshot()["motion"] == "braked" and "播放暂停" in win.vehicle.vals["target"].text()
    for index in range(31, 91):                      # space: playback runs
        emit(index)
        app.processEvents()
        time.sleep(.05)
    state = link.snapshot()
    assert state["motion"] == "rolling" and state["throttle"] == 185
    mark = len(commands(transport))
    for _ in range(12):                              # paused; the layer checkboxes redraw frame 90
        emit(90, playing=False)
        app.processEvents()
        time.sleep(.1)
    assert commands(transport)[mark:] == ["AT+Y254", "AT+X200"]      # the watchdog, once
    assert link.snapshot()["motion"] == "braked"
    win.close()
    app.processEvents()
    assert win.vehicle.link is None


def test_the_playback_worker_tells_whether_a_frame_comes_from_running_playback(app):
    from types import SimpleNamespace

    import numpy as np

    from ruralav.gui.worker import PlaybackWorker

    picture = np.zeros((36, 64, 3), np.uint8)

    class Source:
        fps, frame_count, next_idx = 20., 100, 0

        def read(self):
            self.next_idx += 1
            return self.next_idx - 1, picture

        def seek(self, index):
            self.next_idx = index

        def time_of(self, index):
            return index / self.fps

    worker = PlaybackWorker({"gui": {"seek_warmup_frames": 0}}, "test.mp4")
    worker.src = Source()
    worker.rend = SimpleNamespace(draw=lambda *_: picture, draw_bev=lambda *_: picture)
    worker.pipe = SimpleNamespace(process=lambda index, t, *_: result(index, t), reset=lambda: None)
    seen = []
    worker.frame_ready.connect(lambda packet: seen.append((packet["result"].frame_idx, packet["playing"])))
    worker._advance()                                # the first frame after opening
    worker._handle(("step", 1))
    worker._handle(("layers", {"road": False}))      # redraw while paused
    worker._handle(("play",))
    worker._advance()
    worker._handle(("layers", {"road": True}))       # redraw while playing
    worker._handle(("pause",))
    worker._handle(("seek", 50))                     # a seek that stays paused
    worker._handle(("play",))
    worker._handle(("jump", 1.))                     # a jump keeps playing
    assert seen == [(0, False), (1, False), (1, False), (2, True), (2, True), (50, False), (70, True)]
