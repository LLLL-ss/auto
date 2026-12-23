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


def test_server_update_requires_confirmation_and_locks_connect(app, window, monkeypatch):
    calls = []
    answer = vehicle_panel.QMessageBox.No
    monkeypatch.setattr(vehicle_panel.QMessageBox, 'question', lambda *args: answer)
    monkeypatch.setattr(vehicle_panel.QMessageBox, 'information', lambda *args: calls.append(args[-1]))
    window.options['transport'].update(control_api_host='127.0.0.1', control_api_port=18099)

    class Updated:
        def __init__(self, host, port):
            calls.append((host, port))

        def push(self, progress):
            progress('checking')
            return 'verified'

    monkeypatch.setattr(vehicle_panel, 'ServerUpdater', Updated)
    window.update_button.click()
    assert not calls and window._update_job is None
    answer = vehicle_panel.QMessageBox.Yes
    window.update_button.click()
    assert not window.connect_button.isEnabled() and not window.send_folder_button.isEnabled()
    assert not window.update_button.isEnabled()
    assert until(app, window, lambda: window.update_button.isEnabled())
    assert calls == [('127.0.0.1', 18099), 'verified']
    assert window.transfer_status.text() == 'verified' and window.connect_button.isEnabled()
    window.link = VehicleLink(window.cfg, Outage())
    window.refresh()
    assert not window.update_button.isEnabled()


def test_folder_button_uses_server_api_without_vehicle_connection(app, window, tmp_path, monkeypatch):
    folder = tmp_path / "车载资料"
    folder.mkdir()
    calls = []

    def upload(api, path, progress):
        calls.append((api.host, api.port, path))
        progress(1, 2)
        return {"path": "文件传输/接收/车载资料"}

    monkeypatch.setattr(vehicle_panel.QFileDialog, "getExistingDirectory", lambda *args: str(folder))
    dialogs = []
    monkeypatch.setattr(vehicle_panel.QMessageBox, "information", lambda *args: dialogs.append(("ok", args[-1])))
    monkeypatch.setattr(vehicle_panel.QMessageBox, "warning", lambda *args: dialogs.append(("warning", args[-1])))
    monkeypatch.setattr(vehicle_panel.ServerControlApi, "upload_path", upload)
    window.options["transport"].update(control_api_host="127.0.0.1", control_api_port=18090)
    window.send_folder_button.click()
    assert not window.send_folder_button.isEnabled() and not window.send_file_button.isEnabled()
    assert until(app, window, lambda: window.send_folder_button.isEnabled())
    assert calls == [("127.0.0.1", 18090, str(folder))]
    assert "文件传输/接收/车载资料" in window.transfer_status.text()
    assert window.send_file_button.isEnabled() and window.link is None
    assert dialogs == [("ok", "文件已保存到\n文件传输/接收/车载资料")]


def test_file_transfer_failure_is_visible(app, window, tmp_path, monkeypatch):
    dialogs = []
    monkeypatch.setattr(vehicle_panel.QMessageBox, "warning", lambda *args: dialogs.append(args[-1]))

    def failed_upload(*args, **kwargs):
        raise RuntimeError("车载电脑磁盘空间不足")

    monkeypatch.setattr(vehicle_panel.ServerControlApi, "upload_path", failed_upload)
    window._start_file_transfer(str(tmp_path))
    assert until(app, window, lambda: window.send_file_button.isEnabled())
    assert dialogs == ["车载电脑磁盘空间不足"]
    assert "发送失败" in window.transfer_status.text()
    assert window.receive_button.isEnabled()


def test_receive_uses_fixed_folder_and_reports_result(app, window, tmp_path, monkeypatch):
    received = tmp_path / "测试&运行缓存" / "运行数据" / "server_received"
    client = tmp_path / "01_软件" / "rural_av_sim"
    monkeypatch.setattr(vehicle_panel, "resolve_path", lambda path: (client / path).resolve())
    monkeypatch.setattr(vehicle_panel.ServerControlApi, "list_server_files",
                        lambda api: [{"name": "data.csv", "source": "shared", "size": 1}])
    monkeypatch.setattr(vehicle_panel.QInputDialog, "getItem", lambda *args: (args[3][0], True))
    dialogs = []
    monkeypatch.setattr(vehicle_panel.QMessageBox, "information", lambda *args: dialogs.append(args[-1]))
    monkeypatch.setattr(vehicle_panel.QMessageBox, "warning", lambda *args: dialogs.append(args[-1]))

    def download(api, name, destination, progress, source):
        assert destination == received and source == "shared"
        progress(1, 1)
        return destination / name

    monkeypatch.setattr(vehicle_panel.ServerControlApi, "download_server_file", download)
    window.receive_button.click()
    assert until(app, window, lambda: window.receive_button.isEnabled())
    assert dialogs == [f"文件已保存到\n{received / 'data.csv'}"]
    assert window.link is None


def test_vehicle_settings_lists_historical_addresses_and_deletes_them(tmp_path, monkeypatch, app):
    monkeypatch.setattr(vehicle_panel, "load_vehicle_history", lambda: [
        {"kind": "tcp", "host": "127.0.0.1", "port": 28002, "auto_id": 255},
        {"kind": "udp", "host": "192.168.1.9", "port": 8002, "auto_id": 255},
    ])
    saved = []
    monkeypatch.setattr(vehicle_panel, "save_vehicle_history", lambda entries: saved.extend(entries))
    dialog = vehicle_panel.VehicleSettingsDialog(load_config()["vehicle"])
    try:
        assert dialog.history.count() == 2
        dialog.history.setCurrentIndex(0)
        dialog._select_history(0)
        assert dialog.kind.currentData() == "tcp" and dialog.host.text() == "127.0.0.1"
        assert dialog.port.value() == 28002
        dialog._delete_history()
        assert dialog.history.count() == 1 and len(saved) == 1 and saved[0]["host"] == "192.168.1.9"
    finally:
        dialog.close()


def test_checked_boxes_have_a_visible_checkmark_icon():
    assert "QCheckBox::indicator:checked" in vehicle_panel.theme.WINDOW_QSS
    assert "checkbox-checked.svg" in vehicle_panel.theme.WINDOW_QSS
    assert vehicle_panel.theme.CHECK_ICON.endswith("/icons/checkbox-checked.svg")


def test_manual_panel_wraps_status_and_log_scroll_is_optional(app, window):
    assert window.auto_scroll.isChecked()
    assert all(window.vals[key].minimumHeight() >= 30 and window.vals[key].maximumHeight() > 40
               for key in window.vals)
    assert window.state_label.minimumHeight() == 42 and window.state_label.maximumHeight() > 42
    assert window.link_label.minimumHeight() == 42 and window.link_label.maximumHeight() > 42
    window.resize(560, 600)
    app.processEvents()
    assert window.content_scroll.verticalScrollBar().maximum() > 0
    window._set_state("链路不通：" + "服务端状态回包未收到，请检查网络路由、VPN 和回程防火墙。" * 6,
                       "unreachable")
    app.processEvents()
    assert window.state_label.height() > 42
    rows = [(f"00:{i:02d}", "RX", f"AT+Y{i}", "油门", "测试输出") for i in range(120)]
    window._append_events({"event_total": len(rows), "events": rows})
    bar = window.log.verticalScrollBar()
    assert bar.value() == bar.maximum()
    window.auto_scroll.setChecked(False)
    bar.setValue(0)
    next_rows = [(f"01:{i:02d}", "RX", f"AT+Y{i}", "油门", "测试输出") for i in range(120)]
    window._append_events({"event_total": 240, "events": next_rows})
    assert bar.value() == 0


def test_relay_mode_warns_that_yunweb_turns_arrow_keys_into_vehicle_commands(app, window):
    assert window.relay_caution.isHidden()               # direct UDP by default: yunweb is not involved
    cfg = window.cfg
    cfg["vehicle"]["transport"].update(kind="http_relay", host="127.0.0.1", port=8080)
    window.set_config(cfg)
    assert not window.relay_caution.isHidden()
    assert "方向键" in window.relay_caution.text() and "yunweb.exe" in window.relay_caution.text()
    assert "yunweb 中继 http://127.0.0.1:8080/AutoID:255" in window.link_label.text()


def test_server_permission_denial_is_shown_and_disables_client_controls(app, window, monkeypatch):
    class DeniedTransport(DryRunTransport):
        def read_reply(self):
            return "STA G=N UPPER=0 CTRL=LOCAL"

    def denied_link(cfg, log_dir=None):
        return VehicleLink(cfg, transport=DeniedTransport(), log_dir=log_dir)

    monkeypatch.setattr(vehicle_panel, "VehicleLink", denied_link)
    statuses = []
    window.status_text.connect(statuses.append)
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["server_control"] is False)
    reason = "车载服务端未开启上位机控制权限"
    assert reason in window.state_label.text() and reason in statuses[-1]
    assert not window.auto_button.isEnabled()
    assert not window.manual.isEnabled() and not window.manual_button.isEnabled()
    assert all(not button.isEnabled() for button in window.remote_buttons.values())
    assert window.stop_button.isEnabled()
    assert commands(window.link.transport) == ["AT+STA"]


def test_vehicle_display_shows_server_changes_and_clears_on_disconnect(window):
    link = VehicleLink(window.cfg, Outage())
    window.link = link
    link._consume_reply("STA G=D Y=170 X=0 T=R14 SER=OK UPPER=1 CTRL=LOCAL MOTION=rolling HUMAN=0", False)
    window.refresh()
    assert window.vals["gear"].text() == "前进挡"
    assert not window.remote_buttons["left"].isEnabled() and not window.auto_button.isEnabled()
    assert window.stop_button.isEnabled()
    assert window.vals["steer"].text() == "向右 14"
    assert "车速未知" in window.vals["motion"].text()
    assert "右14" in window._summary(link.snapshot())
    link._consume_reply("STA G=D Y=170 X=0 T=R2 PENDING_T=M QUEUED=1 CTRL=LOCAL MOTION=rolling", False)
    window.refresh()
    assert window.vals["steer"].text() == "向右 2 · 待写入 回正"
    assert "待完成 1 条" in window.remote_state.text()
    link._consume_reply("STA G=? Y=? X=? T=M CTRL=LOCAL MOTION=estop", False)
    window.refresh()
    assert window.vals["brake"].text() == "刹车 B1" and "刹车 B1" in window._summary(link.snapshot())
    link._consume_reply("STA G=N Y=200 X=0 T=M SER=OK UPPER=1 CTRL=LOCAL MOTION=stopped HUMAN=1", False)
    window.refresh()
    assert window.vals["steer"].text() == "回正"
    assert "人工接管" in window.state_label.text()
    assert "人工接管" in window._summary(link.snapshot())
    assert "行驶" not in window.vals["motion"].text()
    window.link = None
    window.refresh()
    assert all(window.vals[key].text() == "—" for key in ("gear", "motion", "steer", "throttle", "brake", "reply"))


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
        "AT+STA", "AT+Y254", "AT+B200", "AT+B249", "AT+D249", "AT+C200"]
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
    assert commands(window.link.transport) == ["AT+STA", "AT+Y254", "AT+B200"]       # braked, never started
    assert window.vals["target"].text() == "正常 → 巡航；转向 —（没有转向建议，刹车等待）"
    assert window.vals["note"].text() == "没有转向建议：松油门并刹车（行驶建议：正常）"
    assert window.vals["motion"].text() == "刹车" and window.auto_button.isChecked()
    assert window.vals["target"].toolTip() == window.vals["target"].text()
    pump(app, window, 2.8, start=50, angle=60.)
    assert "AT+C200" in commands(window.link.transport)
    assert window.vals["target"].text() == "正常 → 巡航；转向 +4.00" and window.vals["motion"].text() == "行驶"


def test_legacy_route_telemetry_is_visible_but_cannot_take_over_camera_control(app, window):
    class CarlaStatusTransport(DryRunTransport):
        def __init__(self):
            super().__init__()
            self.status = ("STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET "
                           "CARLA=1 NAV=1 VTL=14 WH=6.4 HD=8.7 LAT=0.32 YAW=-66.3 HIT=0 FRAME=120 "
                           "GUIDE=-8 BLOCK=none")

        def send(self, command):
            self.sent.append(command)
            return SendResult(True, self.status if command is protocol.STATUS else "")

    window.cfg["vehicle"]["carla_navigation"] = True
    window.cfg["vehicle"]["timing"]["status_interval_s"] = .2
    window.link = VehicleLink(window.cfg, CarlaStatusTransport(), log_dir=window.options["log"]["dir"])
    window.connect_link()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.manual.setText("TM")
    window.manual_button.click()
    assert until(app, window, lambda: window.link.snapshot()["steer"] == 0)
    window.auto_button.click()
    # Validate route telemetry before the later 30-frame display exercise ages
    # beyond CARLA's deliberately short-lived camera status.
    previous_sent = window.link.snapshot()["sent"]
    window.link.query_status()
    assert until(app, window, lambda: (window.link.snapshot()["sent"] > previous_sent
                                       and not window.link.snapshot()["report_stale"]))
    # NAV=1 supplies measurements but has no camera-only handshake. The
    # route client must refuse to arm even when VTL=14 is present.
    assert not window.link.snapshot()["engaged"] and not window.auto_button.isChecked()
    assert "自动输出切换失败" in window.vals["note"].text()
    for i in range(30):
        window.on_frame(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=VehicleTurn()))
        app.processEvents()
        time.sleep(.05)
    window.refresh()

    assert not any(cmd.kind in ("start", "gear", "throttle") for cmd in window.link.transport.sent)
    assert "AT+TM" in window.vals["steer"].text()
    assert "前轮右 6.4°" in window.vals["carla_measurement"].text()
    assert "右偏 8.7°" in window.vals["carla_measurement"].text()
    assert "横偏右 0.32 m" in window.vals["carla_measurement"].text()
    assert "碰撞锁止" not in window.vals["carla_measurement"].text()
    assert "视觉转向建议不可用" in window.vals["precision"].text()


@pytest.mark.parametrize("wheel", [-7.4, 1.29, 0.])
def test_carla_display_keeps_the_visual_target_separate_from_actual_wheel_telemetry(
        app, tmp_path, monkeypatch, wheel):
    import numpy as np
    from dataclasses import replace
    from types import SimpleNamespace
    from ruralav.gui.worker import PlaybackWorker
    from ruralav.viz.render import Renderer

    cfg = quick_config(tmp_path)
    cfg["vehicle"]["carla_navigation"] = True
    monkeypatch.setattr(main_window, "load_config", lambda path=None: cfg)
    win = main_window.MainWindow()
    worker = win.worker = PlaybackWorker(cfg, "live:0")
    worker.frame_ready.connect(win._on_frame)
    worker.src = SimpleNamespace(fps=5.)
    worker.rend = Renderer(cfg)
    visual = result(1, .2, angle=0.)
    visual.steering_wheel_turn = replace(visual.vehicle_turn, grade="straight")
    visual.advisory.tip = "保持直行"
    worker.last = (np.zeros((360, 640, 3), np.uint8), visual, 20.)
    calls = []
    monkeypatch.setattr(win.vehicle, "on_frame", lambda r, live: calls.append(r))
    link = win.vehicle.link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path)
    link.connection = "dry_run"
    link._consume_reply(f"STA CARLA=1 HIT=0 NAV=1 GUIDE=0 WH={wheel} HD=8.7 LAT=0.32 V=6.2", visible=True)
    win.vehicle.refresh()
    texts = []
    original_panel = worker.rend.tp.panel

    def record_text(img, rect, items, *args, **kwargs):
        texts.extend(item[2] for item in items)
        return original_panel(img, rect, items, *args, **kwargs)

    monkeypatch.setattr(worker.rend.tp, "panel", record_text)
    worker._emit()
    # The display-only source has an FPS but no capture time. A Qt enqueue
    # timestamp must neither become camera latency nor establish freshness.
    assert visual.lane_capture_time is None and "延迟" not in win.panel.vals["timing"].text()
    # The plotted camera-derived recommendation stays the same as real-time
    # vision mode. Measured CARLA wheel telemetry remains in the vehicle panel.
    assert win.panel.dial.angle == 0. and win.panel.dir_label.text() == "保持直行"
    assert "方向盘基本回正" in win.panel.hint_label.text()
    measurement = win.vehicle.vals['carla_measurement'].text()
    assert "航向右偏 8.7°" in measurement and "横偏右 0.32 m" in measurement
    assert win.angle_tabs.tabText(0) == "近1秒车头偏转角" and win.plot.data[1][1] == 0.
    assert "保持直行" in texts and "前轮" not in " ".join(texts)
    assert calls == [visual] and visual.vehicle_turn.angle_deg == 0. and visual.advisory.tip == "保持直行"
    link._consume_reply('STA CARLA=1 HIT=0 NAV=1 GUIDE=0 WH=9.3 HD=0.9 LAT=0.22 V=15.7 BLOCK=yellow', visible=True)
    win.vehicle.refresh()
    line = win.vehicle_status.text()
    assert '视频帧 1' in line and '视觉建议 保持直行' in line and '6.2 km/h' in line
    assert f'{abs(wheel):.2f}°' not in line and '9.3°' not in line and '15.7 km/h' not in line
    assert '9.3°' in win.vehicle_status.toolTip() and '最新回包' in win.vehicle_status.toolTip()
    assert '黄灯' in win.vehicle.vals['carla_measurement'].text()
    link.emergency_stop()
    win.vehicle.refresh()
    assert '急停' in win.vehicle_status.text() and '9.3°' not in win.vehicle_status.text()
    link._last_reply_at -= 3.
    win.vehicle.refresh()
    assert '过期' in win.vehicle_status.text() and '6.2 km/h' not in win.vehicle_status.text()
    worker._emit()
    assert win.panel.dial.angle == 0. and win.panel.dir_label.text() == "保持直行"
    win.worker = None
    win.close()


def test_carla_collision_locks_status_and_expired_telemetry_is_not_shown(app, window):
    from ruralav.gui.vehicle_panel import carla_measurement_text

    collision = ("STA G=D Y=182 X=0 T=M V=1.0 SER=SIM UPPER=1 CTRL=NET "
                 "CARLA=1 NAV=0 WH=0 HD=4 LAT=0.5 YAW=-60 HIT=2 FRAME=124 GUIDE=0 BLOCK=obstacle")
    snapshot = {"usable": True, "reply_age_s": 0.2, "last_reply": collision}
    assert "碰撞锁止" in carla_measurement_text(snapshot)
    assert "累计 2 次" in carla_measurement_text(snapshot)
    assert "障碍物" in carla_measurement_text(snapshot)

    stale = {"usable": True, "reply_age_s": 2.6, "last_reply": collision}
    text = carla_measurement_text(stale)
    assert "实测已过期" in text
    assert "4°" not in text and "0.5 m" not in text


def test_the_window_says_that_the_vehicle_waits_because_the_recorded_car_stands_still(app, window):
    window.connect_button.click()
    assert until(app, window, lambda: window.link.snapshot()["usable"])
    window.auto_button.click()
    count = pump(app, window, 2.4, angle=60., kmh=20.)
    assert window.vals["motion"].text() == "行驶" and window.vals["target"].text() == "正常 → 巡航；转向 +4.00"
    count = pump(app, window, .5, start=count, angle=60., kmh=0.)      # stopped, with a suggestion still shown
    assert commands(window.link.transport)[-2:] == ["AT+Y254", "AT+B200"]
    assert window.vals["target"].text() == "画面车速为 0（行驶建议：正常） → 刹车等待；转向 +4.00"
    assert window.vals["note"].text() == "刹车等待：画面车速为 0（行驶建议：正常）"
    assert window.vals["motion"].text() == "刹车" and window.auto_button.isChecked()
    pump(app, window, .8, start=count, angle=60., kmh=6.)
    assert commands(window.link.transport)[-1] != "AT+B200" and "AT+C200" in commands(window.link.transport)[-5:]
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
    assert commands(transport)[-4:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]


class Outage:
    """A link that confirms delivery and can be cut and restored."""
    kind, confirms_delivery = "tcp", True

    def __init__(self):
        self.sent, self.down = [], False
        self.pending_status = False

    def describe(self):
        return "测试链路"

    def send(self, command):
        if self.down:
            self.pending_status = False  # A failed TCP send closes the socket and discards unread replies.
            return SendResult(False, error="测试：链路断开")
        if command.kind == "status":
            self.pending_status = True
        if command is not protocol.STATUS_POLL:
            self.sent.append(command.text)
        return SendResult(True)

    def read_reply(self):
        if not self.pending_status or self.down:
            return ""
        self.pending_status = False
        return "STA G=N UPPER=1 CTRL=NET"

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
    # The first successful send precedes the fresh status reply. Confirmed recovery reasserts the stop.
    assert until(app, window, lambda: window.link.snapshot()["connection"] == "online")
    assert until(app, window, lambda: not window.link.snapshot()["busy"])
    assert window.state_label.text().startswith("已连接（状态回包已确认）")
    assert "急停锁定" in window.vals["motion"].text()
    assert statuses[-1] == "车辆（实发）：急停锁定" and transport.sent.count("AT+B1") == 2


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
    assert window.state_label.text().startswith("已连接（状态回包已确认）")
    assert statuses[-1] == "车辆（实发）：已连接，自动输出关闭"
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
    assert values["throttle"] == {"floor": 170, "cruise": 180, "slow": 185}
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


def test_live_floor_is_visible_and_only_adjusts_the_throttle(app, monkeypatch):
    from ruralav import config
    import json
    config.save_vehicle_settings({'transport': {'port': 8042}, 'throttle': {'cruise': 170, 'slow': 180}})
    win = main_window.MainWindow()
    try:
        win.resize(960, 640)
        win.show()
        win._apply_mode(True)
        win.controls.setEnabled(True)  # _on_frame unlocks the controls after the first live image.
        app.processEvents()
        assert win.width() == 960 and win.live_throttle.isVisible()
        assert '170' in win.live_throttle.text() and '170' in win.vehicle.throttle_button.text()
        def change(dialog):
            assert (dialog.floor.minimum(), dialog.floor.maximum()) == (170, 200)
            dialog.floor.setValue(189)
            assert dialog.values() == {'floor': 189, 'cruise': 189, 'slow': 199}
            return QDialog.Accepted
        monkeypatch.setattr(vehicle_panel.ThrottleDialog, 'exec_', change)
        win.live_throttle.click()
        saved = json.loads(config.vehicle_settings_path().read_text(encoding='utf8'))
        assert saved == {'transport': {'port': 8042}, 'throttle': {'floor': 189, 'cruise': 189, 'slow': 199}}
        assert '189' in win.live_throttle.text() and '189' in win.vehicle.throttle_button.text()
        assert win.vehicle.link is None
        monkeypatch.setattr(vehicle_panel.ThrottleDialog, 'exec_', lambda _: QDialog.Rejected)
        win.vehicle.throttle_button.click()
        assert config.load_config()['vehicle']['throttle']['floor'] == 189
        reopened = vehicle_panel.ThrottleDialog(config.load_config()['vehicle'])
        reopened.floor.setValue(170)
        assert reopened.values() == {'floor': 170, 'cruise': 170, 'slow': 180}
        reopened.close()
    finally:
        win.close()
        app.processEvents()


@pytest.mark.parametrize('profile,initial,minimum,target', [
    ('client_carla.yaml', 170, 170, 175), ('client_lane.yaml', 170, 170, 185)])
def test_quick_throttle_edit_on_connected_idle_simulator_is_isolated(app, monkeypatch, profile, initial, minimum, target):
    from ruralav import config
    path = Path(__file__).resolve().parents[3] / 'CARLA' / profile
    defaults = load_config()['vehicle']
    win = main_window.MainWindow(str(path))
    try:
        transport = DryRunTransport()
        link = win.vehicle.link = VehicleLink(win.cfg, transport)
        link.connection = 'dry_run'
        win.vehicle.refresh()
        assert win.vehicle.throttle_button.isEnabled() and not win.vehicle.settings_button.isEnabled()
        assert str(initial) in win.live_throttle.text()
        def change(dialog):
            assert dialog.floor.minimum() == minimum
            dialog.floor.setValue(target)
            return QDialog.Accepted
        monkeypatch.setattr(vehicle_panel.ThrottleDialog, 'exec_', change)
        win.vehicle.throttle_button.click()
        saved = load_config(path)['vehicle']['throttle']
        assert saved['floor'] == link.controller.floor == link.options['throttle']['floor'] == target
        assert link.controller.throttle_for == {k: saved[k] for k in ('cruise', 'slow')}
        assert link.controller.throttle_for['cruise'] == target
        assert not transport.sent and not link.controller.engaged
        assert load_config()['vehicle'] == defaults and not config.vehicle_settings_path().exists()
        link.controller.engage(0.)
        win.vehicle.refresh()
        assert not win.vehicle.throttle_button.isEnabled() and not win.live_throttle.isEnabled()
    finally:
        win.close()
        config.vehicle_settings_path_for_config(path).unlink(missing_ok=True)
        app.processEvents()


def test_live_and_carla_launchers_restore_independent_throttles(app, monkeypatch):
    import main
    from ruralav.gui import app as gui_app
    from ruralav import config

    root = Path(__file__).resolve().parents[3]
    nav = ['--config', str(root / 'CARLA' / 'client_carla.yaml')]
    lane = ['--config', str(root / 'CARLA' / 'client_lane.yaml')]
    config.save_vehicle_settings({'transport': {'port': 8042}, 'throttle': {'cruise': 170, 'slow': 180}})

    def inspect_window(video, path, **kwargs):
        win = main_window.MainWindow(path)
        try:
            win._apply_mode(True)
            assert str(expected) in win.live_throttle.text()
            dialog = vehicle_panel.VehicleSettingsDialog(win.vehicle.options)
            try:
                assert dialog.floor.minimum() == minimum and dialog.floor.value() == expected
            finally:
                dialog.close()
            if target is not None:
                def edit(quick):
                    assert (quick.floor.minimum(), quick.floor.maximum()) == (minimum, 200)
                    quick.floor.setValue(target)
                    return QDialog.Accepted
                monkeypatch.setattr(vehicle_panel.ThrottleDialog, 'exec_', edit)
                win.vehicle.throttle_button.click()
                assert str(target) in win.live_throttle.text()
            assert win.vehicle.link is None
        finally:
            win.close()
            app.processEvents()
        return 0

    monkeypatch.setattr(gui_app, 'run_gui', inspect_window)
    for args, minimum, expected, target in [([], 120, 170, 120), (nav, 170, 170, 175), (lane, 170, 170, 185),
                                            ([], 120, 120, 175), (nav, 170, 175, 180), ([], 120, 175, None),
                                            (nav, 170, 180, None), (lane, 170, 185, None)]:
        assert main.main(['live', '0', *args]) == 0
    assert load_config()['vehicle']['throttle']['floor'] == 170


def test_default_live_throttle_sweep_reaches_real_command_planner_without_io(app):
    from ruralav.config import DEFAULT_CONFIG, LIVE_VEHICLE_CONFIG
    from ruralav.vehicle.controller import DriveTarget
    import yaml
    # Use the shipped throttle table even when conftest injects its timing fixture.
    cfg = load_config(LIVE_VEHICLE_CONFIG)
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf8'))['vehicle']['throttle']
    cfg['vehicle']['throttle'].update({k: raw[k] for k in ('step', 'cruise', 'slow')})
    dialog = vehicle_panel.ThrottleDialog(cfg['vehicle'])
    try:
        assert dialog.values() == dict(floor=170, cruise=170, slow=180)
        for floor in range(120, 201):
            dialog.floor.setValue(floor)
            targets = dialog.values()
            assert targets == dict(floor=floor, cruise=floor, slow=floor + 10)
            transport = DryRunTransport()
            link = VehicleLink(cfg, transport)
            link.connection = 'dry_run'
            link.configure_throttle(targets, lambda _: None)
            link.set_auto(True)
            c = link.controller
            history = []
            for i in range(150):
                t = i * .05
                mode = 'cruise' if i < 100 else 'slow' if i < 130 else 'hold'
                c.set_target(DriveTarget(mode, 0., mode), t)
                cmd = c.poll(t)
                if cmd:
                    if cmd.kind == 'start':
                        assert cmd.text == 'AT+C200'
                    if cmd.kind in ('throttle', 'start'):
                        assert floor <= cmd.value <= 254
                    c.sent(t)
                if i in (99, 129, 149):
                    history.append(c.throttle)
            assert history == [floor, floor + 10, 254]
            assert c.brake > 0 and not transport.sent
    finally:
        dialog.close()


def test_throttle_preview_unlinked_and_never_uses_release_for_cruise(app):
    options = load_config()['vehicle']
    options['throttle'].update(floor=170, cruise=190, slow=250)
    dialog = vehicle_panel.ThrottleDialog(options)
    try:
        dialog.floor.setValue(182)
        assert dialog.values() == dict(floor=182, cruise=202, slow=253)
        dialog.follow.setChecked(False)
        assert dialog.values() == dict(floor=182, cruise=190, slow=250)
        dialog.floor.setValue(200)
        assert dialog.values() == dict(floor=200, cruise=200, slow=250)
        assert '190 → 200' in dialog.preview.text()
        assert options['throttle']['floor'] == 170
    finally:
        dialog.close()


def test_carla_settings_dialog_exposes_its_configured_throttle_floor(app):
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    options = load_config(profile)["vehicle"]
    dialog = vehicle_panel.VehicleSettingsDialog(options)
    try:
        assert dialog.floor.minimum() == 170 and dialog.floor.value() == 170
        dialog.floor.setValue(175)
        dialog.cruise.setValue(180)
        dialog.slow.setValue(190)
        assert dialog.cruise.minimum() == 175 and dialog.slow.minimum() == 180
        assert dialog.values()["throttle"] == {"floor": 175, "cruise": 180, "slow": 190}
    finally:
        dialog.close()


def test_carla_throttle_settings_persist_after_reopening_and_apply_to_the_link(app, monkeypatch):
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    defaults = load_config()["vehicle"]

    def edit(dialog):
        dialog.floor.setValue(175)
        dialog.cruise.setValue(180)
        dialog.slow.setValue(190)
        return QDialog.Accepted

    monkeypatch.setattr(vehicle_panel.VehicleSettingsDialog, "exec_", edit)
    win = main_window.MainWindow(str(profile))
    try:
        ratio = win.vehicle.options["steering"]["units_per_front_wheel_deg"]
        win.vehicle.choose_settings()
        assert win.vehicle.options["throttle"]["cruise"] == 180
    finally:
        win.close()
        app.processEvents()

    reopened = load_config(profile)
    assert reopened["vehicle"]["steering"]["units_per_front_wheel_deg"] == ratio
    link = VehicleLink(reopened, DryRunTransport())
    assert link.controller.floor == 175
    assert link.controller.throttle_for == {"cruise": 180, "slow": 190}
    link.connection = "dry_run"
    link.send_manual("Y175")
    assert link.controller.queued("throttle") == 175
    with pytest.raises(ValueError, match="下限 175"):
        link.send_manual("Y174")
    assert load_config()["vehicle"] == defaults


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
    assert commands(transport)[-4:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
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
    assert commands(transport)[-4:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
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
    assert lines["last commands"] == "AT+Y254 AT+B200 AT+TM AT+B249"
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
    assert commands(transport) == ["AT+STA", "AT+Y254", "AT+B200"]
    assert link.snapshot()["motion"] == "braked" and "播放暂停" in win.vehicle.vals["target"].text()
    for index in range(31, 91):                      # space: playback runs
        emit(index)
        app.processEvents()
        time.sleep(.05)
    state = link.snapshot()
    assert state["motion"] == "rolling" and state["throttle"] == 180
    mark = len(commands(transport))
    for _ in range(12):                              # paused; the layer checkboxes redraw frame 90
        emit(90, playing=False)
        app.processEvents()
        time.sleep(.1)
    assert commands(transport)[mark:] == ["AT+Y254", "AT+B200"]      # the watchdog, once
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
