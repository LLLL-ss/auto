"""遥控器：点击即暂停自动输出（不走停车序列）、按点击发指令、守协议（换挡先回空挡、间隔、油门下限、转向上限）。"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
import time  # noqa: E402

import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui import vehicle_panel  # noqa: E402
from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn  # noqa: E402
from ruralav.vehicle import protocol  # noqa: E402
from ruralav.vehicle.link import VehicleLink  # noqa: E402
from ruralav.vehicle.simulator import SimulatedVehicle  # noqa: E402
from ruralav.vehicle.transport import DryRunTransport  # noqa: E402


def quick_config(tmp_path):
    cfg = load_config()
    cfg["vehicle"]["timing"].update(command_interval_s=.02, watchdog_s=.5, status_interval_s=0.)
    cfg["vehicle"]["log"]["dir"] = str(tmp_path)
    return cfg


def frame(idx, kmh=20.):
    turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind="suggested", steering_ratio=15.)
    return FrameResult(idx, idx / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                       steering_wheel_turn=turn, prediction=PredictionOutput(raw_speed_mps=kmh / 3.6))


def wait_for(condition, timeout=6.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(.01)
    return False


def texts(transport, since=0):
    return [c.text for c in transport.sent[since:] if c.kind != "status"]


@pytest.fixture
def link(tmp_path):
    transport = DryRunTransport()
    lk = VehicleLink(quick_config(tmp_path), transport=transport, log_dir=tmp_path)
    lk.connect()
    assert wait_for(lambda: lk.snapshot()["usable"])
    yield lk
    lk.close(2.)


def drive_auto(link, frames=60):
    link.set_auto(True)
    for i in range(frames):
        link.update(frame(i))
        time.sleep(.02)
    assert wait_for(lambda: link.snapshot()["motion"] == "rolling")


def test_click_pauses_auto_output_without_parking_and_sends_only_the_click(link):
    drive_auto(link)
    before = len(link.transport.sent)
    sent = link.remote("left")
    s = link.snapshot()
    assert not s["engaged"] and s["remote"] and sent == ["AT+TL2"]
    for i in range(60, 80):                         # 画面结果照常到来，但不再驱动车辆
        link.update(frame(i))
        time.sleep(.01)
    assert wait_for(lambda: not link.snapshot()["busy"])
    after = texts(link.transport, before)
    assert after == ["AT+TL2"]                       # 没有 Y254 / X200 / TM / B249 停车序列
    s = link.snapshot()
    assert (s["gear"], s["motion"], s["steer"]) == ("D", "rolling", 2)


def test_opposite_step_from_odd_value_centers_before_turning(link):
    link.send_manual("TR1")
    assert link.remote("left") == ["AT+TM"]
    assert link.remote("left") == ["AT+TL2"]


def test_rapid_clicks_accumulate_and_respect_limits(link):
    for _ in range(3):
        link.remote("left")                          # 连点三下：2 → 4 → 6，不是三次都按当前值 +2
    assert wait_for(lambda: not link.snapshot()["busy"])
    assert texts(link.transport) == ["AT+TL2", "AT+TL4", "AT+TL6"]
    for _ in range(20):
        link.remote("right")
    assert wait_for(lambda: not link.snapshot()["busy"])
    limit = link.controller.steer_limit
    assert link.snapshot()["steer"] == -limit and texts(link.transport)[-1] == f"AT+TR{limit}"
    for _ in range(20):
        link.remote("faster")
    assert wait_for(lambda: not link.snapshot()["busy"])
    assert link.snapshot()["throttle"] == protocol.THROTTLE_ACTIVE_MIN
    throttle_values = [c.value for c in link.transport.sent if c.kind == "throttle" and c.value != protocol.VALUE_MAX]
    assert throttle_values == [190, 180, 170]
    link.remote("slower")
    assert wait_for(lambda: not link.snapshot()["busy"])
    assert link.snapshot()["throttle"] == 180
    assert all(c.value >= protocol.THROTTLE_ACTIVE_MIN for c in link.transport.sent
               if c.kind == "throttle" and c.value != protocol.VALUE_MAX)


def test_manual_unbrake_uses_start_command_to_release_brake(link):
    link.remote("brake")
    assert wait_for(lambda: not link.snapshot()["busy"])
    assert link.snapshot()["brake"] == 200
    mark = len(link.transport.sent)
    assert link.remote("unbrake") == ["AT+C200"]
    assert wait_for(lambda: not link.snapshot()["busy"])
    assert texts(link.transport, mark) == ["AT+C200"]
    assert link.snapshot()["brake"] == 0


def test_connected_manual_actions_delegate_command_selection_to_server(link):
    calls = []
    link.transport.kind = "tcp"
    link.options["transport"]["control_api_host"] = "127.0.0.1"

    def remote(action):
        calls.append(action)
        sent = {"brake": ["AT+B1"], "unbrake": ["AT+C200"],
                "park": ["AT+Y254", "AT+B1", "AT+TM", "AT+B249"]}[action]
        return {"sent": sent, "state": {"vehicle": {"gear": "D", "motion": "estop",
                                                              "throttle": None, "brake": None,
                                                              "steer": 0},
                                                   "control": "network", "upper_enabled": True}}

    link.remote_api.remote = remote
    before = len(link.transport.sent)
    assert link.remote("brake") == ["AT+B1"]
    assert link.remote("unbrake") == ["AT+C200"]
    assert calls == ["brake", "unbrake"]
    assert len(link.transport.sent) == before


def test_gear_changes_go_through_neutral_with_spacing_and_satisfy_the_protocol(link):
    vehicle = SimulatedVehicle()
    stamps = []
    original = link.transport.send

    def send(command):
        stamps.append((time.monotonic(), command.text))
        vehicle.handle(command.text, time.monotonic())
        return original(command)
    link.transport.send = send
    for action in ("drive", "start", "brake", "reverse", "start", "brake", "neutral"):
        link.remote(action)
    assert wait_for(lambda: not link.snapshot()["busy"], 10.)
    sent = [t for _, t in stamps if t != "AT+STA"]
    assert sent == ["AT+B249", "AT+D249", "AT+C200", "AT+Y254", "AT+B200",
                    "AT+B249", "AT+R249", "AT+C200", "AT+Y254", "AT+B200", "AT+B249"]
    gears = [t for t, text in stamps if text in ("AT+B249", "AT+D249", "AT+R249")]
    assert all(b - a >= .5 for a, b in zip(gears, gears[1:]))
    assert vehicle.violations == []
    assert link.snapshot()["gear"] == "N"


@pytest.mark.parametrize(("gear", "expected"), [
    ("N", ["AT+D249", "AT+C200"]),
    ("D", ["AT+C200"]),
    ("R", ["AT+C200"]),
    ("?", ["AT+B249", "AT+D249", "AT+C200"]),
])
def test_remote_start_selects_drive_and_observes_the_start_delay(link, gear, expected):
    vehicle = SimulatedVehicle()
    vehicle.gear = "N" if gear == "?" else gear
    stamps = []
    original = link.transport.send

    def send(command):
        now = time.monotonic()
        stamps.append((now, command.text))
        vehicle.handle(command.text, now)
        return original(command)

    link.transport.send = send
    link.controller.gear = gear
    link.controller._t_gear = time.monotonic() - .8

    queued = link.remote("start")

    assert queued == expected
    assert wait_for(lambda: not link.snapshot()["busy"], 5.)
    sent = [text for _, text in stamps if text != "AT+STA"]
    assert sent == expected
    start_at = next(now for now, text in stamps if text == "AT+C200")
    if "AT+D249" in expected:
        drive_at = next(now for now, text in stamps if text == "AT+D249")
        assert start_at - drive_at >= link.controller.start_delay - .02
    expected_gear = "R" if gear == "R" else "D"
    assert vehicle.gear == expected_gear and vehicle.throttle == protocol.THROTTLE_START and vehicle.brake == 0
    assert not vehicle.violations and not vehicle.warnings


def test_reengaging_auto_output_ends_remote_and_starts_from_a_known_state(link):
    link.remote("drive")
    link.remote("start")
    assert wait_for(lambda: not link.snapshot()["busy"])
    before = len(link.transport.sent)
    link.set_auto(True)
    assert not link.snapshot()["remote"]
    for i in range(40):
        link.update(frame(i))
        time.sleep(.02)
    assert texts(link.transport, before)[:2] == ["AT+Y254", "AT+B200"]   # 先松油门、刹车，再重新挂挡起步


def test_emergency_stop_latch_blocks_moving_off_by_remote(link):
    link.emergency_stop()
    assert wait_for(lambda: not link.snapshot()["estop_pending"])
    for action in ("drive", "start", "faster"):
        with pytest.raises(RuntimeError, match="急停"):
            link.remote(action)
    link.remote("left")                              # 转向、刹车、空挡仍可用
    link.remote("neutral")
    assert wait_for(lambda: not link.snapshot()["busy"])


def test_disconnect_while_remote_driving_parks_the_vehicle(tmp_path):
    transport = DryRunTransport()
    lk = VehicleLink(quick_config(tmp_path), transport=transport, log_dir=tmp_path)
    lk.connect()
    assert wait_for(lambda: lk.snapshot()["usable"])
    lk.remote("drive")
    lk.remote("start")
    lk.remote("left")
    assert wait_for(lambda: not lk.snapshot()["busy"])
    lk.remote("faster")                              # 还没发出就断开：不能排在停车之后再发
    lk.close(3.)
    tail = texts(transport)[-4:]
    assert tail == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]


def test_remote_refused_when_link_unusable(tmp_path):
    lk = VehicleLink(quick_config(tmp_path), transport=DryRunTransport(), log_dir=tmp_path)
    with pytest.raises(RuntimeError, match="链路不可用"):
        lk.remote("left")
    with pytest.raises(ValueError):
        lk.remote("fly")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_window_buttons_take_over_and_show_remote_state(app, tmp_path, monkeypatch):
    monkeypatch.setattr(vehicle_panel.QMessageBox, "warning", lambda *a: None)
    win = vehicle_panel.VehicleWindow(quick_config(tmp_path))
    win.show()
    try:
        assert all(not b.isEnabled() for b in win.remote_buttons.values())
        monkeypatch.setattr(vehicle_panel, "VehicleLink",
                            lambda cfg, log_dir=None: VehicleLink(cfg, transport=DryRunTransport(), log_dir=log_dir))
        win.connect_link()
        assert wait_for(lambda: (win.refresh(), app.processEvents(), win.link.snapshot()["usable"])[2])
        win.refresh()
        assert all(b.isEnabled() for b in win.remote_buttons.values())
        win.auto_button.click()
        for i in range(30):
            win.on_frame(frame(i))
            app.processEvents()
            time.sleep(.02)
        assert win.link.snapshot()["engaged"]
        win.remote_buttons["brake"].click()
        app.processEvents()
        s = win.link.snapshot()
        assert not s["engaged"] and s["remote"]
        win.refresh()
        assert "遥控中" in win.remote_state.text() and "结束遥控" in win.auto_button.text()
        assert not win.auto_button.isChecked()
        assert wait_for(lambda: not win.link.snapshot()["busy"])
        assert win.link.snapshot()["motion"] == "braked"
    finally:
        win.shutdown()
        win.close()
        app.processEvents()
