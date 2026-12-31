"""车载服务端：协议检查、换挡间隔、控制权、急停、看门狗、串口、UDP/TCP、网页接口、配置，
以及用上位机（rural_av_sim）真实的车辆接入代码联调。"""
import http.client
import json
import os
import socket
import threading
import time

import pytest

from vserver import rules, settings
from vserver.core import VehicleServer
from vserver.net import NetServer
from vserver.serial_link import SerialLink, SimDevice
from vserver.web import Api, WebServer


# ---------------------------------------------------------------- 夹具
class RecordingDevice:
    """假串口：记录写出的每一行和时刻；AT+STA 时回一行，便于检查回传转发。"""

    def __init__(self):
        self.lines, self.times, self._out = [], [], b""
        self.lock = threading.Lock()
        self.fail = False
        self.closed = False

    def write(self, data):
        if self.fail:
            raise OSError("设备已拔出")
        text = data.decode().rstrip("\r\n")
        with self.lock:
            self.lines.append(text)
            self.times.append(time.monotonic())
            if text == "AT+STA":
                self._out += b"STA G=N V=0.0\r\n"

    def read(self, n):
        time.sleep(.005)
        with self.lock:
            data, self._out = self._out[:n], self._out[n:]
        return data

    def close(self):
        self.closed = True


PARK = ["AT+Y254", "AT+B1", "AT+TM", "AT+B249"]


def make_cfg(tmp_path, **safety):
    cfg = settings.load(str(tmp_path / "none.ini"))
    cfg["log"]["dir"] = str(tmp_path)
    cfg["network"]["allow_upper_machine"] = True
    cfg["safety"].update(safety)
    return cfg


def wait_for(cond, timeout=5.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(.01)
    return False


@pytest.fixture(autouse=True)
def isolate_received_files(tmp_path, monkeypatch):
    from vserver import desktop
    monkeypatch.setattr(desktop, "receive_directory", lambda: tmp_path / "文件传输" / "接收")


@pytest.fixture
def server(tmp_path):
    dev = RecordingDevice()
    cfg = make_cfg(tmp_path)
    link = SerialLink("COM9", 115200, opener=lambda p, b: dev)
    core = VehicleServer(cfg, serial=link)
    core.start()
    assert wait_for(lambda: dev.lines[-4:] == PARK)   # 连上先停车
    core.dev = dev
    yield core
    core.shutdown(park=False)


def settle(core):
    assert wait_for(lambda: not core.queue and core._estop is None and core.inflight is None)


def sent_after(core, n):
    return core.dev.lines[n:]


# ---------------------------------------------------------------- 协议解析
def test_parse_accepts_protocol_commands_and_rejects_the_rest():
    assert rules.parse("at+tl5").value == 5 and rules.parse("AT+TR7").value == -7
    assert rules.parse("AT+C200").kind == "start" and rules.parse("AT+Y254").kind == "throttle"
    assert rules.parse("AT+B1").kind == "estop" and rules.parse("AT+B250").kind == "tap"
    assert rules.parse("AT+B200").kind == "brake"
    assert rules.parse("TM", lenient=True) is rules.CENTER
    for bad, why in (("AT+C120", "起步"), ("AT+Y300", "0–254"), ("AT+TL31", "0–30"), ("AT+B300", "0–254"),
                     ("TL5", "AT+"), ("AT+FOO", "不是协议")):
        with pytest.raises(ValueError, match=why):
            rules.parse(bad)


def test_split_lines_handles_cr_lf_crlf_and_partial():
    lines, rest = rules.split_lines(b"AT+TM\rAT+STA\r\nAT+TL2\nAT+Y2")
    assert lines == ["AT+TM", "AT+STA", "AT+TL2"] and rest == b"AT+Y2"


def test_device_live_status_replaces_server_placeholder_for_carla_queries(server):
    actual = "STA G=D Y=200 X=0 T=M V=3.2 SER=SIM UPPER=1 CTRL=NET"
    server.dev.status_line = lambda: actual
    replies = []

    server.handle_line("AT+STA", "TCP 127.0.0.1:1234", replies.append)

    assert replies == [actual]
    assert server.last_vehicle_reply == actual
    assert not server.queue


# ---------------------------------------------------------------- 状态相关的检查
def test_gear_change_spacing_is_enforced_by_queueing(server):
    n = len(server.dev.lines)
    for line in ("AT+D249", "AT+B249", "AT+R249"):
        server.handle_line(line, "test")
    settle(server)
    assert sent_after(server, n) == ["AT+D249", "AT+B249", "AT+R249"]
    t = server.dev.times[n:]
    assert t[1] - t[0] >= .5 and t[2] - t[1] >= .5          # 太早的换挡排队等，不丢弃


def test_switching_between_drive_and_reverse_without_neutral_is_rejected(server):
    replies = []
    server.handle_line("AT+D249", "test", replies.append)
    server.handle_line("AT+R249", "test", replies.append)
    settle(server)
    assert "AT+R249" not in server.dev.lines
    assert replies and replies[-1].startswith("ERR AT+R249") and "空挡" in replies[-1]


def test_low_throttle_and_start_in_neutral_are_rejected(server):
    replies = []
    server.handle_line("AT+C200", "test", replies.append)          # 刚停车挂了空挡
    server.handle_line("AT+Y160", "test", replies.append)
    assert len(replies) == 2 and "空挡下起步" in replies[0] and "下限 170" in replies[1]
    n = len(server.dev.lines)
    server.handle_line("AT+Y170", "test", replies.append)
    settle(server)
    assert sent_after(server, n) == ["AT+Y170"]


def test_lower_network_throttle_only_after_forward_start_and_never_for_local_commands(server):
    replies = []
    source = 'TCP 127.0.0.1:1234'
    server.handle_line('AT+D249', source)
    settle(server)
    server.handle_line('AT+Y120', source, replies.append)
    server.handle_line('AT+C140', source, replies.append)
    server.handle_line('AT+C160', source, replies.append)
    assert len(replies) == 3 and '下限 170' in replies[0] and '起步' in replies[1] and '下限 170' in replies[2]
    server.handle_line('AT+C200', source)
    settle(server)
    n = len(server.dev.lines)
    for value in (160, 140, 120, 119, 254):
        server.handle_line(f'AT+Y{value}', source, replies.append)
    settle(server)
    assert sent_after(server, n) == ['AT+Y160', 'AT+Y140', 'AT+Y120', 'AT+Y254']
    assert len(replies) == 4 and '下限 120' in replies[-1]
    with pytest.raises(ValueError, match='下限 170'):
        server.send_text('Y120')
    server.handle_line('AT+Y120', source, replies.append)
    assert '本机遥控中' in replies[-1]
    server.hand_back()
    server.handle_line('AT+X200', source)
    settle(server)
    server.handle_line('AT+Y120', source, replies.append)
    assert '下限 170' in replies[-1]
    for text in ('AT+B249', 'AT+R249', 'AT+C200'):
        server.handle_line(text, source)
    settle(server)
    replies.clear()
    server.handle_line('AT+Y120', source, replies.append)
    assert '下限 170' in replies[0]


@pytest.mark.parametrize('basic,drive,limit', [(170, 145, 145), (170, 90, 120), (180, 120, 180)])
def test_custom_server_throttle_limits_are_enforced_while_driving(tmp_path, basic, drive, limit):
    cfg = make_cfg(tmp_path)
    cfg['rules'].update(throttle_min=basic, drive_throttle_min=drive)
    dev = RecordingDevice()
    core = VehicleServer(cfg, serial=SerialLink('TEST', 115200, opener=lambda p, b: dev))
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)
        core.handle_line('AT+D249', 'test')
        core.handle_line('AT+C200', 'test')
        settle(core)
        replies = []
        core.handle_line(f'AT+Y{limit-1}', 'test', replies.append)
        core.handle_line(f'AT+Y{limit}', 'test', replies.append)
        settle(core)
        assert len(replies) == 1 and f'下限 {limit}' in replies[0]
        assert dev.lines[-1] == f'AT+Y{limit}'
    finally:
        core.shutdown(park=False)


def test_local_carla_adapter_accepts_fast_throttle_and_rejects_below_protocol_floor(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["serial"]["simulate"] = True
    cfg["network"].update(host="127.0.0.1", tcp_port=28002)
    dev = RecordingDevice()
    link = SerialLink("CARLA 虚拟车辆", 115200, opener=lambda p, b: dev)
    core = VehicleServer(cfg, serial=link, carla=True)
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)
        replies = []
        for value in (160, 150, 141, 140, 254):
            core.handle_line(f"AT+Y{value}", "TCP 127.0.0.1:1234", replies.append)
        settle(core)
        assert core.throttle_min == 141 and cfg["rules"]["throttle_min"] == 170
        assert Api(core, cfg).state()[1]["throttle_min"] == 141
        assert Api(core, cfg).state()[1].get('drive_throttle_min') == 141
        assert dev.lines[-4:] == ["AT+Y160", "AT+Y150", "AT+Y141", "AT+Y254"]
        assert len(replies) == 1 and "下限 141" in replies[0]
        for line in ('AT+D249', 'AT+C200'):
            core.handle_line(line, 'test')
        settle(core)
        core.handle_line('AT+Y120', 'test', replies.append)
        assert len(replies) == 2 and '下限 141' in replies[-1]
    finally:
        core.shutdown(park=False)


def test_carla_dashboard_reads_cached_measurements_without_refreshing_heartbeat(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["serial"]["simulate"] = True
    cfg["network"].update(host="127.0.0.1", tcp_port=28002)
    dev = RecordingDevice()
    link = SerialLink("CARLA 虚拟车辆", 115200, opener=lambda p, b: dev)
    core = VehicleServer(cfg, serial=link, carla=True)
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)
        dev.status_line = lambda: pytest.fail("网页刷新不能触发车辆心跳")
        api = Api(core, cfg)
        assert api.state()[1]["vehicle"]["carla"] == {}
        core._serial_line("STA T=M CARLA=1 WH=5.41 HD=3.60 LAT=0.19")
        vehicle = api.state()[1]["vehicle"]
        assert vehicle["steer"] == 0
        assert vehicle["carla"] == {"wheel_deg": 5.41, "heading_deg": 3.6, "lateral_m": .19}
        core._serial_line("STA T=M CARLA=1 WH=0 HD=nan LAT=-0.32")
        assert api.state()[1]["vehicle"]["carla"] == {"wheel_deg": 0., "lateral_m": -.32}
        core.last_vehicle_reply_t -= 3.
        assert api.state()[1]["vehicle"]["carla"] == {}
        assert dev.lines == PARK
    finally:
        core.shutdown(park=False)


@pytest.mark.parametrize("carla,simulated,adapter,host,port", [
    (False, False, True, "127.0.0.1", 28002), (False, True, True, "127.0.0.1", 28002),
    (True, False, True, "127.0.0.1", 28002), (True, True, True, "0.0.0.0", 28002),
    (True, True, True, "127.0.0.1", 8002), (True, True, False, "127.0.0.1", 28002)])
def test_only_the_explicit_local_carla_server_can_lower_throttle_min(tmp_path, carla, simulated, adapter, host, port):
    cfg = make_cfg(tmp_path)
    cfg["network"].update(host=host, tcp_port=port)
    cfg["serial"]["simulate"] = simulated
    cfg["rules"]["throttle_min"] = 141
    link = SerialLink("测试", 115200, opener=lambda p, b: RecordingDevice()) if adapter else None
    core = VehicleServer(cfg, serial=link, carla=carla)
    try:
        assert core.throttle_min == 170
    finally:
        core.shutdown(park=False)


def test_disabled_upper_permission_is_reported_and_blocks_network_driving(tmp_path):
    dev = RecordingDevice()
    cfg = make_cfg(tmp_path)
    cfg["network"]["allow_upper_machine"] = False
    core = VehicleServer(cfg, serial=SerialLink("COM9", 115200, opener=lambda p, b: dev))
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)
        replies = []
        core.handle_line("AT+STA", "net", replies.append)
        assert replies and "UPPER=0" in replies[-1] and "CTRL=LOCAL" in replies[-1]
        settle(core)
        count = len(dev.lines)
        core.handle_line("AT+D249", "net", replies.append)
        settle(core)
        assert len(dev.lines) == count
        assert replies[-1].startswith("ERR AT+D249") and "未开启上位机控制权限" in replies[-1]
        assert not core.upper_enabled and core.control == "local"
    finally:
        core.shutdown(park=False)


def test_revoking_upper_permission_takes_local_control_and_parks_a_moving_vehicle(server):
    server.handle_line("AT+D249", "net")
    server.handle_line("AT+C200", "net")
    settle(server)
    assert server.motion == "rolling"
    count = len(server.dev.lines)
    server.set_options(allow_upper_machine=False)
    settle(server)
    assert not server.upper_enabled and server.control == "local"
    assert server.dev.lines[count:] == PARK


def test_enforce_off_only_warns(server):
    server.enforce = False
    n = len(server.dev.lines)
    server.handle_line("AT+Y100", "test")
    settle(server)
    assert sent_after(server, n) == ["AT+Y100"]
    assert any(e["kind"] == "WARN" and "照发" in e["detail"] for e in server.events)


# ---------------------------------------------------------------- 控制权 / 急停
def test_local_takeover_blocks_network_driving_but_answers_status_and_estop(server):
    server.handle_line("AT+D249", "net")
    server.handle_line("AT+C200", "net")
    settle(server)
    server.remote("left")
    replies = []
    server.handle_line("AT+TR5", "net", replies.append)
    assert replies[-1].startswith("ERR AT+TR5") and "本机遥控中" in replies[-1]
    server.handle_line("AT+STA", "net", replies.append)
    assert replies[-1].startswith("STA ") and "CTRL=LOCAL" in replies[-1]
    settle(server)
    n = len(server.dev.lines)
    server.handle_line("AT+B1", "net")                             # 急停谁发都执行
    settle(server)
    assert sent_after(server, n) == ["AT+B1"]
    server.remote("handback")
    server.handle_line("AT+TM", "net")
    settle(server)
    assert server.dev.lines[-1] == "AT+TM"


def test_connect_handback_rechecks_driver_and_pending_commands(server):
    settle(server)
    server.take_local()
    server.motion = "stopped"
    before = list(server.dev.lines)
    server.remote("takeover")
    server.remote("connect_handback")
    assert server.human_takeover and server.control == "local"
    server.remote("takeover")
    server.take_local()
    with server._lock:
        manual = server.remote("left")
        server.remote("connect_handback")
        assert server.control == "local"
    settle(server)
    assert server.dev.lines == before + manual
    server.remote("connect_handback")
    assert server.control == "network" and not server.queue


def test_takeover_drops_pending_network_commands_but_keeps_vehicle_state(server):
    server.handle_line("AT+D249", "net")
    server.handle_line("AT+C200", "net")
    settle(server)
    server.handle_line("AT+B249", "net")         # 换挡要等间隔：还在队列里
    server.take_local()
    settle(server)
    assert server.gear == "D" and server.motion == "rolling"       # 没有停车，也没有执行作废的换挡
    assert server.dev.lines[-1] == "AT+C200"


def test_estop_jumps_the_queue_and_clears_it(server):
    server.handle_line("AT+D249", "net")
    server.handle_line("AT+B249", "net")
    server.handle_line("AT+D249", "net")
    time.sleep(.05)
    n = len(server.dev.lines)
    server.remote("estop")
    settle(server)
    assert sent_after(server, n) == ["AT+B1"] and server.control == "local"


def test_manual_takeover_button_stops_auto_commands_without_braking(server):
    settle(server)
    count = len(server.dev.lines)
    server._t_write = server.clock() + 60.
    server.handle_line("AT+Y190", "net")
    assert len(server.queue) == 1

    assert server.remote("takeover") == []
    assert server.control == "local" and not server.queue
    assert server.human_takeover
    assert len(server.dev.lines) == count
    assert "CTRL=LOCAL" in server.status_line()
    assert server.snapshot()["human_takeover"]
    server._t_write = server.clock()


def test_takeover_cancels_pending_network_estop_but_keeps_local_estop(tmp_path):
    core = VehicleServer(make_cfg(tmp_path), serial=SerialLink("COM9", 115200, opener=lambda p, b: RecordingDevice()))
    core._estop = "TCP 127.0.0.1:1234"

    core.remote("takeover")

    assert core._estop is None
    assert any("待发上位机急刹" in event["detail"] for event in core.events)

    core._estop = "本机"
    core.take_local()
    assert core._estop == "本机"


def test_human_takeover_disables_automatic_watchdog_braking(server):
    server.set_options(watchdog_s=.1)
    server.gear, server.throttle, server.motion = "D", 190, "rolling"
    server.remote("takeover")
    time.sleep(.25)
    assert server.human_takeover and not server.watchdog_fired
    assert not server.queue
    assert server.remote("takeover") == []
    assert not server.human_takeover
    assert server.control == "network"



def test_remote_buttons_accumulate_and_clamp(server):
    for _ in range(3):
        server.remote("left")
    for _ in range(12):
        server.remote("faster")
    settle(server)
    steer = [x for x in server.dev.lines if x.startswith("AT+TL")]
    assert steer[:3] == ["AT+TL2", "AT+TL4", "AT+TL6"]
    assert server.throttle == rules.THROTTLE_ACTIVE_MIN
    throttle_lines = [x for x in server.dev.lines if x.startswith("AT+Y") and x != "AT+Y254"]
    assert throttle_lines[:3] == ["AT+Y190", "AT+Y180", "AT+Y170"]
    assert server.remote("slower") == ["AT+Y180"]
    settle(server)
    assert server.remote("drive") == ["AT+D249"] and server.remote("reverse") == ["AT+B249", "AT+R249"]
    settle(server)
    assert server.gear == "R"


@pytest.mark.parametrize("side, opposite, button", [("R", "L", "left"), ("L", "R", "right")])
def test_remote_steering_returns_to_center_before_reversing(server, side, opposite, button):
    server.send_text(f"T{side}14")
    settle(server)
    count = len(server.dev.lines)
    expected = [f"AT+T{side}{n}" for n in (12, 10, 8, 6, 4, 2)] + ["AT+TM", f"AT+T{opposite}2"]
    for command in expected:
        assert server.remote(button) == [command]
    settle(server)
    assert sent_after(server, count) == expected
    assert f"T={opposite}2 " in server.status_line()
    server.send_text(f"T{side}1")
    assert server.remote(button) == ["AT+TM"]
    settle(server)
    assert server.snapshot()["vehicle"]["steer"] == 0
    assert "T=M " in server.status_line()


def test_remote_steering_uses_inflight_value_until_write_completes(server, monkeypatch):
    writing, resume = threading.Event(), threading.Event()
    original = server.dev.write

    def delayed(data):
        writing.set()
        resume.wait(3)
        original(data)

    monkeypatch.setattr(server.dev, "write", delayed)
    try:
        server.send_text("TR14")
        assert writing.wait(2)
        assert server.snapshot()["vehicle"]["steer"] == 0
        assert server.remote("left") == ["AT+TR12"]
        assert server.remote("left") == ["AT+TR10"]
    finally:
        resume.set()
    settle(server)
    assert server.dev.lines[-3:] == ["AT+TR14", "AT+TR12", "AT+TR10"]


def test_status_reports_driver_and_command_state_without_changing_watchdog(server):
    server.remote("takeover")
    assert "HUMAN=1" in server.status_line()
    assert "MOTION=estop" in server.status_line()
    server.remote("takeover")
    assert "HUMAN=0" in server.status_line()
    server.remote("unbrake")
    settle(server)
    assert server.snapshot()["vehicle"]["motion"] == "stopped"
    assert "MOTION=stopped" in server.status_line()


def test_remote_unbrake_uses_protocol_release_command(server):
    server.remote("brake")
    settle(server)
    assert server.dev.lines[-1] == "AT+B1"
    count = len(server.dev.lines)
    assert server.remote("unbrake") == ["AT+C200"]
    settle(server)
    assert server.dev.lines[count:] == ["AT+C200"]
    assert server.brake == 0 and server.throttle == 200


def test_remote_brake_and_tap_use_distinct_protocol_commands(server):
    assert server.remote("brake") == ["AT+B1"]
    settle(server)
    assert server.dev.lines[-1] == "AT+B1"

    count = len(server.dev.lines)
    assert server.remote("tap") == ["AT+B250"]
    settle(server)
    assert server.dev.lines[count:] == ["AT+B250"]


def test_remote_brake_uses_emergency_command_and_tap_bypasses_long_interval(server):
    settle(server)
    server.min_interval = 2.
    server._t_write = server.clock() + 60.
    count = len(server.dev.lines)

    assert server.remote("brake") == ["AT+B1"]
    assert wait_for(lambda: server.dev.lines[count:] == ["AT+B1"], .5)

    server.remote("handback")
    server._t_write = server.clock() + 60.
    count = len(server.dev.lines)
    assert server.remote("tap") == ["AT+B250"]
    assert wait_for(lambda: server.dev.lines[count:] == ["AT+B250"], .5)
    server._t_write = server.clock()


def test_braking_bypasses_long_serial_interval_and_preempts_stale_commands(server):
    settle(server)
    server.min_interval = 2.
    server._t_write = server.clock() + 60.
    count = len(server.dev.lines)

    server.handle_line("AT+TL4", "net")
    server.handle_line("AT+X200", "net")
    assert wait_for(lambda: len(server.dev.lines) > count, .5)
    assert server.dev.lines[count:] == ["AT+B200"]
    assert not server.queue

    server._t_write = server.clock() + 60.
    count = len(server.dev.lines)
    assert server.remote("park")[1] == "AT+B1"
    assert wait_for(lambda: "AT+B1" in server.dev.lines[count:], .5)
    assert server.dev.lines[count:2 + count] == ["AT+Y254", "AT+B1"]
    server._t_write = server.clock()


# ---------------------------------------------------------------- 看门狗
def test_watchdog_parks_when_the_upper_side_goes_quiet(tmp_path):
    dev = RecordingDevice()
    core = VehicleServer(make_cfg(tmp_path, watchdog_s=1.), serial=SerialLink("COM9", 115200, opener=lambda p, b: dev))
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)          # 先等串口连上、启动停车发完
        settle(core)
        core.handle_line("AT+D249", "net")
        core.handle_line("AT+C200", "net")
        settle(core)
        assert not core.watchdog_fired
        core.handle_line("AT+STA", "net")         # 换挡间隔 0.5 s 比看门狗 0.4 s 长：从这里重新算起
        settle(core)
        n = len(dev.lines)
        assert wait_for(lambda: core.watchdog_fired, 3.)
        settle(core)
        assert dev.lines[n:] == PARK
        assert core.gear == "N"
    finally:
        core.shutdown(park=False)


def test_status_queries_keep_the_watchdog_quiet(tmp_path):
    dev = RecordingDevice()
    core = VehicleServer(make_cfg(tmp_path, watchdog_s=.4), serial=SerialLink("COM9", 115200, opener=lambda p, b: dev))
    core.start()
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)          # 先等串口连上、启动停车发完
        settle(core)
        core.handle_line("AT+D249", "net")
        core.handle_line("AT+C200", "net")
        for _ in range(12):
            time.sleep(.1)
            core.handle_line("AT+STA", "net")
        assert core.motion == "rolling"
        core.watchdog_fired = False
        for _ in range(12):
            time.sleep(.1)
            core.handle_line("AT+STA", "net")
        assert not core.watchdog_fired and core.motion == "rolling"
    finally:
        core.shutdown(park=False)


def test_local_manual_driving_is_not_parked_while_the_service_page_keeps_polling(tmp_path):
    dev = RecordingDevice()
    core = VehicleServer(make_cfg(tmp_path, watchdog_s=.4),
                         serial=SerialLink("COM9", 115200, opener=lambda p, b: dev))
    core.start()
    poll_stop = threading.Event()

    def page_poll():
        while not poll_stop.is_set():
            core.touch_web()
            poll_stop.wait(.1)

    poller = threading.Thread(target=page_poll, name="test-web-poll", daemon=True)
    try:
        assert wait_for(lambda: dev.lines[-4:] == PARK)
        settle(core)
        poller.start()                                  # the real page starts polling before local control moves
        core.remote("drive")
        core.remote("start")
        settle(core)
        count = len(dev.lines)
        time.sleep(1.2)
        settle(core)
        assert not core.watchdog_fired and core.motion == "rolling"
        assert dev.lines[count:] == []
    finally:
        poll_stop.set()
        if poller.is_alive():
            poller.join(timeout=1.)
        core.shutdown(park=False)


# ---------------------------------------------------------------- 串口
def test_serial_down_rejects_driving_and_withholds_status_then_reconnects(tmp_path):
    dev = RecordingDevice()
    state = {"ok": False}

    def opener(port, baud):
        if not state["ok"]:
            raise OSError("找不到 COM9")
        return dev
    core = VehicleServer(make_cfg(tmp_path), serial=SerialLink("COM9", 115200, reconnect_s=.1, opener=opener))
    core.start()
    try:
        assert wait_for(lambda: "找不到" in core.serial.message)
        replies = []
        core.handle_line("AT+STA", "net", replies.append)
        core.handle_line("AT+TL3", "net", replies.append)
        assert len(replies) == 1 and "串口未连接" in replies[0]   # 不回 STA：上位机会判为车辆不应答
        state["ok"] = True
        assert wait_for(lambda: core.serial.connected and dev.lines[-4:] == PARK)
        dev.fail = True                                              # 拔线
        core.handle_line("AT+TL3", "net")
        # 断开后状态改为未知；重连要等 reconnect_s，不在断开的瞬间反复开关
        assert wait_for(lambda: not core.serial.connected and core.gear == "?")
        assert "写入失败" in core.serial.message
    finally:
        core.shutdown(park=False)


def test_vehicle_replies_are_forwarded_to_the_upper_side(server):
    replies = []
    server.handle_line("AT+STA", "net", replies.append)
    assert wait_for(lambda: any(r == "STA G=N V=0.0" for r in replies))
    assert replies[0].startswith("STA G=N") and "SER=OK" in replies[0]


def test_serial_close_releases_open_device(tmp_path):
    dev = RecordingDevice()
    link = SerialLink("COM9", 115200, opener=lambda p, b: dev)
    core = VehicleServer(make_cfg(tmp_path), serial=link)
    core.start()
    assert wait_for(lambda: link.connected)
    core.shutdown(park=False)
    assert dev.closed


def test_sim_device_reports_state():
    dev = SimDevice()
    for text in ("AT+D249", "AT+C200", "AT+TL4", "AT+STA"):
        dev.write(text.encode() + b"\r")
    assert dev.read(200).startswith(b"STA G=D Y=200 X=0 T=L4")


def test_sim_device_smaller_throttle_value_produces_more_drive():
    def speed_at(throttle):
        dev = SimDevice()
        dev.gear, dev.brake, dev.throttle, dev._t = "D", 0, throttle, time.monotonic() - 1.
        dev._integrate()
        return dev.speed

    assert speed_at(160) > speed_at(170) > speed_at(190) > 0.


def test_sim_device_tap_brake_is_a_short_pulse():
    dev = SimDevice()
    dev.gear, dev.brake, dev.throttle, dev.speed = "D", 0, 190, 5.
    dev.write(b"AT+B250\r")
    assert dev.tap_until > time.monotonic()

    dev._t = time.monotonic() - .1
    dev._integrate()
    assert dev.speed < 5.

    dev.tap_until = time.monotonic() - .01
    dev._t = time.monotonic() - 1.
    dev._integrate()
    assert dev.speed > 0.


# ---------------------------------------------------------------- 网络（真实套接字）
@pytest.fixture
def net(server):
    n = NetServer(server, "127.0.0.1", 0, 0)
    n.start()
    assert n.udp and n.tcp
    yield n
    n.close()


def test_udp_reply_goes_back_to_the_sending_socket(server, net):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.)
    sock.sendto(b"AT+TL3\rAT+STA\r", ("127.0.0.1", net.udp_port))
    data = sock.recvfrom(4096)[0]
    sock.close()
    assert data.startswith(b"STA ")
    settle(server)
    assert "AT+TL3" in server.dev.lines


def test_tcp_lines_split_across_packets(server, net):
    sock = socket.create_connection(("127.0.0.1", net.tcp_port), timeout=2.)
    sock.sendall(b"AT+T")
    time.sleep(.05)
    sock.sendall(b"L5\r\nAT+Y100\r")
    data = b""
    while b"ERR" not in data:
        data += sock.recv(4096)
    sock.close()
    settle(server)
    assert "AT+TL5" in server.dev.lines and b"ERR AT+Y100" in data


# ---------------------------------------------------------------- 与上位机（rural_av_sim）联调
rural = pytest.importorskip("ruralav.vehicle.transport", reason="找不到 rural_av_sim")


@pytest.mark.parametrize("kind", ["udp", "tcp"])
def test_upper_side_transports_talk_to_the_server(server, net, kind):
    from ruralav.vehicle import protocol
    from ruralav.vehicle.transport import TcpTransport, UdpTransport
    port = net.udp_port if kind == "udp" else net.tcp_port
    t = (UdpTransport if kind == "udp" else TcpTransport)({"host": "127.0.0.1", "port": port, "line_ending": "cr",
                                                           "timeout_s": 1.})
    n = len(server.dev.lines)
    for cmd in (protocol.throttle(254), protocol.brake(200), protocol.GEAR_DRIVE, protocol.STEER_CENTER,
                protocol.START, protocol.steer(3)):
        assert t.send(cmd).ok
    assert t.send(protocol.STATUS).ok
    time.sleep(.3)
    reply = t.read_reply()
    assert "STA G=" in reply
    settle(server)                    # 换挡要等间隔；急停会作废还在排队的指令，所以先等它们发完
    assert t.send(protocol.EMERGENCY_STOP).ok
    time.sleep(.1)
    settle(server)
    t.close()
    got = [x for x in sent_after(server, n) if x != "AT+STA"]
    assert got == ["AT+Y254", "AT+B200", "AT+D249", "AT+TM", "AT+C200", "AT+TL3", "AT+B1"]
    assert not [e for e in server.events if e["kind"] == "REJ"]


def test_full_vehicle_link_drives_through_the_server_without_violations(server, net):
    """上位机的 VehicleLink（自动输出状态机）经 TCP 连本服务端：起步序列全部放行，链路判为在线。"""
    from ruralav.config import load_config
    from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
    from ruralav.vehicle.link import VehicleLink
    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="tcp", host="127.0.0.1", port=net.tcp_port, dry_run=False)
    cfg["vehicle"]["log"]["enabled"] = False
    web = WebServer(Api(server, server.cfg, net), "127.0.0.1", 0)
    web.start()
    cfg["vehicle"]["transport"].update(control_api_host="127.0.0.1", control_api_port=web.port)
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online", 5.)
        assert wait_for(lambda: link.snapshot()["server_control"] is True, 5.)
        link.set_auto(True)
        turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
        for i in range(80):
            link.update(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=turn, prediction=PredictionOutput(raw_speed_mps=5.)))
            time.sleep(.05)
        assert wait_for(lambda: link.snapshot()["motion"] == "rolling", 5.)
        assert server.motion == "rolling" and server.gear == "D"
        assert not [e for e in server.events if e["kind"] == "REJ"], [e for e in server.events if e["kind"] == "REJ"]
        link.emergency_stop()                                         # 刹车按钮走车载服务端遥控 API
        assert wait_for(lambda: server.motion == "estop", 3.)
    finally:
        link.close(3.)
        web.close()
    assert server.gear == "N"                                      # 上位机断开前停车挂空挡


@pytest.mark.parametrize("floor", [120, 170])
def test_live_automatic_throttle_reaches_recording_device_on_standard_protocol(
        server, net, monkeypatch, tmp_path, floor):
    from ruralav import config
    from ruralav.types import (Advisory, FrameResult, PredictionOutput, RoadGeometry,
                               RoadGuidanceOutput, SteeringOutput, VehicleTurn)
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    from ruralav.vehicle.link import VehicleLink

    monkeypatch.setattr(config, 'vehicle_settings_path', lambda: tmp_path / 'vehicle_adjustment.json')
    config.save_vehicle_settings({'throttle': {'floor': floor, 'cruise': floor, 'slow': floor + 10}},
                                 config.LIVE_VEHICLE_CONFIG)
    cfg = config.load_config(config.LIVE_VEHICLE_CONFIG)
    options = cfg['vehicle']
    options['transport'].update(kind='tcp', host='127.0.0.1', port=net.tcp_port, dry_run=False, return_delay_s=.1)
    web = WebServer(Api(server, server.cfg, net), '127.0.0.1', 0)
    web.start()
    options['transport'].update(control_api_host='127.0.0.1', control_api_port=web.port)
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()['server_control'] is True)
        link.set_auto(True)
        turn = VehicleTurn(valid=True, angle_deg=0., measurement_kind='suggested', steering_ratio=15.,
                           source=CorridorSteeringEstimator.SOURCE)
        for i in range(120):
            link.update(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory('CRUISE'),
                                    steering_wheel_turn=turn,
                                    prediction=PredictionOutput(raw_speed_mps=5., speed_source='live_operator'),
                                    road_guidance=RoadGuidanceOutput(valid=True, confidence=.95,
                                                                     vehicle_anchored=True, restart_path_verified=True),
                                    lane_capture_time=time.monotonic()))
            if f'AT+Y{floor}' in server.dev.lines:
                break
            time.sleep(.05)
        drive = [line for line in server.dev.lines if line.startswith(('AT+C', 'AT+Y')) and line != 'AT+Y254']
        expected = (['AT+C200', 'AT+Y190', 'AT+Y180', 'AT+Y170'] if floor == 170 else
                    ['AT+C200', 'AT+Y190', 'AT+Y180', 'AT+Y170', 'AT+Y160', 'AT+Y150',
                     'AT+Y140', 'AT+Y130', 'AT+Y120'])
        assert drive == expected
        assert not [e for e in server.events if e['kind'] == 'REJ']
    finally:
        link.close(3.)
        web.close()
    assert wait_for(lambda: server.dev.lines[-4:] == PARK and server.gear == 'N')


def test_client_can_drive_only_after_permission_and_explicit_handback(server, net, web):
    from ruralav.config import load_config
    from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
    from ruralav.vehicle.link import VehicleLink

    server.set_options(allow_upper_machine=False)
    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="tcp", host="127.0.0.1", port=net.tcp_port, dry_run=False,
                                       control_api_host="127.0.0.1", control_api_port=web.port)
    cfg["vehicle"]["log"]["enabled"] = False
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert wait_for(lambda: link.snapshot()["server_control"] is False)
        with pytest.raises(RuntimeError, match="未开启上位机控制权限"):
            link.set_auto(True)

        server.set_options(allow_upper_machine=True)
        link.query_status()
        assert wait_for(lambda: link.snapshot()["server_control"] is False
                        and "本机遥控接管" in link.snapshot()["server_control_reason"])
        assert server.remote("handback") == []
        link.query_status()
        assert wait_for(lambda: link.snapshot()["server_control"] is True)

        link.set_auto(True)
        turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
        for i in range(80):
            link.update(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=turn, prediction=PredictionOutput(raw_speed_mps=5.)))
            time.sleep(.05)
        assert wait_for(lambda: link.snapshot()["motion"] == "rolling")
        assert server.motion == "rolling" and server.gear == "D"
        assert not [e for e in server.events if e["kind"] == "REJ"]
    finally:
        link.close(3.)


# ---------------------------------------------------------------- 网页接口
@pytest.fixture
def web(server, net, tmp_path):
    cfg = dict(server.cfg)
    cfg["_path"] = str(tmp_path / "config.ini")
    api = Api(server, cfg, net)
    w = WebServer(api, "127.0.0.1", 0)
    w.api = api
    w.start()
    yield w
    w.close()


def call(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


@pytest.fixture
def upper_link(server, net, web):
    from ruralav.config import load_config
    from ruralav.vehicle.link import VehicleLink

    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="tcp", host="127.0.0.1", port=net.tcp_port, dry_run=False,
                                       control_api_host="127.0.0.1", control_api_port=web.port, return_delay_s=.05)
    cfg["vehicle"]["timing"]["status_interval_s"] = .15
    cfg["vehicle"]["log"]["enabled"] = False
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["can_control"])
        yield link
    finally:
        link.close()


def test_upper_buttons_keep_network_through_poll_and_park(server, upper_link):
    link = upper_link
    link.set_auto(True)
    link.remote("status")
    assert link.snapshot()["engaged"] and not link.snapshot()["remote"]
    assert link.remote("left") == ["AT+TL2"]
    assert wait_for(lambda: link.snapshot()["steer"] == 2)
    assert server.control == "network" and link.snapshot()["can_control"]
    assert link.snapshot()["remote"] and not link.snapshot()["engaged"]
    link.set_auto(True)
    link.set_auto(False)
    settle(server)
    assert [x for x in server.dev.lines if x != "AT+STA"][-4:] == PARK
    assert server.control == "network" and link.snapshot()["can_remote"]
    link.emergency_stop()
    assert link.snapshot()["estop_latched"] and link.snapshot()["can_control"]
    with pytest.raises(RuntimeError, match="急停"):
        link.remote("unbrake")
    link.reset_emergency()
    link.remote("right")
    link.close()
    settle(server)
    assert server.control == "network" and server.gear == "N"


def test_upper_auto_off_does_not_transfer_control(server, upper_link):
    upper_link.set_auto(True)
    upper_link.set_auto(False)
    assert server.control == "network" and upper_link.snapshot()["can_control"]


def test_upper_cannot_undo_web_control(server, web, upper_link):
    link = upper_link
    link.remote("left")
    assert call(web.port, "POST", "/api/remote", {"action": "center"})[0] == 200
    assert wait_for(lambda: not link.snapshot()["can_control"] and not link.snapshot()["remote"])
    assert not link.snapshot()["can_remote"]
    with pytest.raises(RuntimeError, match="本机"):
        link.remote("right")
    with pytest.raises(RuntimeError, match="本机"):
        link.set_auto(True)
    server.remote("takeover")
    link.emergency_stop()
    settle(server)
    assert server.human_takeover and server.control == "local"
    assert [x for x in server.dev.lines if x != "AT+STA"][-1] == "AT+B1"
    server.remote("handback")
    assert wait_for(lambda: link.snapshot()["can_remote"])
    assert not link.snapshot()["engaged"]


def test_upper_read_only_operations_preserve_queue_and_owner(server, web):
    with server._lock:
        server.handle_line("AT+TL4", "TCP test")
        server.remote("status")
        server.send_text("STA")
        assert server.control == "network"
        assert [cmd.text for cmd, _ in server.queue] == ["AT+TL4", "AT+STA", "AT+STA"]
    for path in ("/api/state", "/api/remote/state", "/api/diagnostics"):
        assert call(web.port, "GET", path)[0] == 200
    assert server.control == "network"


def test_upper_http_commands_use_peer_watchdog_and_respect_local_queue(server, web):
    from ruralav.vehicle.transport import ServerControlApi

    client = ServerControlApi(dict(host="127.0.0.1", control_api_port=web.port))
    web_seen = server.web_seen
    server.set_options(watchdog_s=1.2)
    for action in ("drive", "start", "faster", "slower", "release", "left", "right", "center"):
        before = server.clock()
        result = client.remote(action)
        assert result["state"]["control"] == "network", action
        assert server.peer_seen >= before and server.web_seen == web_seen
    settle(server)
    assert wait_for(lambda: server.watchdog_fired)
    settle(server)
    assert server.control == "network" and server.dev.lines[-4:] == PARK
    server.remote("left")
    settle(server)
    before = list(server.dev.lines)
    for action in ("right", "park", "handback", "takeover"):
        with pytest.raises(RuntimeError):
            client.remote(action)
    assert server.control == "local" and server.dev.lines == before
    server.set_options(allow_upper_machine=False)
    with pytest.raises(RuntimeError):
        client.remote("drive")
    assert client.remote("status")["state"]["upper_enabled"] is False


def test_upper_rejected_click_updates_owner_without_poll(server, upper_link):
    link = upper_link
    with link._lock:
        link.controller.status_interval = 0
        server.remote("takeover")
        with pytest.raises(RuntimeError, match="本机"):
            link.remote("left")
        state = link.snapshot()
        assert state["human_takeover"] and not state["can_remote"] and not state["remote"]
        assert server.control == "local"


def test_upper_old_rejection_cannot_undo_new_handback(server, upper_link, monkeypatch):
    monkeypatch.setattr(time, "monotonic_ns", lambda: 10**18)
    with upper_link._lock:
        server.remote("takeover")
        errors = []
        server.handle_line("AT+TL2", "TCP test", errors.append)
        server.remote("handback")
        upper_link._consume_reply(server.status_line(), False)
        upper_link._consume_reply(errors[0], False)
        assert upper_link.snapshot()["can_control"]


def test_upper_http_brake_survives_concurrent_web_takeover(server):
    with server._lock:
        before = len(server.dev.lines)
        server.remote("brake", upper=True)
        assert server.control == "network"
        server.remote("takeover")
    settle(server)
    assert server.dev.lines[before:] == ["AT+B1"]
    assert server.control == "local" and server.human_takeover


def test_upper_manual_override_cancels_queued_auto_commands(server):
    with server._lock:
        server.handle_line("AT+D249", "TCP test")
        server.handle_line("AT+C200", "TCP test")
        server.remote("left", upper=True)
        server.remote("left", upper=True)
        assert [cmd.text for cmd, _ in server.queue] == ["AT+TL2", "AT+TL4"]
        server.remote("center")
        assert [cmd.text for cmd, _ in server.queue] == ["AT+TM"]
        assert server.control == "local"


def test_upper_simulated_status_respects_local_control(server):
    server.dev.status_line = lambda: "STA G=D SER=SIM UPPER=1 CTRL=NET CARLA=1 FRAME=17"
    server.remote("takeover")
    replies = []
    server.handle_line("AT+STA", "TCP test", replies.append)
    assert "CTRL=LOCAL" in replies[0] and "HUMAN=1" in replies[0] and "FRAME=17" in replies[0]


@pytest.mark.parametrize("interval", [0., .15])
def test_client_and_web_share_steering_state(server, net, web, interval):
    from ruralav.config import load_config
    from ruralav.vehicle.link import VehicleLink

    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="tcp", host="127.0.0.1", port=net.tcp_port, dry_run=False,
                                       control_api_host="127.0.0.1", control_api_port=web.port, return_delay_s=.05)
    cfg["vehicle"]["timing"]["status_interval_s"] = interval
    cfg["vehicle"]["log"]["enabled"] = False
    server.send_text("TR14")
    settle(server)
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["steer"] == -14)
        # 本机手工转向已接管，必须先交还，再从同一转角继续调整。
        with pytest.raises(RuntimeError, match="本机"):
            link.remote("left")
        server.remote("handback")
        link.query_status()
        assert wait_for(lambda: link.snapshot()["can_control"])
        settle(server)
        server.min_interval = .2
        server._t_write = server.clock()
        before = len(server.dev.lines)
        assert link.remote("left") == ["AT+TR12"]
        assert wait_for(lambda: link.snapshot()["steer"] == -12, 2.)
        assert link.snapshot().get("pending_steer") is None
        assert "T=R14 " not in link.snapshot()["last_reply"]
        assert server.snapshot()["vehicle"]["steer"] == -12
        if not interval:
            assert server.dev.lines[before:] == ["AT+TR12"]
            return
        assert call(web.port, "POST", "/api/remote", {"action": "center"})[0] == 200
        assert wait_for(lambda: link.snapshot()["steer"] == 0)
        server.remote("takeover")
        assert wait_for(lambda: link.snapshot()["human_takeover"])
        server.remote("takeover")
        assert wait_for(lambda: link.snapshot()["can_control"] and not link.snapshot()["human_takeover"])
    finally:
        link.close()


def test_web_page_state_and_buttons(server, web):
    code, page = call(web.port, "GET", "/")
    assert code == 200 and "车载服务端".encode() in page and b"XMLHttpRequest" in page
    assert (b"allowUpper" in page and "取消刹车".encode() in page
            and "如需客户端控制".encode() in page)
    assert b'id="takeover"' in page and b"act('takeover')" in page
    assert b"act('estop')" not in page and "急 停".encode() not in page
    code, data = call(web.port, "GET", "/api/state")
    state = json.loads(data)
    assert code == 200 and state["serial"]["connected"] and state["control"] == "network"
    assert state["throttle_min"] == 170 and state["vehicle"]["carla"] is None
    assert state.get('drive_throttle_min') == 120
    count = len(server.dev.lines)
    code, data = call(web.port, "POST", "/api/remote", {"action": "takeover"})
    assert code == 200 and json.loads(data)["sent"] == []
    assert len(server.dev.lines) == count
    server.remote("handback")
    code, data = call(web.port, "POST", "/api/remote", {"action": "left"})
    assert code == 200 and json.loads(data)["sent"] == ["AT+TL2"]
    assert json.loads(call(web.port, "GET", "/api/state")[1])["control"] == "local"
    code, data = call(web.port, "POST", "/api/send", {"text": "y100"})
    assert code == 400 and "下限" in json.loads(data)["error"]
    code, _ = call(web.port, "POST", "/api/remote", {"action": "fly"})
    assert code == 400
    code, _ = call(web.port, "GET", "/static/../core.py")
    assert code == 404


def test_diagnostics_preserve_heartbeats_and_separate_sensor_data(server, web):
    from vserver import __version__

    server.handle_line("AT+Y100", "test")
    server._serial_line("2498BrakPressure")
    server._serial_line("152SteeringWheel")
    before = (server.peer_seen, server.web_seen, server.event_seq, list(server.dev.lines))
    code, data = call(web.port, "GET", "/api/remote/state")
    assert code == 200 and json.loads(data)["state"]["vehicle"]["steer"] == 0
    for _ in range(2):
        code, data = call(web.port, "GET", "/api/diagnostics")
        diag = json.loads(data)
        assert code == 200 and diag["version"] == __version__
        assert abs(diag["unix_ms"] - time.time() * 1000) < 3000
        assert diag["session"].startswith("vserver_")
        assert diag["raw"]["brake_pressure"]["value"] == 2498
        assert diag["raw"]["steering_wheel"]["value"] == 152
        assert diag["raw"]["steering_wheel"]["age_s"] >= 0
        assert diag["commands"][-1]["kind"] == "REJ"
        assert "下限" in diag["commands"][-1]["detail"]
        assert diag["vehicle"]["throttle"] is None
        assert diag["vehicle"]["brake"] is None
        assert not diag["human_takeover"] and diag["serial"]["connected"]
    assert before == (server.peer_seen, server.web_seen, server.event_seq, list(server.dev.lines))
    server._serial_line("151SteeringWheel")
    code, data = call(web.port, "GET", "/api/diagnostics?since=" + str(diag["event_seq"]))
    delta = json.loads(data)
    assert [e["detail"] for e in delta["events"]] == ["151SteeringWheel"]
    assert delta["raw"]["brake_pressure"]["value"] == 2498
    server._serial_state(False, "测试断开")
    assert json.loads(call(web.port, "GET", "/api/diagnostics")[1])["raw"] == {}


def test_diagnostic_page_and_history_survive_heartbeat_traffic(server, web, monkeypatch):
    code, page = call(web.port, "GET", "/static/diagnostics.html")
    assert code == 200 and b"/api/diagnostics" in page and b"/api/state" not in page
    assert b"/static/diagnostics.html" in call(web.port, "GET", "/")[1]
    now = server.clock()
    monkeypatch.setattr(server, "clock", lambda: now)
    server._serial_line("2491BrakePressure")
    server.handle_line("AT+Y100", "test")
    for _ in range(401):
        server.event("RX", "test", "AT+STA", "状态查询")
    now += 5
    server._serial_line("152SteeringWheel")
    diag = json.loads(call(web.port, "GET", "/api/diagnostics")[1])
    assert diag["commands"][-1] == diag["last_rejection"]
    assert diag["last_rejection"]["command"] == "AT+Y100"
    assert diag["events_truncated"] and len(diag["events"]) == 200
    assert diag["raw"]["brake_pressure"]["age_s"] == 5
    assert diag["raw"]["steering_wheel"]["age_s"] == 0


def test_diagnostics_api_receives_client_file(server, web, tmp_path):
    from pathlib import Path

    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    conn.request("POST", "/api/diagnostics/upload?filename=vehicle-test.log", b"frame=12 throttle=170\n",
                 {"Content-Type": "application/octet-stream"})
    response = conn.getresponse()
    result = json.loads(response.read())
    conn.close()

    assert response.status == 200 and result["bytes"] == len(b"frame=12 throttle=170\n")
    saved = Path(tmp_path, "文件传输", "接收", result["filename"])
    assert saved.read_bytes() == b"frame=12 throttle=170\n"
    assert any(event["kind"] == "INFO" and event["source"] == "诊断上传" for event in server.events)

    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    conn.request("POST", "/api/diagnostics/upload?filename=vehicle.exe", b"MZ", {
        "Content-Type": "application/octet-stream"})
    response = conn.getresponse()
    assert response.status == 415
    conn.close()


def test_diagnostics_log_download_has_csv_attachment(server, web):
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    conn.request("GET", "/api/log")
    response = conn.getresponse()
    data = response.read().decode("utf-8-sig")
    assert response.status == 200
    assert response.getheader("Content-Disposition", "").endswith(".csv\"")
    assert "projected_gear" in data.splitlines()[0]
    conn.close()


def test_folder_upload_does_not_write_vehicle_serial(tmp_path, server, web):
    from ruralav.vehicle.transport import ServerControlApi

    target = tmp_path / "文件传输" / "接收"
    source = tmp_path / "folder"
    source.mkdir()
    (source / "data.bin").write_bytes(b"calibration")
    before = list(server.dev.lines)
    client = ServerControlApi({"host": "127.0.0.1", "control_api_port": web.port})

    client.upload_path(source)

    assert (target / "folder" / "data.bin").read_bytes() == b"calibration"
    assert server.dev.lines == before


def test_web_settings_are_saved_to_config_ini_keeping_comments(server, web, tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("; 注释\n[safety]\nwatchdog_s = 2.0   ; 看门狗\n", encoding="utf-8")
    code, _ = call(web.port, "POST", "/api/settings", {"watchdog_s": "3", "enforce": False,
                                                            "allow_upper_machine": False})
    assert code == 200 and server.watchdog_s == 3. and not server.enforce and not server.upper_enabled
    text = ini.read_text(encoding="utf-8-sig")
    assert "; 注释" in text and "watchdog_s = 3.0   ; 看门狗" in text and "enforce = false" in text
    assert "allow_upper_machine = false" in text


# ---------------------------------------------------------------- 配置
def test_config_reads_gbk_ini_and_falls_back_to_jinnrun(tmp_path, monkeypatch):
    legacy = tmp_path / "jinnrun.ini"
    legacy.write_bytes("[mob]\nCBR=9600\nCOM=COM7      \nCAM=摄像头\n".encode("gbk"))
    monkeypatch.setattr(settings, "JINNRUN", legacy)
    monkeypatch.setattr(settings, "read_jinnrun", lambda path=legacy: settings.read_jinnrun.__wrapped__(path)
                        if hasattr(settings.read_jinnrun, "__wrapped__") else _read(path))
    ini = tmp_path / "config.ini"
    ini.write_bytes("[serial]\nport = auto  ; 自动\nbaud = auto\n[safety]\nwatchdog_s = 1.8 ; 中文注释\n".encode("gbk"))
    cfg = settings.load(str(ini))
    assert (cfg["serial"]["port"], cfg["serial"]["baud"], cfg["safety"]["watchdog_s"]) == ("COM7", 9600, 1.8)
    bad = tmp_path / "bad.ini"
    bad.write_text("[safety]\nwatchdog_s = abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="watchdog_s"):
        settings.load(str(bad))


_original_read_jinnrun = settings.read_jinnrun


def _read(path):
    return _original_read_jinnrun(path)


def test_shipped_config_and_real_jinnrun():
    cfg = settings.load()
    assert cfg["network"]["tcp_port"] == 8002 and cfg["network"]["udp_port"] == 8002
    assert cfg["serial"]["port"] == "COM3" and cfg["serial"]["baud"] == 115200
    assert cfg["network"]["allow_upper_machine"] is True


@pytest.mark.parametrize('transport', ['tcp', 'udp'])
@pytest.mark.parametrize('stop', ['AT+B1', 'AT+B200'])
def test_network_stop_passes_a_blocked_state_query(server, net, transport, stop):
    reading, release = threading.Event(), threading.Event()

    def slow_state():
        reading.set()
        release.wait(3.)
        return 'STA G=D V=3.0'

    server.dev.status_line = slow_state
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM if transport == 'tcp' else socket.SOCK_DGRAM)
    with sock:
        sock.settimeout(2.)
        sock.connect(('127.0.0.1', net.tcp_port if transport == 'tcp' else net.udp_port))
        try:
            sock.sendall(b'AT+STA\r')
            assert reading.wait(1.)
            start = len(server.dev.lines)
            sock.sendall(('AT+Y254\r' + stop + '\r').encode())
            assert wait_for(lambda: stop in server.dev.lines[start:], .4)
            assert not release.is_set()
        finally:
            release.set()
        assert sock.recv(2048).startswith(b'STA ')


def test_query_worker_keeps_order_and_replies_only_to_requester(server):
    reading, release = threading.Event(), threading.Event()
    first, second = [], []
    values = iter(('STA G=D V=2', 'STA G=D V=1'))

    def state():
        reading.set()
        release.wait(2.)
        return next(values)

    server.dev.status_line = state
    try:
        server.handle_line('AT+STA', 'first', first.append, defer_status=True)
        assert reading.wait(1.)
        server.handle_line('AT+STA', 'second', second.append, defer_status=True)
    finally:
        release.set()
    assert wait_for(lambda: second)
    assert first == ['STA G=D V=2'] and second == ['STA G=D V=1']


def test_stale_feedback_does_not_replay_heartbeats(server):
    reading, release = threading.Event(), threading.Event()
    queries, replies = [], []
    stamp = [server.clock()]
    server.clock = lambda: stamp[0]

    def state():
        queries.append(1)
        reading.set()
        release.wait(2.)
        return 'STA G=D V=3'

    server.dev.status_line = state
    try:
        server.handle_line('AT+STA', 'slow', replies.append, defer_status=True)
        assert reading.wait(1.)
        for _ in range(15):
            server.handle_line('AT+STA', 'slow', replies.append, defer_status=True)
        assert len(server._queries) == 4
        stamp[0] += 1.8
    finally:
        release.set()
    assert wait_for(lambda: not server._queries)
    assert queries == [1] and not replies
    assert server.peer_seen == stamp[0] - 1.8
    server.handle_line('AT+STA', 'new', replies.append, defer_status=True)
    assert wait_for(lambda: replies == ['STA G=D V=3'])
