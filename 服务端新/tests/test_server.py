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
        pass


PARK = ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"]


def make_cfg(tmp_path, **safety):
    cfg = settings.load(str(tmp_path / "none.ini"))
    cfg["log"]["dir"] = str(tmp_path)
    cfg["safety"].update(safety)
    return cfg


def wait_for(cond, timeout=5.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(.01)
    return False


@pytest.fixture
def server(tmp_path):
    dev = RecordingDevice()
    cfg = make_cfg(tmp_path)
    link = SerialLink("COM9", 115200, opener=lambda p, b: dev)
    core = VehicleServer(cfg, serial=link)
    core.start()
    assert wait_for(lambda: dev.lines[-4:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"])   # 连上先停车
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
    assert rules.parse("TM", lenient=True) is rules.CENTER
    for bad, why in (("AT+C120", "起步"), ("AT+Y300", "0–254"), ("AT+TL31", "0–30"), ("AT+B7", "B249"),
                     ("TL5", "AT+"), ("AT+FOO", "不是协议")):
        with pytest.raises(ValueError, match=why):
            rules.parse(bad)


def test_split_lines_handles_cr_lf_crlf_and_partial():
    lines, rest = rules.split_lines(b"AT+TM\rAT+STA\r\nAT+TL2\nAT+Y2")
    assert lines == ["AT+TM", "AT+STA", "AT+TL2"] and rest == b"AT+Y2"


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
    server.handle_line("AT+Y100", "test", replies.append)
    assert len(replies) == 2 and "空挡下起步" in replies[0] and "下限" in replies[1]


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


def test_remote_buttons_accumulate_and_clamp(server):
    for _ in range(3):
        server.remote("left")
    for _ in range(12):
        server.remote("faster")
    settle(server)
    steer = [x for x in server.dev.lines if x.startswith("AT+TL")]
    assert steer[:3] == ["AT+TL2", "AT+TL4", "AT+TL6"]
    assert server.throttle == server.throttle_min
    assert server.remote("drive") == ["AT+D249"] and server.remote("reverse") == ["AT+B249", "AT+R249"]
    settle(server)
    assert server.gear == "R"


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
        assert dev.lines[n:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"]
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
        assert wait_for(lambda: core.serial.connected and dev.lines[-4:] == ["AT+Y254", "AT+X200", "AT+TM", "AT+B249"])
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


def test_sim_device_reports_state():
    dev = SimDevice()
    for text in ("AT+D249", "AT+C200", "AT+TL4", "AT+STA"):
        dev.write(text.encode() + b"\r")
    assert dev.read(200).startswith(b"STA G=D Y=200 X=0 T=L4")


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
    assert got == ["AT+Y254", "AT+X200", "AT+D249", "AT+TM", "AT+C200", "AT+TL3", "AT+B1"]
    assert not [e for e in server.events if e["kind"] == "REJ"]


def test_full_vehicle_link_drives_through_the_server_without_violations(server, net):
    """上位机的 VehicleLink（自动输出状态机）经 TCP 连本服务端：起步序列全部放行，链路判为在线。"""
    from ruralav.config import load_config
    from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
    from ruralav.vehicle.link import VehicleLink
    cfg = load_config()
    cfg["vehicle"]["transport"].update(kind="tcp", host="127.0.0.1", port=net.tcp_port, dry_run=False)
    cfg["vehicle"]["log"]["enabled"] = False
    link = VehicleLink(cfg)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online", 5.)
        link.set_auto(True)
        turn = VehicleTurn(valid=True, angle_deg=30., measurement_kind="suggested", steering_ratio=15.)
        for i in range(80):
            link.update(FrameResult(i, i / 20., RoadGeometry(), SteeringOutput(), advisory=Advisory("CRUISE"),
                                    steering_wheel_turn=turn, prediction=PredictionOutput(raw_speed_mps=5.)))
            time.sleep(.05)
        assert wait_for(lambda: link.snapshot()["motion"] == "rolling", 5.)
        assert server.motion == "rolling" and server.gear == "D"
        assert not [e for e in server.events if e["kind"] == "REJ"], [e for e in server.events if e["kind"] == "REJ"]
        link.remote("brake")                                       # 上位机自己的遥控器也能走通
        assert wait_for(lambda: server.brake == 200, 3.)
    finally:
        link.close(3.)
    assert server.gear == "N"                                      # 上位机断开前停车挂空挡


# ---------------------------------------------------------------- 网页接口
@pytest.fixture
def web(server, net, tmp_path):
    cfg = dict(server.cfg)
    cfg["_path"] = str(tmp_path / "config.ini")
    api = Api(server, cfg, net)
    w = WebServer(api, "127.0.0.1", 0)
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


def test_web_page_state_and_buttons(server, web):
    code, page = call(web.port, "GET", "/")
    assert code == 200 and "车载服务端".encode() in page and b"XMLHttpRequest" in page
    code, data = call(web.port, "GET", "/api/state")
    state = json.loads(data)
    assert code == 200 and state["serial"]["connected"] and state["control"] == "network"
    code, data = call(web.port, "POST", "/api/remote", {"action": "left"})
    assert code == 200 and json.loads(data)["sent"] == ["AT+TL2"]
    assert json.loads(call(web.port, "GET", "/api/state")[1])["control"] == "local"
    code, data = call(web.port, "POST", "/api/send", {"text": "y100"})
    assert code == 400 and "下限" in json.loads(data)["error"]
    code, _ = call(web.port, "POST", "/api/remote", {"action": "fly"})
    assert code == 400
    code, _ = call(web.port, "GET", "/static/../core.py")
    assert code == 404


def test_web_settings_are_saved_to_config_ini_keeping_comments(server, web, tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("; 注释\n[safety]\nwatchdog_s = 2.0   ; 看门狗\n", encoding="utf-8")
    code, _ = call(web.port, "POST", "/api/settings", {"watchdog_s": "3", "enforce": False})
    assert code == 200 and server.watchdog_s == 3. and not server.enforce
    text = ini.read_text(encoding="utf-8-sig")
    assert "; 注释" in text and "watchdog_s = 3.0   ; 看门狗" in text and "enforce = false" in text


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
    assert cfg["serial"]["port"] == "COM5" and cfg["serial"]["baud"] == 115200     # 来自旧 jinnrun.ini
