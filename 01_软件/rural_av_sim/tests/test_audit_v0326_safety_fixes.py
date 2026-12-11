"""v0.32.6 代码审核（2026-12-04）车辆安全类修复的回归测试：R1-1、R1-3、R2-2、R2-5、R7-1。"""
import math
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from ruralav.config import ConfigError, load_config
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.types import VehicleTurn
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import VehicleController
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.mapping import steer_units
from ruralav.vehicle.transport import HttpRelayTransport


# ------------------------------------------------------------------ R1-1 急停锁定期间的人工指令
@pytest.mark.parametrize("text", ["D249", "R249", "C200", "Y200", "X0", "!Y100", "FOO1"])
def test_manual_commands_that_could_move_the_car_are_refused_while_the_emergency_stop_is_latched(text):
    controller = VehicleController(load_config()["vehicle"])
    controller.emergency_stop(0.)
    with pytest.raises(RuntimeError, match="急停锁定"):
        controller.send_manual(protocol.raw(text))
    assert not controller._manual


@pytest.mark.parametrize("text", ["B1", "STA", "X200", "B250", "Y254", "B249", "TL3", "TM"])
def test_stopping_commands_are_still_accepted_while_latched(text):
    controller = VehicleController(load_config()["vehicle"])
    controller.emergency_stop(0.)
    controller.send_manual(protocol.raw(text))


def test_manual_driving_works_again_once_the_latch_is_released():
    controller = VehicleController(load_config()["vehicle"])
    controller.emergency_stop(0.)
    controller.reset_emergency()
    controller.send_manual(protocol.raw("D249"))
    assert [c.text for c in controller._manual] == ["AT+D249"]


# ------------------------------------------------------------------ R1-3 松油门只能是 254
@pytest.mark.parametrize("value", [220, 253])
def test_a_released_throttle_below_254_is_rejected(value):
    with pytest.raises(ConfigError, match="released"):
        load_config(overrides={"vehicle": {"throttle": {"released": value}}})
    options = load_config()["vehicle"]
    options["throttle"]["released"] = value
    with pytest.raises(ValueError, match="released"):
        VehicleController(options)


# ------------------------------------------------------------------ R2-2 中继答复的上限与总时限
def _fake_relay(reply):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    stop = threading.Event()

    def serve():
        server.settimeout(.2)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except OSError:
                continue
            with conn:
                try:
                    conn.recv(4096)
                    reply(conn, stop)
                except OSError:
                    pass

    threading.Thread(target=serve, daemon=True).start()
    return server, stop


def _relay(port, timeout=.3):
    return HttpRelayTransport({"host": "127.0.0.1", "port": port, "auto_id": 255, "timeout_s": timeout})


def test_a_huge_content_length_is_a_failed_send_not_an_exception():
    def reply(conn, stop):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999\r\n\r\nOK")
    server, stop = _fake_relay(reply)
    try:
        result = _relay(server.getsockname()[1]).send(protocol.STATUS)
        assert not result.ok and "上限" in result.error
    finally:
        stop.set()
        server.close()


def test_a_reply_dripped_byte_by_byte_is_cut_off_at_the_total_time_limit():
    def reply(conn, stop):
        conn.sendall(b"HTTP/1.0 200 OK\r\n\r\n")
        while not stop.is_set():
            conn.sendall(b"x")
            time.sleep(.05)
    server, stop = _fake_relay(reply)
    try:
        transport = _relay(server.getsockname()[1], timeout=.3)
        start = time.monotonic()
        result = transport.send(protocol.STATUS)
        assert not result.ok and "时限" in result.error
        assert time.monotonic() - start < 1.5
        start = time.monotonic()
        assert transport.read_reply() == ""
        assert time.monotonic() - start < 1.5
    finally:
        stop.set()
        server.close()


def test_a_normal_relay_reply_still_reads():
    def reply(conn, stop):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nOK 1")
    server, stop = _fake_relay(reply)
    try:
        result = _relay(server.getsockname()[1]).send(protocol.STATUS)
        assert result.ok
    finally:
        stop.set()
        server.close()


# ------------------------------------------------------------------ R2-5 暂停时立即刹车等待
def test_hold_switches_the_vehicle_target_to_brake_and_wait_at_once(tmp_path):
    link = VehicleLink(load_config(), log_dir=tmp_path)
    try:
        link.hold("播放暂停")
        assert link.target.mode == "hold" and link.target.reason == "播放暂停"
        assert link.controller._target.mode == "hold"
    finally:
        link.close()


# ------------------------------------------------------------------ R7-1 换向暂停帧把滤波目标交给车辆
def _gate(filtered):
    return SimpleNamespace(filtered_target=filtered, straight_exit=1.5, straight_enter=3.)


def test_the_changeover_target_is_handed_over_once_the_filter_target_has_crossed():
    target = CorridorSteeringEstimator._changeover_target
    assert target(_gate(-4.), -20.) == -4.          # 已到新方向一侧
    assert target(_gate(1.), -20.) == 1.            # 回正附近
    assert math.isnan(target(_gate(12.), -20.))     # 仍在旧方向上：照旧保持
    assert math.isnan(target(_gate(None), -20.))


def _turn(**kw):
    return SimpleNamespace(steering_wheel_turn=VehicleTurn(steering_ratio=15., **kw))


def test_the_vehicle_follows_the_changeover_target_only_with_the_filtered_angle():
    options = load_config()["vehicle"]
    units = steer_units(_turn(vehicle_target_deg=-30.), options, 15.)
    assert units is not None and units < 0
    assert steer_units(_turn(), options, 15.) is None
    options["steering"]["angle"] = "shown"
    assert steer_units(_turn(vehicle_target_deg=-30.), options, 15.) is None
