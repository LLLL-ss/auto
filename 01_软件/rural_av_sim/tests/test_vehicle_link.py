"""Transports, the frame-to-target mapping and the background link.

FakeRelay reproduces what yunweb.exe was observed to do on its socket port: a vehicle registers with
"AutoID:<id>" and gets "Connected"; GET /AutoID:<id>/at<CMD> forwards "AT+<CMD>\\r\\n" to that vehicle and
answers "OK\\r\\n", or GBK "未连接" when no such vehicle is registered; GET .../atreturn returns and clears
what the vehicle sent back; the HTTP response carries Content-Length and the server leaves the socket open.
"""
import csv
import math
import re
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from ruralav.config import load_config
from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.mapping import steer_units, target_from_result
from ruralav.vehicle.transport import (DryRunTransport, HttpRelayTransport, SendResult, TcpTransport, UdpTransport,
                                       create_transport, describe_link)
from tools import sim_vehicle


def test_live_throttle_floor_reaches_auto_remote_and_typed_controls():
    link = VehicleLink(load_config(), DryRunTransport())
    link.connection = 'dry_run'
    saved = []
    values = dict(floor=187, cruise=187, slow=197)
    link.configure_throttle(values, saved.append)
    assert saved == [{'throttle': values}]
    assert link.controller.floor == 187 and link.controller.throttle_for == dict(cruise=187, slow=197)
    for typed in ('Y180', 'AT+Y186', '!Y150'):
        with pytest.raises(ValueError):
            link.send_manual(typed)
    assert link.remote('faster') == ['AT+Y190']
    assert link.remote('faster') == ['AT+Y187']
    assert link.remote('faster') == []
    assert link.remote('release') == ['AT+Y254']
    with pytest.raises(RuntimeError):
        link.configure_throttle(values, saved.append)
    assert len(saved) == 1


def test_park_complete_unlocks_settings_and_traffic_polling_does_not_lock_them():
    from ruralav.vehicle.controller import DriveTarget
    link = VehicleLink(load_config(), DryRunTransport(), clock=lambda: 0.)
    link.connection = 'dry_run'
    c = link.controller
    assert link.snapshot()['can_adjust_throttle']
    link.set_auto(True)
    for i in range(80):
        t = i / 20
        c.set_target(DriveTarget('cruise', 0., '正常'), t)
        if c.poll(t):
            c.sent(t)
    assert c.motion == 'rolling' and not link.snapshot()['can_adjust_throttle']
    c.disengage(4.)
    assert not link.snapshot()['can_adjust_throttle']
    for i in range(80, 140):
        if cmd := c.poll(i / 20):
            if cmd.kind == 'status' and c.gear == 'N':
                assert link.snapshot()['can_adjust_throttle']
            c.sent(i / 20)
    assert c.gear == 'N' and link.snapshot()['can_adjust_throttle']


def test_live_control_uses_operator_floor_without_loosening_raw_or_reverse_commands():
    cfg = load_config()
    cfg['vehicle']['live_camera'] = True
    cfg['vehicle']['throttle']['active_min'] = 120
    link = VehicleLink(cfg, DryRunTransport())
    link.connection = 'dry_run'
    assert link.controller.active_min == 120 and link.controller.floor == 170
    link.configure_throttle(dict(floor=120, cruise=120, slow=130), lambda _: None)
    with pytest.raises(ValueError):
        link.configure_throttle(dict(floor=119, cruise=120, slow=130), lambda _: None)
    for text in ('Y120', '!Y120'):
        with pytest.raises(ValueError, match='下限 170'):
            link.send_manual(text)
    link.send_manual('Y180')
    link.remote('reverse')
    assert link.remote('faster') == ['AT+Y170']
    assert link.remote('faster') == []


def test_throttle_rejects_invalid_changes_without_persisting_or_touching_the_controller():
    link = VehicleLink(load_config(), DryRunTransport())
    link.connection = 'dry_run'
    before = link.options['throttle'].copy()
    saved = []
    values = dict(floor=187, cruise=187, slow=197)
    for invalid in [dict(floor=169), dict(floor=201), dict(floor=True), dict(cruise=186),
                    dict(slow=185), dict(slow=254), dict(active_min=141), dict(floor=180.)]:
        with pytest.raises(ValueError):
            link.configure_throttle({**values, **invalid}, saved.append)
    def failed_write(_):
        raise OSError('disk full')
    with pytest.raises(OSError):
        link.configure_throttle(values, failed_write)
    link.set_auto(True)
    with pytest.raises(RuntimeError):
        link.configure_throttle(values, saved.append)
    link.emergency_stop()
    with pytest.raises(RuntimeError):
        link.configure_throttle(values, saved.append)
    assert not saved and link.options['throttle'] == before and link.controller.floor == before['floor']
    assert link.controller.estop_latched


def free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(condition, timeout=5.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(.01)
    return False


class FakeRelay:
    def __init__(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(8)
        self.server.settimeout(.2)
        self.port = self.server.getsockname()[1]
        self.vehicles, self.returns, self.requests = {}, {}, []
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                client, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client):
        client.settimeout(.2)
        vehicle_id = None
        try:
            while not self.stop.is_set():
                try:
                    data = client.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    return
                if data.startswith(b"GET /"):
                    path = data.split(b" ", 2)[1].decode("ascii")
                    self.requests.append(path)
                    match = re.fullmatch(r"/AutoID:(\w+)/at(.*)", path)
                    body = "未连接".encode("gbk")
                    with self.lock:
                        if match and match.group(1) in self.vehicles:
                            if match.group(2) == "return":
                                body = self.returns.pop(match.group(1), b"")
                            else:
                                self.vehicles[match.group(1)].sendall(b"AT+" + match.group(2).encode("ascii") + b"\r\n")
                                body = b"OK\r\n"
                    client.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n"
                                   b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                elif data.startswith(b"AutoID:"):
                    vehicle_id = data[7:].decode("ascii").strip()
                    with self.lock:
                        self.vehicles[vehicle_id] = client
                    client.sendall(b"Connected\r\n")
                elif vehicle_id is not None:
                    with self.lock:
                        self.returns[vehicle_id] = self.returns.get(vehicle_id, b"") + data
        except OSError:
            pass
        finally:
            with self.lock:
                if vehicle_id is not None and self.vehicles.get(vehicle_id) is client:
                    del self.vehicles[vehicle_id]
            client.close()

    def close(self):
        self.stop.set()
        self.server.close()
        self.thread.join(timeout=2)


@pytest.fixture
def relay():
    server = FakeRelay()
    yield server
    server.close()


@pytest.fixture
def station():
    current = sim_vehicle.Station(quiet=True)
    current.said = []                       # what the simulated vehicle reports, e.g. that it is listening
    current.say = current.said.append
    threads = []
    current.start = lambda fn, *args: threads.append(threading.Thread(target=fn, args=(current, *args), daemon=True)) \
        or threads[-1].start()
    yield current
    current.stop.set()
    for thread in threads:
        thread.join(timeout=3)


def frame(idx, t, state="CRUISE", angle=0., kind="suggested", valid=True, ratio=15., kmh=None, filtered=float("nan")):
    """kmh: the recorded car's speed as read from the picture; None = it could not be read.
    filtered: the suggestion's filter target (before the display's rate limits); NaN = the source has none."""
    turn = VehicleTurn(valid=valid, angle_deg=angle, measurement_kind=kind, steering_ratio=ratio,
                       filter_target_deg=filtered)
    prediction = (PredictionOutput() if kmh is None else
                  PredictionOutput(raw_speed_mps=kmh / 3.6, speed_source="osd_csv_causal"))
    return FrameResult(idx, t, RoadGeometry(), SteeringOutput(), advisory=Advisory(state), steering_wheel_turn=turn,
                       prediction=prediction)


# ---------------------------------------------------------------------------- mapping
def test_steering_units_use_the_front_wheel_angle_left_positive():
    vehicle = load_config()["vehicle"]
    assert steer_units(frame(0, 0., angle=45.), vehicle, 15.) == pytest.approx(3.)
    assert steer_units(frame(0, 0., angle=-30.), vehicle, 15.) == pytest.approx(-2.)
    assert steer_units(frame(0, 0., angle=30., ratio=float("nan")), vehicle, 10.) == pytest.approx(3.)
    vehicle["steering"]["units_per_front_wheel_deg"] = 2.
    vehicle["steering"]["invert"] = True
    assert steer_units(frame(0, 0., angle=45.), vehicle, 15.) == pytest.approx(-6.)


def test_the_vehicle_follows_the_filter_target_ahead_of_the_shown_angle():
    """v0.32.6, angle: filtered. In a bend the shown angle is held back by the display's rate limit (45 deg/s); the
    vehicle takes the filter target before it. Without a filter target (sensor, kinematic) it takes the shown angle;
    angle: shown is v0.32.5. Validity and the source check are the same either way."""
    vehicle = load_config()["vehicle"]
    assert steer_units(frame(0, 0., angle=15., filtered=45.), vehicle, 15.) == pytest.approx(3.)
    assert steer_units(frame(0, 0., angle=15.), vehicle, 15.) == pytest.approx(1.)
    assert steer_units(frame(0, 0., angle=15., filtered=45., valid=False), vehicle, 15.) is None
    assert steer_units(frame(0, 0., angle=15., filtered=45., kind="measured"), vehicle, 15.) is None
    assert target_from_result(frame(0, 0., angle=15., filtered=-30.), vehicle, 15.).steer_units == pytest.approx(-2.)
    vehicle["steering"]["angle"] = "shown"
    assert steer_units(frame(0, 0., angle=15., filtered=45.), vehicle, 15.) == pytest.approx(1.)


def test_only_road_suggestions_steer_the_vehicle_by_default():
    vehicle = load_config()["vehicle"]
    assert steer_units(frame(0, 0., angle=45., kind="measured"), vehicle, 15.) is None
    assert steer_units(frame(0, 0., angle=45., kind="estimated"), vehicle, 15.) is None
    assert steer_units(frame(0, 0., angle=45., valid=False), vehicle, 15.) is None
    assert steer_units(frame(0, 0., angle=float("nan")), vehicle, 15.) is None
    legacy = FrameResult(0, 0., RoadGeometry(), SteeringOutput())
    assert steer_units(legacy, vehicle, 15.) is None
    vehicle["steering"]["accept"] = ["suggested", "measured"]
    assert steer_units(frame(0, 0., angle=45., kind="measured"), vehicle, 15.) == pytest.approx(3.)


def test_advisory_states_map_to_drive_modes_and_unknown_states_brake():
    vehicle = load_config()["vehicle"]
    modes = {state: target_from_result(frame(0, 0., state), vehicle, 15.).mode
             for state in ("CRUISE", "SLOW", "PASS", "LOST", "WAIT", "STOP")}
    # "可绕行" tells the driver to check behind and steer round the obstacle: neither is in the steering
    # suggestion, so automatic output brakes and waits.
    assert modes == {"CRUISE": "cruise", "SLOW": "slow", "PASS": "hold", "LOST": "hold", "WAIT": "hold",
                     "STOP": "estop"}
    target = target_from_result(frame(0, 0., "SOMETHING_NEW"), vehicle, 15.)
    assert target.mode == "hold"
    assert target_from_result(frame(0, 0., "WAIT"), vehicle, 15.).reason == "停车等待"


def test_lost_road_evidence_brakes_instead_of_coasting_with_no_steering_target():
    vehicle = load_config()["vehicle"]
    target = target_from_result(frame(1889, 420.203, "LOST", valid=False, kmh=10.), vehicle, 15.)

    assert target.mode == "hold"
    assert target.steer_units is None
    assert target.reason == "道路依据不足"


def carla_config():
    return load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')


def test_carla_fast_polls_allow_render_stall_but_still_detect_outage(tmp_path):
    now = 0.
    link = VehicleLink(carla_config(), Recorder(), log_dir=tmp_path, clock=lambda: now)
    reply = 'STA G=D Y=182 X=0 T=M V=30 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=8 VTL=14'
    link._consume_reply(reply, visible=True)
    link.set_auto(True)
    for now in (.3, .5, .74, .95, 1.17):
        link._consume_reply('', visible=False, query_completed=True)
    now = 1.4
    link._consume_reply(reply, visible=True)
    assert link.snapshot()['engaged']
    for now in (1.7, 1.9, 2.1, 3.1):
        link._consume_reply('', visible=False, query_completed=True)
    assert link.connection == 'lost' and not link.snapshot()['engaged']
    link.close()


def fresh_camera_frame(*args, **kwargs):
    result = frame(*args, **kwargs)
    result.lane_capture_time = time.monotonic()
    from dataclasses import replace
    result.steering_wheel_turn = replace(result.steering_wheel_turn, source='steering_wheel_corridor')
    return result


def test_carla_route_steering_cannot_override_lost_road_evidence(tmp_path):
    link = VehicleLink(carla_config(), Recorder(), log_dir=tmp_path)
    link.connection = "online"
    link._consume_reply("STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET "
                        "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8", visible=True)
    link.set_auto(True)
    link.update(frame(0, 0., "LOST", valid=False), live=True)

    state = link.snapshot()
    assert state["mode"] == "hold"
    assert state["reason"] == "道路依据不足"
    assert state["steer_target"] is None
    assert state["steer_missing"] is False
    link.update(fresh_camera_frame(1, .05, 'SLOW', angle=45.), live=True)
    assert link.snapshot()['mode'] == 'slow'
    assert link.snapshot()['steer_target'] == pytest.approx(3. * link.options['steering']['units_per_front_wheel_deg'])
    assert link.snapshot()['steer_wheel_deg'] == 45.
    link.update(frame(2, .1, 'CRUISE', valid=False), live=True)
    assert link.snapshot()['mode'] == 'hold' and link.snapshot()['steer_target'] is None
    link.close()


def test_carla_route_in_reply_cannot_activate_navigation_in_regular_profile():
    link = VehicleLink(fast_config(), Recorder())
    link._consume_reply('STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET '
                        'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8', visible=True)
    link.update(frame(0, 0., 'LOST', valid=False))
    assert link.snapshot()['mode'] == 'hold' and link.snapshot()['steer_target'] is None


def test_carla_reported_speed_cannot_authorize_start_without_camera_measurement(tmp_path):
    link = VehicleLink(carla_config(), Recorder(), log_dir=tmp_path)
    link._consume_reply('STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET '
                        'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=40', visible=True)
    link.set_auto(True)
    for idx, (source, state, expected) in enumerate([
            ('osd_csv_causal', 'CRUISE', 'hold'), ('live_operator', 'CRUISE', 'hold'),
            ('carla_telemetry', 'CRUISE', 'hold'), ('carla_telemetry', 'LOST', 'hold'),
            ('carla_telemetry', 'WAIT', 'hold'), ('carla_telemetry', 'STOP', 'estop')]):
        current = fresh_camera_frame(idx, idx * .05, state, kmh=0.)
        current.prediction.speed_source = source
        link.update(current)
        assert link.snapshot()['mode'] == expected
    link.close()


def test_carla_navigation_never_overrides_wait_or_stop_advisories(tmp_path):
    link = VehicleLink(carla_config(), Recorder(), log_dir=tmp_path)
    link.connection = "online"
    link._consume_reply("STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET "
                        "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8", visible=True)
    link.set_auto(True)
    link.update(frame(0, 0., "WAIT", valid=False), live=True)

    assert link.snapshot()["mode"] == "hold"
    assert link.snapshot()["steer_target"] is None
    link.update(frame(1, .05, 'STOP', valid=False), live=True)
    assert link.snapshot()['mode'] == 'estop'
    link.update(frame(2, .1, 'CRUISE', valid=False), live=False)
    assert link.snapshot()['mode'] == 'hold'
    link.close()


def test_speed_without_steering_scale_is_read_only_even_after_engaging(tmp_path):
    link = VehicleLink(carla_config(), Recorder(), log_dir=tmp_path)
    try:
        reply = 'STA G=D Y=182 X=0 T=M V=2.0 SER=SIM UPPER=1 CTRL=NET '
        reply += 'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME='
        link._consume_reply(reply + '10', visible=True)
        assert link._fresh_carla_status().speed_kmh == 2.
        with pytest.raises(RuntimeError, match='转向标尺'):
            link.set_auto(True)
        link._consume_reply(reply + '11 VTL=14', visible=True)
        link.set_auto(True)
        link.update(fresh_camera_frame(0, 0., kmh=2.))
        assert link.target.mode == 'cruise'
        link._consume_reply(reply + '12', visible=True)
        assert link.target.mode == 'hold'
        link.update(fresh_camera_frame(1, .1, kmh=2.))
        assert link.target.mode == 'hold'
        link._consume_reply(reply + '10 VTL=14', visible=True)
        assert link._fresh_carla_status() is None
    finally:
        link.close()


@pytest.mark.parametrize('active', [False, True])
def test_camera_deadline_includes_original_observation_and_never_suppresses_stop(tmp_path, active):
    from ruralav.types import RoadGuidanceOutput
    cfg = load_config()
    cfg['live']['active'] = active
    cfg['vehicle']['live_camera'] = not active
    link = VehicleLink(cfg, Recorder(), clock=lambda: 10., log_dir=tmp_path)
    try:
        link.connection = 'dry_run'
        link.set_auto(True)
        for idx, age in enumerate((.24, .31, math.nan, math.inf, -.1, .5)):
            result = fresh_camera_frame(idx, idx * .1, 'STOP' if idx == 5 else 'CRUISE', kmh=5.)
            result.lane_capture_time = 9.70
            result.road_guidance = RoadGuidanceOutput(valid=True, observation_age_s=age)
            link.update(result)
            if idx == 0:
                assert link.target.mode == 'cruise'
                assert link.target.valid_until == pytest.approx(10.06)
                assert link.controller._mode(10.07) == 'hold'
            else:
                assert link.target.mode == ('estop' if idx == 5 else 'hold')
    finally:
        link.close()


def test_route_camera_control_does_not_depend_on_a_map_path(tmp_path):
    now = [10.]
    link = VehicleLink(carla_config(), Recorder(), clock=lambda: now[0], log_dir=tmp_path)
    link.connection = "online"
    link._consume_reply("STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET "
                        "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8", visible=True)
    link.set_auto(True)
    current = fresh_camera_frame(0, 0., "CRUISE", angle=30., kmh=5.)
    current.lane_capture_time = now[0]
    link.update(current, live=True)
    assert link.snapshot()["mode"] == "cruise"
    assert link.snapshot()["steer_target"] is not None

    link.update(fresh_camera_frame(1, .05, "WAIT", kmh=5.), live=True)
    assert link.snapshot()["mode"] == "hold"
    now[0] += 2.6
    stale = fresh_camera_frame(2, .1, "CRUISE", angle=30., kmh=5.)
    stale.lane_capture_time = now[0]
    link.update(stale, live=True)
    assert link.snapshot()["mode"] == "hold"
    assert link.snapshot()["reply_age_s"] > 2.5
    link.close()


def test_fresh_carla_collision_latches_emergency_stop_once_and_stale_status_cannot_restart(tmp_path):
    transport = Recorder(reply=("STA G=D Y=182 X=0 T=R4 V=1.0 SER=SIM UPPER=1 CTRL=NET "
                               "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8"))
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["usable"])
        link.set_auto(True)
        for i in range(10):
            link.update(frame(i, i * .05, "CRUISE", angle=45.), live=True)
            time.sleep(.05)
        transport.reply = ("STA G=D Y=182 X=0 T=R4 V=1.0 SER=SIM UPPER=1 CTRL=NET "
                           "CARLA=1 NAV=0 LANE=1 HIT=1 BLOCK=collision VTL=14 FRAME=8")
        link.query_status()
        assert wait_for(lambda: link.snapshot()["collision_latched"])
        assert wait_for(lambda: "AT+B1" in transport.texts())
        assert link.snapshot()["last_reply"].endswith("HIT=1 BLOCK=collision VTL=14 FRAME=8")
        assert link.snapshot()["estop_latched"]
        count = transport.texts().count("AT+B1")
        for i in range(10, 20):
            link.update(frame(i, i * .05, "CRUISE", angle=45.), live=True)
            time.sleep(.05)
        assert transport.texts().count("AT+B1") == count
        assert link.snapshot()["estop_latched"] and not link.snapshot()["engaged"]
        assert "碰撞锁止" in link.snapshot()["note"]
        with pytest.raises(RuntimeError, match="碰撞锁止"):
            link.set_auto(True)

        # A collision counter only clears after CARLA restarts and reports a fresh zero.
        link.reset_emergency()
        assert link.snapshot()["estop_latched"] and link.snapshot()["collision_latched"]
        transport.reply = ("STA G=N Y=254 X=200 T=M V=0.0 SER=SIM UPPER=1 CTRL=NET "
                           "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 FRAME=8")
        link.query_status()
        assert wait_for(lambda: link.snapshot()["collision_hits"] == 0)
        link.reset_emergency()
        assert not link.snapshot()["estop_latched"] and not link.snapshot()["collision_latched"]
    finally:
        link.close()


def test_a_recorded_car_that_stands_still_is_not_followed_with_the_throttle_on():
    """The advice only says that nothing in the picture asks for a stop; at 0 km/h the recorded car has stopped."""
    from ruralav.vehicle.mapping import recorded_speed_kmh

    vehicle = load_config()["vehicle"]
    for state, advice in (("CRUISE", "正常"), ("SLOW", "减速")):
        target = target_from_result(frame(0, 0., state, angle=45., kmh=0.), vehicle, 15.)
        assert target.mode == "hold" and target.reason == f"画面车速为 0（行驶建议：{advice}）"
        assert target.steer_units == pytest.approx(3.)             # the suggestion itself is passed on unchanged
    # Braking modes stay what they are, with their own reason.
    assert target_from_result(frame(0, 0., 'LOST', kmh=0.), vehicle, 15.).reason == '道路依据不足'
    assert target_from_result(frame(0, 0., "WAIT", kmh=0.), vehicle, 15.) == \
        target_from_result(frame(0, 0., "WAIT", kmh=30.), vehicle, 15.)
    assert target_from_result(frame(0, 0., "STOP", kmh=0.), vehicle, 15.).mode == "estop"
    # The readout is in whole km/h: 1 km/h is moving. A speed that cannot be read is not a speed of 0.
    for kmh in (1., 3., 30., None, float("nan"), float("inf")):
        target = target_from_result(frame(0, 0., "CRUISE", angle=45., kmh=kmh), vehicle, 15.)
        assert target.mode == "cruise" and target.reason == "正常"
    assert recorded_speed_kmh(frame(0, 0., kmh=18.)) == pytest.approx(18.)
    assert math.isnan(recorded_speed_kmh(FrameResult(0, 0., RoadGeometry(), SteeringOutput())))   # a legacy result
    vehicle["hold_at_zero_speed"] = False                          # the behaviour before this rule
    assert target_from_result(frame(0, 0., "CRUISE", kmh=0.), vehicle, 15.).mode == "cruise"
    # A fresh CARLA telemetry zero is a measured standstill and may pass the
    # normal start handshake. Preserve the recording/operator zero-speed hold.
    vehicle["hold_at_zero_speed"] = True
    for mode_key in ("carla_navigation", "carla_local_lane"):
        vehicle[mode_key] = True
        result = frame(0, 0., "CRUISE", angle=45., kmh=0.)
        result.prediction = PredictionOutput(raw_speed_mps=0., speed_source="carla_telemetry")
        assert target_from_result(result, vehicle, 15.).mode == "cruise"
        result.prediction = PredictionOutput(raw_speed_mps=0., speed_source="live_operator")
        assert target_from_result(result, vehicle, 15.).mode == "hold"
        vehicle[mode_key] = False


# ---------------------------------------------------------------------------- transports
def test_dry_run_is_the_default_and_never_opens_a_socket(monkeypatch):
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("dry run must not touch the network"))
    link = load_config()["vehicle"]["transport"]
    transport = create_transport(link)
    assert isinstance(transport, DryRunTransport)
    assert transport.send(protocol.GEAR_DRIVE) == SendResult(True)
    assert transport.sent == [protocol.GEAR_DRIVE] and transport.read_reply() == ""
    assert "演练" in transport.describe() and "192.168.1.9:8002" in transport.describe()
    assert describe_link({**link, "dry_run": False}).endswith("实际发送")


def test_udp_sends_one_cr_terminated_datagram_per_command_and_reads_the_status_reply(station):
    port = free_port(socket.SOCK_DGRAM)
    station.start(sim_vehicle.serve_udp, port)
    # A datagram sent before the receiver has bound its port is lost without any error. Wait for the
    # receiver's own report: probing by binding the port here can make the receiver's bind fail.
    assert wait_for(lambda: station.said)
    assert station.said[0] == f"UDP {port} 端口等待指令"
    transport = UdpTransport({"host": "127.0.0.1", "port": port})
    try:
        for command in (protocol.GEAR_NEUTRAL, protocol.steer(-4), protocol.STATUS):
            assert transport.send(command).ok
        assert wait_for(lambda: len(station.vehicle.received) == 3)
        assert [text for _, text in station.vehicle.received] == ["AT+B249", "AT+TR4", "AT+STA"]
        replies = []
        assert wait_for(lambda: replies.append(transport.read_reply()) or replies[-1])
        assert replies[-1].startswith("STA G=N") and "T=R4" in replies[-1]
    finally:
        transport.close()


@pytest.mark.skipif(sys.platform != "win32", reason="relies on Windows reporting ICMP port-unreachable on the socket")
def test_udp_to_a_port_nobody_listens_on_is_reported_not_shown_as_connected(tmp_path):
    port = free_port(socket.SOCK_DGRAM)
    transport = UdpTransport({"host": "127.0.0.1", "port": port})
    try:
        assert transport.send(protocol.STATUS).ok              # the datagram itself leaves without error
        assert wait_for(lambda: transport.read_reply() == "" and transport.rejected)
        result = transport.send(protocol.GEAR_DRIVE)
        assert not result.ok and result.fatal and "端口" in result.error
    finally:
        transport.close()
    cfg = fast_config()
    cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=port, dry_run=False)
    link = VehicleLink(cfg, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "unreachable")
        state = link.snapshot()
        assert not state["usable"] and "端口" in state["error"] and state["last_reply"] == ""
        with pytest.raises(RuntimeError):
            link.set_auto(True)
    finally:
        link.close()


def test_udp_raw_bytes_follow_the_configured_line_ending():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2)
        port = receiver.getsockname()[1]
        for ending, expected in (("cr", b"AT+D249\r"), ("crlf", b"AT+D249\r\n")):
            transport = UdpTransport({"host": "127.0.0.1", "port": port, "line_ending": ending})
            assert transport.send(protocol.GEAR_DRIVE).ok
            assert receiver.recvfrom(64)[0] == expected
            transport.close()


def test_tcp_keeps_one_connection_reports_failure_and_reconnects(station):
    port = free_port()
    station.start(sim_vehicle.serve_tcp, port)
    transport = TcpTransport({"host": "127.0.0.1", "port": port, "timeout_s": 1.})
    try:
        assert wait_for(lambda: transport.send(protocol.STATUS).ok)
        assert transport.send(protocol.brake(120)).ok and transport.send(protocol.STATUS).ok
        assert wait_for(lambda: "X=120" in transport.read_reply())
        connection = transport.sock
        assert transport.send(protocol.steer(2)).ok and transport.sock is connection
    finally:
        transport.close()
    closed = TcpTransport({"host": "127.0.0.1", "port": free_port(), "timeout_s": .3})
    result = closed.send(protocol.STATUS)
    assert not result.ok and "TCP" in result.error and closed.sock is None


def test_relay_reports_an_unregistered_vehicle_and_forwards_once_it_registers(relay, station):
    transport = HttpRelayTransport({"host": "127.0.0.1", "port": relay.port, "auto_id": 255, "timeout_s": 1.})
    result = transport.send(protocol.GEAR_DRIVE)
    assert not result.ok and "未连接" in result.error and "255" in result.error
    assert relay.requests == ["/AutoID:255/atD249"]
    assert transport.read_reply() == ""
    station.start(sim_vehicle.serve_relay, "127.0.0.1", relay.port, "255")
    assert wait_for(lambda: "255" in relay.vehicles)
    for command in (protocol.GEAR_NEUTRAL, protocol.steer(6), protocol.throttle(190), protocol.STATUS):
        assert transport.send(command) == SendResult(True)
    assert wait_for(lambda: len(station.vehicle.received) == 4)
    assert [text for _, text in station.vehicle.received] == ["AT+B249", "AT+TL6", "AT+Y190", "AT+STA"]
    assert wait_for(lambda: "255" in relay.returns)
    assert transport.read_reply() == "STA G=N Y=190 X=254 T=L6 V=0.0"
    other = HttpRelayTransport({"host": "127.0.0.1", "port": relay.port, "auto_id": 7, "timeout_s": 1.})
    assert not other.send(protocol.STATUS).ok


def test_relay_that_is_not_running_is_reported_without_raising():
    transport = HttpRelayTransport({"host": "127.0.0.1", "port": free_port(), "auto_id": 255, "timeout_s": .3})
    result = transport.send(protocol.STATUS)
    assert not result.ok and "中继不可达" in result.error


# ---------------------------------------------------------------------------- link
class Recorder:
    """A link that confirms delivery, to a vehicle that answers every status query.

    The tests run on the shipped configuration, so the periodic status query (AT+STA once a second while
    nothing else is being sent) goes on in all of them. It is kept in `polls`, apart from `sent`.
    """
    kind, confirms_delivery = "tcp", True

    def __init__(self, fail_after=None, reply="STA 测试"):
        self.sent, self.polls, self.fail_after, self.closed = [], [], fail_after, False
        self.reply = reply

    def describe(self):
        return "测试链路"

    def send(self, command):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            return SendResult(False, error="测试：链路断开")
        (self.polls if command is protocol.STATUS_POLL else self.sent).append((time.monotonic(), command.text))
        return SendResult(True)

    def read_reply(self):
        return self.reply if self.sent else ""

    def close(self):
        self.closed = True

    def texts(self):
        return [text for _, text in self.sent]


def fast_config(**timing):
    cfg = load_config()
    cfg["vehicle"]["timing"].update({"command_interval_s": .02, "watchdog_s": .4, "video_gap_s": .4, **timing})
    cfg["vehicle"]["transport"]["return_delay_s"] = .05
    return cfg


def test_tcp_listener_that_accepts_but_does_not_return_vehicle_status_is_not_connected(tmp_path):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(.5)
    valid_status = threading.Event()
    stop = threading.Event()
    received = []

    def serve():
        try:
            conn, _ = listener.accept()
        except (OSError, socket.timeout):
            return
        with conn:
            conn.settimeout(.05)
            while not stop.is_set():
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not data:
                    return
                received.append(data)
                if valid_status.is_set() and b"AT+STA" in data:
                    conn.sendall(b"STA G=N UPPER=1 CTRL=NET\r\n")
                else:
                    conn.sendall(b"OK\r\n")

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    cfg = fast_config(status_interval_s=.15)
    cfg["vehicle"]["transport"].update(
        kind="tcp", host="127.0.0.1", port=listener.getsockname()[1], dry_run=False, timeout_s=.2)
    link = VehicleLink(cfg, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "unreachable")
        state = link.snapshot()
        assert not state["usable"] and "AT+STA" in state["error"]
        assert received and all(packet.startswith(b"AT+STA") for packet in received)
        with pytest.raises(RuntimeError):
            link.set_auto(True)
        valid_status.set()
        link.connect()
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert link.snapshot()["server_control"] is True
    finally:
        link.close()
        stop.set()
        listener.close()
        server.join(timeout=1.)


def test_udp_receiver_without_status_reply_is_not_reported_as_connected(tmp_path):
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(.1)
    cfg = fast_config(status_interval_s=.15)
    cfg["vehicle"]["transport"].update(
        kind="udp", host="127.0.0.1", port=receiver.getsockname()[1], dry_run=False)
    link = VehicleLink(cfg, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "unreachable")
        state = link.snapshot()
        assert not state["usable"] and "AT+STA" in state["error"]
        with pytest.raises(RuntimeError):
            link.set_auto(True)
        packets = []
        while True:
            try:
                packets.append(receiver.recvfrom(256)[0])
            except socket.timeout:
                break
        assert packets and all(packet == b"AT+STA\r" for packet in packets)
    finally:
        link.close()
        receiver.close()


def test_error_returned_with_a_send_is_shown_and_does_not_confirm_connection(tmp_path):
    class RejectingStatus(Recorder):
        def send(self, command):
            super().send(command)
            if command.kind == "status":
                return SendResult(True, "ERR AT+STA 串口未连接")
            return SendResult(True)

    transport = RejectingStatus()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "unreachable")
        state = link.snapshot()
        assert not state["usable"]
        assert state["error"] == "车载服务端拒绝指令：串口未连接"
        assert any(kind == "ERR" and detail == "ERR AT+STA 串口未连接"
                   for _, kind, _, _, detail in state["events"])
    finally:
        link.close()


def feed(link, seconds, state="CRUISE", angle=0., t0=0., fps=20., valid=True, kmh=None):
    count = int(seconds * fps)
    for i in range(count):
        link.update(frame(int(t0 * fps) + i, t0 + i / fps, state, angle, valid=valid, kmh=kmh))
        time.sleep(1. / fps)
    return t0 + count / fps


def test_link_checks_status_on_connect_and_sends_nothing_else_until_auto_output(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    assert link.snapshot()["connection"] == "idle" and transport.sent == []
    with pytest.raises(RuntimeError):
        link.set_auto(True)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert wait_for(lambda: link.snapshot()["last_reply"] == "STA 测试")
        feed(link, 1.5, angle=60.)
        assert transport.texts() == ["AT+STA"]
        assert {text for _, text in transport.polls} == {"AT+STA"}     # and the periodic status query, nothing else
    finally:
        link.close()
    assert transport.texts() == ["AT+STA"] and transport.closed
    assert link.snapshot()["connection"] == "idle"


def test_raw_vehicle_feedback_is_logged_without_confirming_link_or_motion(tmp_path):
    link = VehicleLink(fast_config(), Recorder(), log_dir=tmp_path)
    link._open_log()
    try:
        link._consume_reply("152SteeringWheel\r\n2498BrakPressure", visible=False)
        assert link.snapshot()["connection"] == "idle"
        assert link.snapshot()["motion"] == "unknown"
        link._consume_reply("STA G=D Y=170 X=0 CTRL=NET\r\n2500BrakPressure", visible=False)
        state = link.snapshot()
        assert state["last_reply"] == "STA G=D Y=170 X=0 CTRL=NET"
        assert state["brake_pressure_raw"] == "2500"
        with link.log_path.open(encoding="utf-8-sig") as stream:
            assert [r["detail"] for r in csv.DictReader(stream) if r["event"] == "VEH"] == [
                "152SteeringWheel", "2498BrakPressure", "2500BrakPressure"]
    finally:
        link._log_file.close()


@pytest.mark.parametrize("change", ["", "HUMAN=1", "UPPER=0", "CTRL=NET", "QUEUED=1", "MOTION=rolling", "MOTION=estop"])
def test_connect_requests_handback_once_when_local_idle(tmp_path, change):
    cfg = fast_config(status_interval_s=.1)
    cfg["vehicle"]["transport"]["control_api_host"] = "127.0.0.1"
    fields = dict(UPPER="1", CTRL="LOCAL", HUMAN="0", QUEUED="0", MOTION="stopped", SER="OK", G="N")
    if change:
        key, value = change.split("=")
        fields[key] = value
    recorder = Recorder(reply="STA " + " ".join(f"{k}={v}" for k, v in fields.items()))
    link = VehicleLink(cfg, recorder, log_dir=tmp_path)
    calls = []
    link.remote_api.remote = lambda action: calls.append(action) or {
        "sent": [], "state": {"control": "network", "upper_enabled": True, "human_takeover": False}}
    try:
        link.connect()
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert link.snapshot()["server_control"] == (change in ("", "CTRL=NET"))
        assert wait_for(lambda: len(recorder.polls) >= 2)
        assert calls == (["connect_handback"] if not change else [])
        assert not link.controller.engaged
        assert all(cmd == "AT+STA" for _, cmd in recorder.sent)
    finally:
        link.close()


def test_http_takeover_stops_output_even_when_status_poll_is_off(tmp_path):
    link = VehicleLink(fast_config(), Recorder(), log_dir=tmp_path)
    link._consume_reply("STA UPPER=1 CTRL=NET HUMAN=0 STAMP=1", False)
    link.set_auto(True)
    link._sync_server_snapshot({"upper_enabled": True, "control": "local", "stamp": 2})
    assert not link.snapshot()["engaged"] and not link.snapshot()["can_control"]


def test_partial_or_old_reports_cannot_override_latest_owner(tmp_path):
    link = VehicleLink(fast_config(), Recorder(), log_dir=tmp_path)
    link._consume_reply("STA UPPER=1 CTRL=LOCAL HUMAN=0 STAMP=10", False)
    link._consume_reply("STA UPPER=1 STAMP=11", False)
    assert not link.snapshot()["can_control"]
    link._consume_reply("ERR AT+TL2 本机遥控中\r\nSTA UPPER=1 CTRL=NET HUMAN=0 STAMP=12", False)
    assert link.snapshot()["can_control"]
    link._consume_reply("STA UPPER=1 CTRL=LOCAL HUMAN=1 STAMP=9", False)
    assert link.snapshot()["can_control"]
    link._consume_reply("STA UPPER=1 CTRL=NET HUMAN=0 STAMP=13\r\nERR AT+TL2 本机遥控中", False)
    assert not link.snapshot()["can_control"]


def test_vehicle_display_tracks_server_without_driving_the_controller():
    now = 0.
    link = VehicleLink(fast_config(), Recorder(), clock=lambda: now)
    link._consume_reply("STA G=D Y=170 X=0 T=R14 SER=OK UPPER=1 CTRL=LOCAL MOTION=rolling HUMAN=0\r\n"
                        "152SteeringWheel\r\n2491BrakPressure", visible=False)
    state = link.snapshot()
    assert (state["gear"], state["throttle"], state["brake"], state["steer"]) == ("D", 170, 0, -14)
    assert state["motion"] == "rolling" and not state["can_control"]
    assert link.controller.gear == "?" and not link.controller.in_control
    link._consume_reply("STA G=N Y=254 X=200 T=M SER=OK UPPER=1 CTRL=LOCAL MOTION=braked HUMAN=1", False)
    state = link.snapshot()
    assert state["steer"] == 0 and state["motion"] == "braked" and "人工接管" in state["server_control_reason"]
    now = 10.
    state = link.snapshot()
    assert state["gear"] == "?" and state["steer"] is None and state["brake"] is None
    link._consume_reply("STA G=? Y=? X=? T=L2 SER=OK UPPER=1 CTRL=NET", False)
    state = link.snapshot()
    assert state["steer"] == 2 and state["gear"] == "?" and state["throttle"] is None
    link._down("lost", "测试")
    assert link.snapshot()["steer"] is None


def test_queued_old_status_cannot_overwrite_newer_api_state():
    link = VehicleLink(fast_config(), Recorder())
    link._consume_reply("STA G=D Y=170 X=0 T=R14 SER=OK UPPER=1 CTRL=NET STAMP=100", False)
    link._sync_server_snapshot({"vehicle": {"motion": "rolling", "gear": "D", "steer": -12,
                                             "throttle": 170, "brake": 0}, "stamp": 200, "queued": 1,
                                "upper_enabled": True, "control": "local"})
    link._consume_reply("STA G=D Y=170 X=0 T=R14 SER=OK UPPER=1 CTRL=NET STAMP=120", False)
    assert link.snapshot()["steer"] == -12 and link.snapshot()["server_control"] is False
    assert link.snapshot()["queued"] == 1
    assert "T=R14 " not in link.snapshot()["last_reply"]
    link._consume_reply("STA G=D Y=180 X=0 T=R10 SER=OK UPPER=1 CTRL=LOCAL STAMP=300\r\nSTA G=N V=0", False)
    assert link.snapshot()["steer"] == -10 and link.snapshot()["gear"] == "D"
    assert "T=R10 " in link.snapshot()["last_reply"]
    assert link.snapshot()["queued"] == 0
    link._consume_reply("STA G=? Y=? X=? T=? SER=OK UPPER=1 CTRL=LOCAL STAMP=400", False)
    assert link.snapshot()["steer"] is None and link.snapshot()["gear"] == "?"


def test_delayed_manual_response_does_not_clear_emergency_latch():
    link = VehicleLink(fast_config(), Recorder())
    link.controller.emergency_stop_sent()
    link.controller.estop_latched = True
    link._sync_server_snapshot({"vehicle": {"motion": "rolling", "gear": "D", "steer": -14}})
    assert link.snapshot()["estop_latched"]


def test_latest_vehicle_status_wins_over_the_servers_initial_unknown_summary(tmp_path):
    link = VehicleLink(fast_config(), Recorder(), log_dir=tmp_path)
    link._consume_reply("STA G=? Y=? X=? T=M SER=SIM UPPER=1 CTRL=NET\r\n"
                        "STA G=N Y=254 X=200 T=M V=0.0 SER=SIM UPPER=1 CTRL=NET", visible=True)
    assert link.snapshot()["last_reply"] == "STA G=N Y=254 X=200 T=M V=0.0 SER=SIM UPPER=1 CTRL=NET"
    assert (link.snapshot()["gear"], link.snapshot()["brake"], link.snapshot()["steer"]) == ("N", 200, 0)
    link.close()


def test_server_control_permissions_are_kept_when_vehicle_status_has_no_permission_fields(tmp_path):
    link = VehicleLink(fast_config(), Recorder(), log_dir=tmp_path)
    link._consume_reply("STA G=? UPPER=0 CTRL=LOCAL\r\nSTA G=N Y=254 X=200 T=M V=0.0", visible=True)
    state = link.snapshot()
    assert state["server_control"] is False
    assert "STA G=N Y=254" in state["last_reply"]
    assert "未开启上位机控制权限" in state["server_control_reason"]
    link.close()


def test_link_drives_brakes_on_pause_and_parks_on_close_with_a_csv_record(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    t = feed(link, 2.4, angle=45.)
    state = link.snapshot()
    assert state["engaged"] and state["gear"] == "D" and state["motion"] == "rolling" and state["steer"] == 3
    sent = transport.texts()
    start = sent.index("AT+C200")
    # set_before_start: steered to the suggestion during the gear spacing and the start delay; the start follows.
    assert [text for text in sent[:start + 1] if not text.startswith("AT+T")] == [
        "AT+STA", "AT+Y254", "AT+B200", "AT+B249", "AT+D249", "AT+C200"]
    assert [text for text in sent[:start] if text.startswith("AT+T")] == ["AT+TM", "AT+TL2", "AT+TL3"]
    gear = {text: stamp for stamp, text in transport.sent if text in ("AT+B249", "AT+D249", "AT+C200")}
    assert gear["AT+D249"] - gear["AT+B249"] >= .6 and gear["AT+C200"] - gear["AT+D249"] >= .6
    mark = len(transport.sent)
    time.sleep(.8)                                   # playback paused: no frames
    assert transport.texts()[mark:] == ["AT+Y254", "AT+B200"]
    assert "超时" in link.snapshot()["note"]
    mark = len(transport.sent)
    feed(link, .6, angle=45., t0=t)
    assert transport.texts()[mark] == "AT+C200"
    mark = len(transport.sent)
    link.close()
    assert transport.texts()[mark:][-4:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
    assert transport.closed and not link.snapshot()["engaged"]
    rows = list(csv.DictReader(link.log_path.open(encoding="utf-8-sig")))
    sent = [row["command"] for row in rows if row["event"] == "TX" and row["label"] != "定时查询状态"]
    assert sent == transport.texts()
    # The file holds every command that went out, the periodic queries included; the window does not list them.
    assert sum(row["label"] == "定时查询状态" for row in rows) == len(transport.polls) >= 3
    assert not any(label == "定时查询状态" for _, _, _, label, _ in link.snapshot()["events"])
    driving = next(row for row in rows if row["command"] == "AT+TL2")
    assert driving["advisory"] == "CRUISE" and driving["mode"] == "cruise" and float(driving["steer_target_units"]) == 3.
    assert any(row["event"] == "RX" and row["detail"] == "STA 测试" for row in rows)
    braking = [row["controller_note"] for row in rows if row["command"] == "AT+B200"]
    # Why each brake command was sent; the first depends on whether a frame had already arrived.
    assert braking[0] in ("等待画面结果", "建立初始状态：松油门并刹车") and "超时" in braking[1]


def test_server_permission_denial_is_visible_and_prevents_client_controls(tmp_path):
    transport = Recorder(reply="STA G=N UPPER=0 CTRL=LOCAL")
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["server_control"] is False)
        state = link.snapshot()
        assert not state["can_control"] and "未开启上位机控制权限" in state["server_control_reason"]
        with pytest.raises(RuntimeError, match="未开启上位机控制权限"):
            link.set_auto(True)
        with pytest.raises(RuntimeError, match="未开启上位机控制权限"):
            link.remote("faster")
        with pytest.raises(RuntimeError, match="未开启上位机控制权限"):
            link.send_manual("Y200")
        assert link.controller.engaged is False
        assert not [text for text in transport.texts() if text != "AT+STA"]
    finally:
        link.close()


def test_permission_revocation_stops_auto_output_without_client_reparking(tmp_path):
    transport = Recorder(reply="STA G=N UPPER=1 CTRL=NET")
    link = VehicleLink(fast_config(status_interval_s=0.), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["server_control"] is True)
        link.set_auto(True)
        feed(link, 2.4, angle=45.)
        assert link.snapshot()["motion"] == "rolling"
        count = len(transport.texts())
        transport.reply = "STA G=D UPPER=0 CTRL=LOCAL"
        link.query_status()
        assert wait_for(lambda: link.snapshot()["server_control"] is False)
        assert not link.snapshot()["engaged"]
        feed(link, .5, angle=45., t0=2.4)
        assert transport.texts()[count:] == ["AT+STA"]
    finally:
        link.close()


def test_frames_without_a_steering_suggestion_do_not_drive_the_vehicle(tmp_path):
    """The recorded car is parked or its speed cannot be read: the advice is "正常", the suggestion is missing."""
    transport = Recorder()
    link = VehicleLink(fast_config(steer_timeout_s=.7), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 2.4, valid=False)
        state = link.snapshot()
        assert transport.texts() == ["AT+STA", "AT+Y254", "AT+B200"]          # braked; no gear, no start
        assert state["engaged"] and state["motion"] == "braked" and state["mode"] == "cruise"
        assert state["steer_missing"] and state["steer_target"] is None
        assert state["note"] == "没有转向建议：松油门并刹车（行驶建议：正常）"
        t = feed(link, 2.8, angle=45., t0=t)                                  # the road suggestion appears
        state = link.snapshot()
        sent = transport.texts()
        start = sent.index("AT+C200")
        assert [text for text in sent[3:start + 1] if not text.startswith("AT+T")] == ["AT+B249", "AT+D249", "AT+C200"]
        assert [text for text in sent[3:start] if text.startswith("AT+T")] == ["AT+TM", "AT+TL2", "AT+TL3"]
        assert state["motion"] == "rolling" and state["steer"] == 3 and not state["steer_missing"]
        mark = len(transport.sent)
        t = feed(link, .2, t0=t, valid=False)                                 # a few frames without one
        assert transport.texts()[mark:] == [] and not link.snapshot()["steer_missing"]
        feed(link, 1.2, t0=t, valid=False)                                    # and then none for longer
        state = link.snapshot()
        assert transport.texts()[mark:] == ["AT+Y254", "AT+B200"] and state["steer_missing"] and state["steer"] == 3
    finally:
        link.close()


def test_the_vehicle_brakes_as_soon_as_the_recorded_car_stands_still_and_starts_again_when_it_moves(tmp_path):
    """The speed read from the picture decides at once; it does not wait for the steering suggestion to lapse."""
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 2.4, angle=45., kmh=20.)
        state = link.snapshot()
        assert state["motion"] == "rolling" and state["mode"] == "cruise" and state["throttle"] == 180
        mark = len(transport.sent)
        t = feed(link, .4, angle=45., t0=t, kmh=0.)          # the recorded car has stopped; a suggestion is still there
        state = link.snapshot()
        assert transport.texts()[mark:] == ["AT+Y254", "AT+B200"]              # well inside the 1 s without a suggestion
        assert state["mode"] == "hold" and state["motion"] == "braked" and not state["steer_missing"]
        assert state["reason"] == "画面车速为 0（行驶建议：正常）"
        assert state["note"] == "刹车等待：画面车速为 0（行驶建议：正常）"
        mark = len(transport.sent)
        feed(link, .6, angle=45., t0=t, kmh=4.)              # it moves again
        assert transport.texts()[mark] == "AT+C200" and link.snapshot()["motion"] == "rolling"
    finally:
        link.close()
    rows = list(csv.DictReader(link.log_path.open(encoding="utf-8-sig")))
    braking = next(row for row in rows if row["command"] == "AT+B200" and row["mode"] == "hold")
    assert braking["advisory"] == "CRUISE" and braking["controller_note"] == "刹车等待：画面车速为 0（行驶建议：正常）"


def test_a_jump_in_video_time_brakes_before_following_the_new_scene(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        feed(link, 2.2)
        assert link.snapshot()["motion"] == "rolling"
        mark = len(transport.sent)
        feed(link, .3, t0=90.)                       # seek far ahead
        assert link.snapshot()["reason"] == "视频跳转" and link.snapshot()["mode"] == "hold"
        assert transport.texts()[mark:mark + 2] == ["AT+Y254", "AT+B200"]
        feed(link, .6, t0=90.3)
        assert "AT+C200" in transport.texts()[mark:]
        mark = len(transport.sent)
        feed(link, .2, t0=12.)                       # step backwards
        assert transport.texts()[mark:mark + 2] == ["AT+Y254", "AT+B200"]
    finally:
        link.close()


def test_emergency_stop_latches_until_reset(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 2.2)
        link.emergency_stop()
        assert wait_for(lambda: transport.texts()[-1] == "AT+B1")
        mark = len(transport.sent)
        t = feed(link, .5, t0=t)
        state = link.snapshot()
        assert transport.texts()[mark:] == [] and state["estop_latched"] and not state["engaged"]
        with pytest.raises(RuntimeError):
            link.set_auto(True)
        link.reset_emergency()
        link.set_auto(True)
        feed(link, 2., t0=t)
        assert transport.texts()[mark:mark + 4] == ["AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    finally:
        link.close()


class SlowStart(Recorder):
    """A relay round trip takes a while; the operator acts during it."""

    def __init__(self):
        super().__init__()
        self.in_flight = threading.Event()

    def send(self, command):
        if command.kind == "start":
            self.in_flight.set()
            time.sleep(.3)
        return super().send(command)


def test_emergency_stop_while_a_manual_command_is_on_its_way_reaches_the_vehicle(tmp_path):
    transport = SlowStart()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    try:
        link.send_manual("C200")
        assert transport.in_flight.wait(3)
        link.emergency_stop()                        # Esc while AT+C200 has not returned
        assert wait_for(lambda: transport.texts()[-1] == "AT+B1")
        assert wait_for(lambda: not link.snapshot()["busy"])
        state = link.snapshot()
        assert link._thread.is_alive() and state["connection"] == "online"
        assert state["estop_latched"] and state["motion"] == "estop"
        assert transport.texts() == ["AT+STA", "AT+C200", "AT+B1"]
    finally:
        link.close()


class Outage(Recorder):
    """A link that confirms delivery (TCP, relay) and can be cut and restored."""

    def __init__(self):
        super().__init__()
        self.down, self.refused = False, []

    def send(self, command):
        if self.down:
            self.refused.append((time.monotonic(), command.text))
            return SendResult(False, error="测试：链路断开")
        return super().send(command)


def test_emergency_stop_pressed_during_a_link_outage_reaches_the_vehicle_when_the_link_returns(tmp_path):
    transport = Outage()
    link = VehicleLink(fast_config(retry_s=.1), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        feed(link, 3.)
        assert link.snapshot()["motion"] == "rolling" and link.snapshot()["throttle"] == 180
        transport.down = True                        # the link drops ...
        link.emergency_stop()                        # ... and Esc is pressed before the periodic query notices
        assert wait_for(lambda: link.snapshot()["connection"] == "lost")
        time.sleep(.6)
        state = link.snapshot()
        assert state["busy"] and state["estop_pending"] and state["estop_latched"] and not state["engaged"]
        assert not state["usable"] and "尚未送达" in state["note"]
        refused = [text for _, text in transport.refused]
        # Only the stop is retried: no status queries in between (one may have been under way when Esc came).
        assert set(refused[refused.index("AT+B1"):]) == {"AT+B1"} and refused.index("AT+B1") <= 1
        attempts = [stamp for stamp, text in transport.refused if text == "AT+B1"]
        assert 5 <= len(attempts) <= 12                                   # three at once, then every 0.1 s
        assert attempts[2] - attempts[0] < .1 and min(b - a for a, b in zip(attempts[2:], attempts[3:])) >= .08
        mark = len(transport.sent)
        transport.down = False                       # the link is back; nobody clicks "连接"
        assert wait_for(lambda: transport.texts()[mark:] == ["AT+B1"])
        assert wait_for(lambda: not link.snapshot()["busy"])
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert wait_for(lambda: transport.texts()[mark:] == ["AT+B1", "AT+B1"])
        assert wait_for(lambda: not link.snapshot()["estop_pending"])
        state = link.snapshot()
        assert state["connection"] == "online" and state["motion"] == "estop" and not state["estop_pending"]
        assert state["estop_latched"] and state["note"] == "人工急停：已发送 AT+B1"
        time.sleep(.4)
        assert transport.texts()[mark:] == ["AT+B1", "AT+B1"]             # repeat after a confirmed recovery
    finally:
        link.close()


def test_closing_keeps_trying_an_undelivered_emergency_stop_until_the_timeout(tmp_path):
    transport = Outage()
    link = VehicleLink(fast_config(retry_s=.1), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    transport.down = True
    link.emergency_stop()
    assert wait_for(lambda: link.snapshot()["connection"] == "lost")
    threading.Timer(.5, lambda: setattr(transport, "down", False)).start()
    started = time.monotonic()
    link.close(3.)                                   # the software is closed while the stop is still on its way
    assert .3 < time.monotonic() - started < 2.5
    assert transport.texts() == ["AT+STA", "AT+B1"] and link.snapshot()["connection"] == "idle"
    gone = Outage()
    link = VehicleLink(fast_config(retry_s=.1), gone, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    gone.down = True
    link.emergency_stop()
    assert wait_for(lambda: link.snapshot()["connection"] == "lost")
    started = time.monotonic()
    link.close(.6)                                   # the link never returns: give up after the timeout
    assert .5 < time.monotonic() - started < 2. and gone.texts() == ["AT+STA"]


def test_emergency_stop_restarts_a_sender_that_had_stopped_on_an_error(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")

        def broken(now):
            raise ZeroDivisionError("测试")

        link.controller.poll = broken
        assert wait_for(lambda: not link._thread.is_alive())
        assert link.snapshot()["connection"] == "lost" and transport.texts() == ["AT+STA"]
        link.emergency_stop()                        # the error persists: the stop goes out directly
        assert wait_for(lambda: transport.texts() == ["AT+STA", "AT+B1"])
        assert wait_for(lambda: not link._thread.is_alive())
        state = link.snapshot()
        assert state["estop_latched"] and not state["estop_pending"] and state["connection"] == "lost"
        del link.controller.poll                     # the error was a passing one
        link.emergency_stop()
        assert wait_for(lambda: transport.texts() == ["AT+STA", "AT+B1", "AT+B1"])
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert wait_for(lambda: not link.snapshot()["estop_pending"])
        state = link.snapshot()
        assert link._thread.is_alive() and state["connection"] == "online" and state["motion"] == "estop"
        assert transport.texts().count("AT+B1") >= 3        # retry after the valid status response confirms recovery
    finally:
        link.close()


def test_showing_the_paused_frame_again_does_not_start_the_vehicle(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 2.4)
        assert link.snapshot()["motion"] == "rolling"
        on_screen = frame(47, 47 / 20.)              # the last frame before playback pauses
        time.sleep(.8)
        assert link.snapshot()["motion"] == "braked"
        mark = len(transport.sent)
        for _ in range(4):
            link.update(on_screen)                   # layer checkbox, reference-distance scale: a redraw
            time.sleep(.15)
        state = link.snapshot()
        assert transport.texts()[mark:] == [] and state["motion"] == "braked" and "超时" in state["note"]
        feed(link, .6, t0=t)                         # playback continues
        assert transport.texts()[mark] == "AT+C200"
    finally:
        link.close()


def test_frames_shown_while_playback_is_paused_keep_the_vehicle_braked(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    for i in range(12):                              # stepping frame by frame, faster than the watchdog
        link.update(frame(i, i / 20.), live=False)
        time.sleep(.1)
    state = link.snapshot()
    assert state["mode"] == "hold" and state["reason"] == "播放暂停" and state["motion"] == "braked"
    assert transport.texts() == ["AT+STA", "AT+Y254", "AT+B200"]
    feed(link, 3., t0=12 / 20.)                      # playback starts: frames 12..71, throttle settled
    state = link.snapshot()
    assert state["motion"] == "rolling" and state["throttle"] == 180
    mark = len(transport.sent)
    link.update(frame(72, 72 / 20.), live=False)     # one more frame, shown with playback paused
    assert wait_for(lambda: transport.texts()[mark:] == ["AT+Y254", "AT+B200"])
    link.close()
    rows = list(csv.DictReader(link.log_path.open(encoding="utf-8-sig")))
    # Braked because of that frame, not by the watchdog a little later.
    assert [row["controller_note"] for row in rows if row["command"] == "AT+B200"][1] == "刹车等待：播放暂停"


def test_enabling_auto_output_on_a_paused_frame_waits_for_playback(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    on_screen = frame(100, 5.)
    link.update(on_screen)                           # shown before auto output is enabled
    link.set_auto(True)
    try:
        for _ in range(4):
            link.update(on_screen)                   # the same frame again is not a new result
            time.sleep(.15)
        assert link.snapshot()["note"] == "等待画面结果"
        link.update(frame(4000, 200.), live=False)   # a seek that stays paused
        time.sleep(.6)
        assert transport.texts() == ["AT+STA", "AT+Y254", "AT+B200"]
        assert link.snapshot()["motion"] == "braked"
    finally:
        link.close()


def test_an_unexpected_error_in_the_sender_stops_the_vehicle_and_is_shown(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 2.2)
        assert link.snapshot()["motion"] == "rolling"

        def broken(now):
            raise ZeroDivisionError("测试")

        link.controller.sent = broken
        feed(link, .4, angle=45., t0=t)              # a steering command is sent; recording it fails
        assert wait_for(lambda: not link._thread.is_alive())
        state = link.snapshot()
        assert transport.texts()[-1] == "AT+B1"      # nothing else can be sent any more: stop the vehicle
        assert state["connection"] == "lost" and not state["usable"] and not state["engaged"]
        assert "收发线程" in state["error"] and "ZeroDivisionError" in state["error"]
        assert any(kind == "TX" and command == "AT+B1" for _, kind, command, _, _ in state["events"])
        with pytest.raises(RuntimeError):
            link.set_auto(True)
    finally:
        link.close()


def test_an_error_before_any_driving_command_sends_nothing_and_connecting_again_works(tmp_path):
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        first_log = link.log_path

        def broken(now):
            raise ZeroDivisionError("测试")

        link.controller.poll = broken
        assert wait_for(lambda: not link._thread.is_alive())
        assert link.snapshot()["connection"] == "lost" and transport.texts() == ["AT+STA"]
        del link.controller.poll
        link.connect()
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert transport.texts() == ["AT+STA", "AT+STA"] and link.log_path == first_log
    finally:
        link.close()
    events = [row["event"] for row in csv.DictReader(first_log.open(encoding="utf-8-sig"))]
    assert events.count("ERR") == 1 and events[-1] == "INFO"       # one file holds the whole session


def test_a_command_record_that_cannot_be_written_does_not_stop_the_commands(tmp_path):
    class Full:
        def writerow(self, row):
            raise OSError(28, "No space left on device")

    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 1.)
        link._log_writer = Full()
        feed(link, 1.6, t0=t)
        state = link.snapshot()
        assert link._thread.is_alive() and state["usable"] and state["motion"] == "rolling"
        assert sum("指令记录写入失败" in detail for *_, detail in state["events"]) == 1
        link.emergency_stop()
        assert wait_for(lambda: transport.texts()[-1] == "AT+B1")
    finally:
        link.close()


def test_a_record_folder_that_cannot_be_created_does_not_prevent_connecting(tmp_path):
    in_the_way = tmp_path / "logs"
    in_the_way.write_text("not a folder", encoding="utf-8")
    transport = Recorder()
    link = VehicleLink(fast_config(), transport, log_dir=in_the_way / "vehicle")
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        state = link.snapshot()
        assert state["log_path"] == "" and any("无法创建指令记录文件" in detail for *_, detail in state["events"])
    finally:
        link.close()


def test_repeated_send_failures_stop_auto_output_and_report_the_lost_link(tmp_path):
    transport = Recorder(fail_after=6)               # status + the five start-up commands, then the link breaks
    link = VehicleLink(fast_config(retry_s=.1), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        feed(link, 2.6, angle=45.)
        state = link.snapshot()
        assert state["connection"] == "lost" and not state["engaged"] and not state["usable"]
        assert state["gear"] == "?" and state["motion"] == "unknown" and "测试：链路断开" in state["error"]
        assert state["failed"] >= 3                  # the command three times, then the periodic status query
        assert sum(kind == "ERR" for _, kind, *_ in state["events"]) == 3      # which the window does not repeat
        with pytest.raises(RuntimeError):
            link.set_auto(True)
    finally:
        link.close()
    assert len(transport.sent) == 6                  # nothing got through once the link broke


class Deaf(Recorder):
    """Sends keep succeeding (TCP into a dead radio link, a relay whose vehicle is gone); the answers stop."""

    def __init__(self):
        super().__init__()
        self.deaf = False

    def read_reply(self):
        return "" if self.deaf else super().read_reply()


def cruising(transport, tmp_path, **timing):
    link = VehicleLink(fast_config(status_interval_s=.2, **timing), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    t = feed(link, 3.)
    assert link.snapshot()["motion"] == "rolling" and link.snapshot()["throttle"] == 180
    return link, t


def keep_feeding(link, t, until, timeout=4.):
    """Frames go on arriving while the test waits; returns the video time reached and whether `until` came true."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not until():
        t = feed(link, .05, t0=t)
    return t, until()


def test_a_vehicle_that_stops_answering_is_noticed_while_cruising_and_the_link_recovers_when_it_answers(tmp_path):
    transport = Deaf()
    link, t = cruising(transport, tmp_path)          # a status query every 0.2 s for the test
    try:
        assert link.snapshot()["connection"] == "online"
        mark, gone = len(transport.sent), time.monotonic()
        transport.deaf = True                        # nothing to send while cruising: only the queries can tell
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        assert lost and .4 < time.monotonic() - gone < 1.6           # three unanswered queries
        state = link.snapshot()
        assert "车辆不再回传" in state["error"] and not state["usable"] and not state["engaged"]
        assert state["motion"] == "unknown" and transport.texts()[mark:] == []
        seen = set()
        t, _ = keep_feeding(link, t, lambda: seen.add(link.snapshot()["connection"]), timeout=1.)
        assert seen == {"lost"}                      # the queries still "go out": that does not count as connected
        assert sum("车辆不再回传" in detail for *_, detail in link.snapshot()["events"]) == 1
        link.connect()                               # the operator clicks 连接: one unanswered query is enough
        assert link.snapshot()["connection"] == "checking"
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        assert lost and "车辆不再回传" in link.snapshot()["error"]
        transport.deaf = False
        t, back = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "online")
        state = link.snapshot()
        assert back and state["error"] == "" and not state["engaged"]          # auto output stays off
        assert any(detail.startswith("链路恢复：已连接") for *_, detail in state["events"])
        # It was cruising when it stopped answering and may have gone on doing so: it is parked first.
        t, parked = keep_feeding(link, t, lambda: link.snapshot()["note"] == "已停车并挂空挡")
        state = link.snapshot()
        assert parked and not state["engaged"] and not state["busy"]
        assert (state["gear"], state["motion"], state["steer"]) == ("N", "braked", 0)
        # The operator's check, then the parking sequence; the frames that keep arriving start nothing.
        assert transport.texts()[mark:] == ["AT+STA", "AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
        assert any("先停车并挂空挡" in detail for *_, detail in state["events"])
    finally:
        link.close()


def test_when_the_link_returns_a_vehicle_that_was_cruising_is_parked_without_anyone_clicking(tmp_path):
    transport = Outage()
    link = VehicleLink(fast_config(retry_s=.1, status_interval_s=.2), transport, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 3.)
        assert link.snapshot()["motion"] == "rolling" and link.snapshot()["throttle"] == 180
        transport.down = True                        # the vehicle goes on in drive gear at throttle 180
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        assert lost and not link.snapshot()["engaged"]
        mark = len(transport.sent)
        t, _ = keep_feeding(link, t, lambda: False, timeout=.5)
        assert transport.texts()[mark:] == [] and link.snapshot()["note"].startswith("链路中断")
        transport.down = False
        t, parked = keep_feeding(link, t, lambda: link.snapshot()["note"] == "已停车并挂空挡")
        state = link.snapshot()
        assert parked and state["connection"] == "online" and not state["engaged"] and not state["busy"]
        assert (state["gear"], state["motion"], state["throttle"], state["brake"]) == ("N", "braked", 254, 200)
        assert transport.texts()[mark:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
        assert any("先停车并挂空挡" in detail for *_, detail in state["events"])
        t, _ = keep_feeding(link, t, lambda: False, timeout=.6)
        assert transport.texts()[mark:] == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]      # auto output stays off
        link.set_auto(True)                          # the operator enables it again: the usual start
        feed(link, 2.4, t0=t)
        assert transport.texts()[mark + 4:mark + 10] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249",
                                                          "AT+C200"]
    finally:
        link.close()
    off = Outage()                                   # switched off in the configuration: nothing after the outage
    link = VehicleLink(fast_config(retry_s=.1, status_interval_s=.2, park_on_link_restore=False), off, log_dir=tmp_path)
    link.connect()
    assert wait_for(lambda: link.snapshot()["usable"])
    link.set_auto(True)
    try:
        t = feed(link, 3.)
        off.down = True
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        mark = len(off.sent)
        off.down = False
        t, back = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "online")
        t, _ = keep_feeding(link, t, lambda: False, timeout=.6)
        assert lost and back and off.texts()[mark:] == []
        assert link.snapshot()["note"] == "链路已恢复；自动输出未开启，车辆状态未知"
    finally:
        link.close()


def test_an_emergency_stop_sent_while_the_vehicle_was_not_answering_is_repeated_when_it_answers_again(tmp_path):
    transport = Deaf()
    link, t = cruising(transport, tmp_path)
    try:
        mark = len(transport.sent)
        transport.deaf = True
        link.emergency_stop()                        # goes out without an error, into the silence
        assert wait_for(lambda: transport.texts()[mark:] == ["AT+B1"])
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        assert lost and link.snapshot()["estop_latched"] and transport.texts()[mark:] == ["AT+B1"]
        transport.deaf = False
        assert wait_for(lambda: transport.texts()[mark:] == ["AT+B1", "AT+B1"])
        assert wait_for(lambda: link.snapshot()["connection"] == "online" and not link.snapshot()["busy"])
        state = link.snapshot()
        assert state["motion"] == "estop" and state["note"] == "人工急停：已发送 AT+B1"
        assert any("重发" in detail for *_, detail in state["events"])
        time.sleep(.8)
        assert transport.texts()[mark:] == ["AT+B1", "AT+B1"]        # once more, not on every answer
    finally:
        link.close()


def test_an_emergency_stop_is_not_repeated_on_a_healthy_link_nor_after_the_latch_was_released(tmp_path):
    transport = Deaf()
    link, t = cruising(transport, tmp_path)
    try:
        mark = len(transport.sent)
        link.emergency_stop()
        assert wait_for(lambda: transport.texts()[mark:] == ["AT+B1"])
        time.sleep(1.)                               # five answered queries later
        assert transport.texts()[mark:] == ["AT+B1"] and link.snapshot()["connection"] == "online"
        transport.deaf = True
        link.emergency_stop()
        t, lost = keep_feeding(link, t, lambda: link.snapshot()["connection"] == "lost")
        assert lost and transport.texts()[mark:] == ["AT+B1", "AT+B1"]
        link.reset_emergency()                       # 解除急停 during the outage: the operator no longer wants it
        transport.deaf = False
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        time.sleep(.6)
        assert transport.texts()[mark:] == ["AT+B1", "AT+B1"]
    finally:
        link.close()


def test_an_answer_handed_back_with_the_next_command_counts_as_an_answer(tmp_path):
    """yunweb returns the vehicle's unread reply with the next /at request; the later atreturn is then empty."""

    class HandsBack(Recorder):
        def __init__(self):
            super().__init__()
            self.unread = ""

        def send(self, command):
            super().send(command)
            reply, self.unread = self.unread, "STA G=D UPPER=1 CTRL=NET 中继" if command.kind == "status" else ""
            return SendResult(True, reply)

        def read_reply(self):
            return ""

    transport = HandsBack()
    link, t = cruising(transport, tmp_path)
    try:
        seen = set()
        keep_feeding(link, t, lambda: seen.add(link.snapshot()["connection"]), timeout=2.)
        state = link.snapshot()
        assert seen == {"online"} and state["engaged"] and state["last_reply"] == "STA G=D UPPER=1 CTRL=NET 中继"
        assert state["error"] == ""   # the delayed STA clears the initial unconfirmed response
        assert any(kind == "ERR" and "未收到有效的 AT+STA" in detail
                   for _, kind, _, _, detail in state["events"])
    finally:
        link.close()


@pytest.mark.skipif(sys.platform != "win32", reason="relies on Windows reporting ICMP port-unreachable on the socket")
def test_udp_puts_an_emergency_stop_on_the_wire_even_when_the_datagram_before_it_was_rejected():
    """The rejection concerns the earlier datagram; the program may have been started again since."""

    def rejected_then_listening():
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        transport = UdpTransport({"host": "127.0.0.1", "port": port})
        assert transport.send(protocol.STATUS_POLL).ok           # leaves this computer; nobody is listening
        time.sleep(.1)                                           # the port-unreachable report has come back
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", port))
        receiver.settimeout(.3)
        return transport, receiver

    transport, receiver = rejected_then_listening()
    try:
        result = transport.send(protocol.GEAR_DRIVE)             # an ordinary command is not sent on
        assert not result.ok and result.fatal and "端口" in result.error
        with pytest.raises(socket.timeout):
            receiver.recvfrom(64)
    finally:
        transport.close()
        receiver.close()
    transport, receiver = rejected_then_listening()
    try:
        result = transport.send(protocol.EMERGENCY_STOP)
        assert not result.ok and result.fatal                    # still reported, so that the caller retries
        assert receiver.recvfrom(64)[0] == b"AT+B1\r"            # ... but the stop itself has gone out
        assert transport.send(protocol.EMERGENCY_STOP).ok and receiver.recvfrom(64)[0] == b"AT+B1\r"
    finally:
        transport.close()
        receiver.close()


def test_over_udp_the_emergency_stop_is_delegated_to_the_server_api(tmp_path):
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(.05)
    stop = threading.Event()
    arrivals = []

    def answer_status():
        while not stop.is_set():
            try:
                data, addr = receiver.recvfrom(256)
            except socket.timeout:
                continue
            except OSError:
                return
            arrivals.append(data)
            if data.startswith(b"AT+STA"):
                receiver.sendto(b"STA G=N UPPER=1 CTRL=NET\r\n", addr)

    responder = threading.Thread(target=answer_status, daemon=True)
    responder.start()
    cfg = fast_config(command_interval_s=.1)
    cfg["vehicle"]["transport"].update(kind="udp", host="127.0.0.1", port=receiver.getsockname()[1], dry_run=False)
    link = VehicleLink(cfg, log_dir=tmp_path)
    api_calls = []
    link.remote_api.remote = lambda action: (api_calls.append(action) or {"sent": ["AT+B1"],
                                                                        "state": {"vehicle": {"motion": "estop"},
                                                                                   "control": "network",
                                                                                   "upper_enabled": True}})
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        link.emergency_stop()
        assert api_calls == ["brake"]
        assert link.snapshot()["motion"] == "estop" and not link.snapshot()["busy"]
        time.sleep(.3)
        assert not [packet for packet in arrivals if packet == b"AT+B1\r"]
    finally:
        link.close()
        stop.set()
        receiver.close()
        responder.join(timeout=1.)
    assert VehicleLink(fast_config(), log_dir=tmp_path).controller.estop_repeat == 3       # rehearsal of UDP
    assert VehicleLink(fast_config(estop_repeat=1), log_dir=tmp_path).controller.estop_repeat == 1
    for kind in ("tcp", "http_relay"):
        cfg = fast_config()
        cfg["vehicle"]["transport"]["kind"] = kind
        assert VehicleLink(cfg, log_dir=tmp_path).controller.estop_repeat == 1
    assert VehicleLink(fast_config(), Recorder(), log_dir=tmp_path).controller.estop_repeat == 1


def test_connect_reports_a_relay_without_a_vehicle_and_recovers_on_retry(relay, station, tmp_path):
    cfg = fast_config()
    cfg["vehicle"]["transport"].update(kind="http_relay", host="127.0.0.1", port=relay.port, dry_run=False)
    link = VehicleLink(cfg, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["connection"] == "no_vehicle")
        assert "未连接" in link.snapshot()["error"]
        time.sleep(.3)
        assert relay.requests == ["/AutoID:255/atSTA"]          # no retry storm; the periodic query comes later
        station.start(sim_vehicle.serve_relay, "127.0.0.1", relay.port, "255")
        assert wait_for(lambda: "255" in relay.vehicles)
        link.connect()
        assert wait_for(lambda: link.snapshot()["connection"] == "online")
        assert wait_for(lambda: link.snapshot()["last_reply"].startswith("STA G=N"))
        link.set_auto(True)
        feed(link, 2.4, angle=-45.)
        assert wait_for(lambda: station.vehicle.steer == -3)
        assert station.vehicle.gear == "D" and station.vehicle.brake == 0
    finally:
        link.close()
    assert station.vehicle.gear == "N" and station.vehicle.steer == 0 and station.vehicle.brake == 200
    assert station.vehicle.violations == [] and station.vehicle.warnings == []
