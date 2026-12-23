"""Replay camera observations through the actual planner, link, AT controller and receiver."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav import config, live
from ruralav.carla_session import CAMERA_URL, client_profile
from ruralav.perception.obstacles import assign_zones
from ruralav.pipeline import _anchor_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.speed import SpeedSource
from ruralav.types import (FrameResult, Obstacle, PredictionOutput, RoadGeometry, RoadGuidanceOutput,
                           SteeringOutput, StopTarget, TrafficSignal, VehicleTurn)
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport


ROOT = Path(__file__).resolve().parents[3]
SIM = tuple(ROOT / '09_模拟软件' / 'CARLA' / client_profile(*flags)
            for flags in ((False, False), (True, False), (True, True)))
PROFILES = (None, config.LIVE_VEHICLE_CONFIG, *SIM)
BRAKE = ['AT+Y254', 'AT+B200']
ACCELERATE = ['AT+C200', 'AT+Y190', 'AT+Y180', 'AT+Y170']


@pytest.fixture
def _fixed_test_throttle():
    # This test needs the shipped defaults. The global timing fixture changes
    # only the base config, leaving each simulator's explicit overrides intact.
    pass


def _profile(path):
    cfg = live.live_config(config.load_config(path), {'speed_kmh': 7., 'pipelined': False})
    source = CAMERA_URL if config.carla_live_vehicle(cfg['vehicle']) else 0
    return config.apply_camera_profile(cfg, live.session_name(cfg['live'], source))[0]


def _reply(link, frame, server=None):
    line = server.status_line() if server else 'STA G=N Y=254 X=200 T=M UPPER=1 CTRL=NET SER=SIM'
    if config.carla_live_vehicle(link.options):
        # Supply a stopped sample before starting and after each brake. The
        # operator input on cameras without telemetry remains a 7 km/h setting.
        kmh = 7 if server and server.motion == 'rolling' else 0
        line += f' CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME={frame} VTL=14 V={kmh}'
    link._consume_reply(line, visible=False)


@pytest.mark.parametrize('path', SIM, ids=lambda path: path.stem)
def test_camera_profiles_handle_missing_status_replies_consistently(path):
    """All simulator profiles poll the same camera adapter at 5 Hz."""
    now = 0.
    transport = DryRunTransport()
    transport.kind = 'tcp'  # exercise online reply handling without a socket
    link = VehicleLink(_profile(path), transport, clock=lambda: now)
    _reply(link, 1)
    link.set_auto(True)
    states = []
    for now in (.2, .4, .6, 1.6):
        link._consume_reply('', visible=False, query_completed=True)
        states.append((link.connection, link.controller.engaged))
    assert states == [('online', True)] * 3 + [('lost', False)]


def _deliver(server, command):
    """Drain the real receiver synchronously in place of the serial thread."""
    from vserver import rules

    lines, tail = rules.split_lines(command.wire)
    assert lines == [command.text] and not tail
    errors = []
    server.handle_line(lines[0], 'offline', errors.append)
    assert not errors
    if server._estop:
        accepted, server._estop = rules.ESTOP, None
    else:
        accepted, _ = server.queue.popleft()
    server._apply(accepted)
    return accepted.text


@pytest.mark.parametrize('path', PROFILES, ids=lambda path: path.stem if path else 'gui')
def test_side_pass_red_wait_green_restart_and_cut_in_reach_the_at_receiver(path, monkeypatch):
    """Only the physical I/O and upstream image measurements are replaced."""
    monkeypatch.syspath_prepend(str(ROOT / '车载服务端'))
    from vserver import settings
    from vserver.core import VehicleServer

    cfg = _profile(path)
    simulated = config.carla_live_vehicle(cfg['vehicle'])
    now = 0.

    def clock():
        return now

    link = VehicleLink(cfg, DryRunTransport(), clock=clock)
    speed = SpeedSource(cfg)
    fsm = AdvisoryFSM(cfg)
    server_cfg = deepcopy(settings.DEFAULTS)
    server_cfg['serial']['simulate'] = simulated
    server_cfg['network']['allow_upper_machine'] = True
    if simulated:
        server_cfg['network'].update(host='127.0.0.1', tcp_port=28002)
    monkeypatch.setattr(VehicleServer, '_open_log', lambda self: None)
    server = VehicleServer(server_cfg, SimpleNamespace(connected=True), clock=clock, carla=simulated)
    _reply(link, 0, server)
    link.set_auto(True)
    road = RoadGeometry(status='ok', confidence=.95)
    guidance = RoadGuidanceOutput(enabled=True, valid=True, vehicle_anchored=True,
                                  polygon_px=np.array([[220., 460.], [280., 255.], [360., 255.], [420., 460.]]))
    turn = VehicleTurn(valid=True, source=CorridorSteeringEstimator.SOURCE, measurement_kind='suggested',
                       angle_deg=0., filter_target_deg=0., steering_ratio=15.)
    tick = 0

    def run(count, color='none', *, angle=0., cut_in=False, age=0.):
        nonlocal now, tick
        received = []
        steering = replace(turn, filter_target_deg=angle)
        for _ in range(count):
            tick += 1
            now = tick / 8
            _reply(link, tick, server)
            if simulated:
                status = link._fresh_carla_status()
                speed.set_carla_speed(status.speed_kmh, status.frame)
            mps, source = speed.observed_at(now)
            obstacles = [Obstacle(1, 'car', .95, (0., 210., 145., 360.), x_m=2.),
                         Obstacle(2, 'car', .95, (310. if cut_in else 495., 210., 630., 360.), x_m=2.)]
            assign_zones(obstacles, None, 240., 480, .2, .55, parametric=True)
            _anchor_obstacles(obstacles, guidance, None, None, None, None, None, set())
            signal = TrafficSignal(state=color, raw_state=color)
            if color == 'red':
                signal.stop, signal.stop_measured = StopTarget('stop_line', 1.), True
            advice = fsm.update(road, obstacles, now, True, signal, mps, corridor_verified=True)
            result = FrameResult(tick, now, road, SteeringOutput(), obstacles=obstacles, calibrated=True,
                                 advisory=advice, signal=signal, road_guidance=guidance, steering_wheel_turn=steering,
                                 lane_capture_time=now - age,
                                 prediction=PredictionOutput(raw_speed_mps=mps, speed_source=source))
            link.update(result)
            command = link.controller.poll(now)
            if command is None:
                continue
            link.transport.send(command)
            link.controller.sent(now)
            if command.kind != 'status':
                received.append(_deliver(server, command))
        return received

    start = run(36)
    assert link.target.mode == 'cruise' and server.motion == 'rolling'
    assert start == BRAKE + ['AT+B249', 'AT+TM', 'AT+D249'] + ACCELERATE
    # Keep the display at zero. Only the filtered camera target should steer.
    scale = cfg['vehicle']['steering']['units_per_front_wheel_deg']
    for angle, side in ((15., 'L'), (-15., 'R')):
        assert run(10, angle=angle)[-1].startswith('AT+T' + side)
        assert server.steer / scale == pytest.approx(angle / turn.steering_ratio, abs=.5 / scale)
    assert run(10)[-1] == 'AT+TM'
    assert run(5, 'red') == BRAKE
    assert run(6) == [] and link.target.mode == 'hold' and server.motion == 'braked'
    assert run(22, 'green') == ACCELERATE
    # Fresh status replies alone cannot keep the vehicle moving on old imagery.
    assert run(5, 'green', age=1.) == BRAKE
    assert run(22, 'green') == ACCELERATE
    assert run(1, 'green', cut_in=True) == ['AT+B1']
    assert link.target.mode == 'estop' and server.motion == 'estop'
