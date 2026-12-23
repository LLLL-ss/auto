"""Exercise signal and obstacle clearance at the shared camera-to-AT boundary."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGuidanceOutput, StopTarget, TrafficSignal
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_vehicle_link import fresh_camera_frame


@pytest.fixture(params=PROFILES, ids=lambda path: path.stem if path else 'camera')
def driving_camera(request, tmp_path):
    cfg = profile(request.param)
    cfg['vehicle']['transport']['dry_run'] = True
    carla = carla_live_vehicle(cfg['vehicle'])
    now = 0.
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: now, log_dir=tmp_path)
    fsm = AdvisoryFSM(cfg)
    controller = link.controller
    guide = RoadGuidanceOutput(enabled=True, valid=True, source='painted_lane', vehicle_anchored=True,
                               restart_path_verified=True, target_x_m=7., target_y_m=0., confidence=.95,
                               polygon_ground=np.array([[2., -1.], [7., -1.], [7., 1.], [2., 1.]]))

    def feedback(kmh):
        status = 'STA G=D Y=200 X=0 T=M UPPER=1 CTRL=NET'
        if carla:
            status += f' SER=SIM CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none VTL=14 V={kmh} FRAME={int(8*now)}'
        link._consume_reply(status, visible=False)

    def run(count, signal=None, *, lead=False, stale=False):
        nonlocal now
        commands = []
        for _ in range(count):
            now += .125
            rolling = controller.motion == 'rolling'
            # The exposure sees 2 m/s. New telemetry at 2.5 m/s raises the
            # stopping distance from 4.3 to 5.25 m. The operator setting on
            # a live camera cannot establish a measured stopping distance.
            feedback(9. if rolling else 0.)
            speed = 2. if rolling or not carla else 0.
            frame = fresh_camera_frame(int(now*8), now, kmh=speed*3.6)
            frame.calibrated = True
            frame.lane_capture_time = now - (1. if stale else .08)
            frame.road.status = 'ok'
            frame.road_guidance = replace(guide, speed_mps=speed)
            frame.prediction.speed_source = 'carla_telemetry' if carla else 'live_operator'
            frame.signal = signal or TrafficSignal()
            if lead:
                frame.obstacles = [Obstacle(1, 'truck', .9, (190., 145., 452., 357.), distance_m=3.6,
                                            distance_forward_m=3.6, distance_lateral_m=.1,
                                            distance_source='ground_depth_fused', distance_status='measured')]
            frame.advisory = fsm.update(frame.road, frame.obstacles, now, True, frame.signal, speed,
                                        corridor_verified=True)
            link.update(frame)
            command = controller.poll(now)
            if command:
                controller.sent(now)
                if command.kind != 'status':
                    commands.append(command.text)
        return commands

    feedback(0.)
    link.set_auto(True)
    assert 'AT+C200' in run(24)
    return link, fsm, run


@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_stop_from_speed_recheck_requires_green_and_a_clear_lane(driving_camera, color):
    link, fsm, run = driving_camera
    stop = TrafficSignal(state=color, raw_state=color, stop=StopTarget('stop_line', 5.), stop_measured=True)
    assert run(2, stop) == ['AT+Y254', 'AT+B200']
    assert fsm.state == 'SLOW' and link.controller.motion == 'braked'
    assert run(12) == []  # The lamp is occluded throughout the end of braking.
    green = TrafficSignal(state='green', raw_state='green')
    assert run(2, green, stale=True) == []
    assert run(1) == []
    assert run(3, green, lead=True) == []
    assert run(7, green) == []
    assert run(1) == []  # A green seen only during a queue cannot authorize a start.
    assert fsm.state == 'CRUISE' and link.target.mode == 'hold'
    assert run(1, green) == ['AT+C200']


def test_lead_without_a_signal_restarts_after_eight_clear_frames(driving_camera):
    link, _, run = driving_camera
    assert run(3, lead=True) == ['AT+Y254', 'AT+B200']
    assert run(7) == []
    assert run(1) == ['AT+C200']
    assert link.controller.motion == 'rolling'


def test_distant_line_allows_coasting_only_with_measured_speed(driving_camera):
    link, fsm, run = driving_camera
    red = TrafficSignal(state='red', raw_state='red', stop=StopTarget('stop_line', 10.), stop_measured=True)
    commands = run(2, red)
    assert fsm.state == 'SLOW'
    if carla_live_vehicle(link.options):
        assert commands == ['AT+Y254'] and link.target.mode == 'coast'
    else:
        assert commands == ['AT+Y254', 'AT+B200'] and link.target.mode == 'hold'
