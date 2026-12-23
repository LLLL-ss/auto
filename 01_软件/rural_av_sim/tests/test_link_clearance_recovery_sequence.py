"""Interleave image and chassis updates around a passing vehicle, without I/O."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav.config import carla_live_vehicle, load_config
from ruralav.types import RoadGuidanceOutput, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES
from test_recover_vision_lane import _scene
from test_recovery_link_road_loss import camera_link, report
from test_roaming_modes import replay  # noqa: F401 - shared camera pipeline fixture
from test_shared_drive_reengagement import issue, submit
from test_vehicle_link import frame, fresh_camera_frame


@pytest.mark.parametrize('path', PROFILES[2:])
@pytest.mark.parametrize('verified', [False, True])
def test_standstill_reply_between_post_brake_image_and_start(path, verified, tmp_path):
    # A 380 ms old corridor arrives after another 253 ms of analysis.
    # The next picture predates brake delivery. Only the third can restart.
    link = camera_link(path, tmp_path, 'rolling', speed=9.7)
    c = link.controller
    c.throttle = 170
    f = fresh_camera_frame(54, 9.747, kmh=9.6)
    f.lane_capture_time = 9.747
    f.prediction.speed_source = 'carla_telemetry'
    f.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, observation_age_s=.38,
                                         pavement_unverified=True)
    link.update(f)
    assert issue(c, 10.).text == 'AT+Y254'
    assert issue(c, 10.122).text == 'AT+B200'
    submit(link, 10.269, 10.04, kmh=9.7)
    assert link.target.mode == 'hold'
    report(link, 8.3, tick=41)
    submit(link, 10.488, 10.24, kmh=9.7, restart=verified)
    # The speed used during analysis is still nonzero. A report of zero
    # arrives before AT+C200, while the image is still within its deadline.
    link.clock = lambda: 10.554
    report(link, 0., tick=42)
    action = issue(c, 10.575)
    if verified:
        assert action is protocol.START
    else:
        assert action is None and link.target.mode == 'hold'
        report(link, 1., tick=43)
        assert issue(c, 10.7) is None
        submit(link, 10.83, 10.6, kmh=0.)
        assert issue(c, 10.83) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('defect', ['no_road', 'disabled', 'missing_speed', 'negative_speed', 'infinite_speed',
                                    'unavailable', 'constant_assumption'])
def test_brake_release_requires_current_road_and_valid_frame_speed(path, defect, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=7.9)
    c = link.controller
    link.hold('停车等待')
    assert issue(c, 10.).text == 'AT+B200'
    link.clock = lambda: 10.3
    speed = {'missing_speed': None, 'negative_speed': -1., 'infinite_speed': math.inf}.get(defect, 7.9)
    f = fresh_camera_frame(357, 10.1, kmh=speed)
    f.lane_capture_time = 10.1
    if speed is not None:
        f.prediction.speed_source = 'carla_telemetry' if carla_live_vehicle(link.options) else 'live_operator'
    if defect in ('unavailable', 'constant_assumption'):
        f.prediction.speed_source = defect
    if defect != 'no_road':
        f.road_guidance = RoadGuidanceOutput(enabled=defect != 'disabled', valid=True, vehicle_anchored=True,
                                             restart_path_verified=True)
    link.update(f)
    assert issue(c, 10.3) is None and link.target.mode == 'hold'
    submit(link, 10.52, 10.34, kmh=7.9)
    assert issue(c, 10.52) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('state,color', [('WAIT', 'unknown'), ('STOP', 'red'), ('STOP', 'yellow')])
def test_signal_on_first_braking_image_survives_obstacle_and_occlusion(path, state, color, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=7.9)
    c = link.controller
    submit(link, 10., 9.9, TrafficSignal(state=color, raw_state=color), state=state, kmh=7.9)
    action = issue(c, 10.)
    assert action.text == ('AT+B1' if state == 'STOP' else 'AT+B200')
    green = TrafficSignal(state='green', raw_state='green')
    simulated = carla_live_vehicle(link.options)
    starts = []
    for tick in range(1, 49):
        now = 10. + tick / 8.
        if simulated:
            link.clock = lambda: now
            report(link, 0., tick=40+tick)
        # A green while the lead still occupies the road cannot release the
        # signal wait. More than the entire emergency delay then elapses.
        submit(link, now, now-.08, green if tick == 1 or tick >= 25 else None,
               state='WAIT' if tick == 1 else 'CRUISE', kmh=0. if simulated else 7.9)
        command = issue(c, now)
        if tick < 25:
            # A datagram transport repeats its emergency brake.
            assert command is None or (state == 'STOP' and command is protocol.EMERGENCY_STOP)
        if command is protocol.START:
            starts.append(tick)
    assert len(starts) == 1 and starts[0] >= 25


@pytest.mark.parametrize('path', PROFILES[1:])
def test_clear_lane_after_obstacle_reaches_one_restart_with_adjacent_car_still_visible(path, replay, tmp_path):
    # Synthetic detector measurements; run the real road, steering, advisory
    # and protocol state machines. The side car never leaves the picture.
    image, road, side = _scene(1)
    mask = cv2.resize(road.astype(np.float32), (320, 240), interpolation=cv2.INTER_NEAREST)
    flank = [(side.track_id, side.cls, side.score, side.box)]
    blocking = (234, 'car', .98, (271., 222., 370., 368.))
    exposures = [(image, [blocking, *flank], 'none')] * 6 + [(image, flank, 'none')] * 28
    link = camera_link(path, tmp_path, 'rolling', speed=7.9)
    c = link.controller
    c.throttle = 170
    simulated = carla_live_vehicle(link.options)
    trace = replay(path, mask, exposures, speed_kmh=0. if simulated else 7.9)
    assert trace[0].advisory.state == 'STOP'
    assert all(f.advisory.state in ('STOP', 'WAIT') for f in trace[:13])
    assert trace[13].advisory.state == 'CRUISE' and trace[13].road_guidance.restart_path_verified
    actions = []
    for i, result in enumerate(trace):
        now = 83.625 + result.t_s
        link.clock = lambda: now
        if simulated:
            report(link, 0. if c.motion != 'rolling' else 7.9, tick=5233+i)
        link.update(replace(result, frame_idx=357+i, lane_capture_time=now-.19))
        command = issue(c, now)
        if command is not None:
            actions.append((result.t_s, command))
    assert actions[0] == (0., protocol.EMERGENCY_STOP)
    assert [cmd for t, cmd in actions if cmd.kind in ('gear', 'start')] == [
        protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START]
    first_gear = next(t for t, cmd in actions if cmd is protocol.GEAR_NEUTRAL)
    assert first_gear >= trace[13].t_s + c.resume_delay and c.motion == 'rolling'


def test_recorded_zero_stays_braked_after_clearance_until_the_recorded_car_moves(tmp_path):
    now = 0.
    link = VehicleLink(load_config(), DryRunTransport(), log_dir=tmp_path, clock=lambda: now)
    link.connection = 'dry_run'
    link.set_auto(True)
    c = link.controller
    c.motion, c.gear, c.throttle, c.steer = 'rolling', 'D', 170, 0
    actions = []
    for tick in range(48):
        now = tick / 8.
        state = 'STOP' if tick < 4 else 'WAIT' if tick < 12 else 'CRUISE'
        link.update(frame(357+tick, now, state, kmh=7.9 if tick == 0 or tick >= 32 else 0.))
        command = issue(c, now)
        if command is not None:
            actions.append((tick, command))
    assert actions[0] == (0, protocol.EMERGENCY_STOP)
    assert all(cmd is protocol.EMERGENCY_STOP for tick, cmd in actions if tick < 32)
    assert [cmd for _, cmd in actions if cmd.kind in ('gear', 'start')] == [
        protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START]
