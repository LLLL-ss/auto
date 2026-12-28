"""A short display hold while rolling must not release a brake."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.types import RoadGuidanceOutput
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_local_cruise import road_image
from test_roaming_modes import replay  # noqa: F401 - the full pipeline fixture
from test_vehicle_link import fresh_camera_frame


def report(link, speed, tick=40):
    link._consume_reply(f'STA G=D Y=254 X=0 T=M V={speed} SER=SIM UPPER=1 CTRL=NET '
                        f'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME={tick} VTL=14', visible=False)


def camera_link(path, tmp_path, motion='braked', speed=0.):
    link = VehicleLink(profile(path), DryRunTransport(), log_dir=tmp_path, clock=lambda: 10.)
    if carla_live_vehicle(link.options):
        report(link, speed)
    else:
        link.connection = 'dry_run'
    link.set_auto(True)
    c = link.controller
    c.motion, c.gear, c.throttle, c.steer = motion, 'D', 254, 0
    return link


@pytest.mark.parametrize('path', PROFILES[1:])
def test_black_exposure_does_not_restart_on_old_painted_lane(replay, path, tmp_path):
    mask = np.ones((240, 320), np.float32)
    mask[:121] = 0
    road = np.minimum(road_image(), 150)

    def exposures():
        for _ in range(8):
            yield road, (), 'none'
        mask[:] = 0
        for _ in range(2):
            yield np.full_like(road, 35), (), 'none'

    trace = replay(path, mask, exposures(), speed_kmh=9.)
    assert trace[7].road_guidance.valid and trace[7].steering_wheel_turn.valid
    for frame in trace[8:]:
        link = camera_link(path, tmp_path)
        link.update(replace(frame, lane_capture_time=9.9))
        command = link.controller.poll(10.)
        assert command is None or command.kind == 'status'
        assert link.target.mode == 'hold'


def sample(*, age=.228, unverified=True, idx=1):
    frame = fresh_camera_frame(idx, idx*.228, kmh=9.)
    frame.lane_capture_time = 9.9
    frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, source='painted_lane',
                                             observation_age_s=age, pavement_unverified=unverified)
    return frame


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('motion', ['unknown', 'braked', 'estop'])
@pytest.mark.parametrize('age,unverified', [(0., True), (.228, False)])
def test_either_unverified_or_old_pavement_blocks_restart_until_new_frame(path, motion, age,
                                                                        unverified, tmp_path):
    link = camera_link(path, tmp_path, motion, speed=9.)
    link.update(sample(age=age, unverified=unverified))
    assert link.target.mode == 'hold' and link.target.steer_units is None
    # Reanalysing the same exposure under a new ID cannot clear the veto.
    link.update(sample(age=0., unverified=False, idx=2))
    assert link.target.mode == 'hold'
    link.update(replace(sample(age=0., unverified=False, idx=3), lane_capture_time=9.98))
    assert link.target.mode == 'cruise'
    if motion == 'braked':
        assert link.controller.poll(10.) is protocol.START


def test_stopped_feedback_during_a_display_hold_vetoes_more_drive(tmp_path):
    link = camera_link(PROFILES[-1], tmp_path, 'rolling', speed=9.)
    link.update(sample())
    assert link.target.mode == 'cruise' and link.target.valid_until == pytest.approx(10.272)
    report(link, 0., tick=41)
    assert link.target.mode == 'hold'
    assert link.controller.poll(10.).kind == 'brake'
    link.controller.sent(10.)
    report(link, 9., tick=42)
    assert link.target.mode == 'hold'


def test_rolling_command_with_stopped_telemetry_cannot_use_held_paint(tmp_path):
    link = camera_link(PROFILES[-1], tmp_path, 'rolling')
    link.update(sample())
    assert link.target.mode == 'hold' and link.controller.poll(10.).kind == 'brake'


def test_brake_not_yet_acknowledged_cannot_restart_on_buffered_paint(tmp_path):
    link = camera_link(PROFILES[1], tmp_path, 'rolling')
    link.hold('停车')
    assert link.controller.poll(9.8).kind == 'brake'
    link.update(sample())
    link.controller.sent(9.85)
    command = link.controller.poll(10.)
    assert command is None or command.kind == 'status'


@pytest.mark.parametrize('path', PROFILES)
def test_display_grace_is_only_for_a_rolling_vehicle_and_cannot_extend_the_deadline(path, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=7.)
    link.update(sample(age=.456))
    assert link.target.mode == 'cruise'
    assert link.target.valid_until == pytest.approx(10.044)
    assert link.controller.poll(10.05).kind == 'brake'


def test_held_paint_does_not_mask_a_new_stop_advisory(tmp_path):
    link = camera_link(PROFILES[1], tmp_path)
    frame = sample()
    frame.advisory.state = 'STOP'
    link.update(frame)
    assert link.controller.poll(10.) is protocol.EMERGENCY_STOP


@pytest.mark.parametrize('order', ['before', 'after', 'still_rolling', 'clear'])
def test_standstill_during_analysis_of_rolling_only_obstacle(tmp_path, order):
    link = camera_link(PROFILES[-1], tmp_path, 'rolling', speed=4.6)
    frame = sample(age=0., unverified=False)
    frame.prediction.raw_speed_mps = 1.278
    frame.advisory.state = 'SLOW'
    frame.road_guidance.restart_path_blocked = order != 'clear'
    frame.road_guidance.restart_path_verified = order == 'clear'
    if order == 'before':
        report(link, 0., tick=41)
    link.update(frame)
    if order in ('after', 'clear'):
        assert link.target.mode == 'slow'
        report(link, 0., tick=41)
    if order in ('before', 'after'):
        assert link.target.mode == 'hold'
        assert link.controller.poll(10.) == protocol.brake(link.controller.hold_brake)
    else:
        assert link.target.mode == 'slow'
        assert link.controller.poll(10.).kind == 'throttle'
