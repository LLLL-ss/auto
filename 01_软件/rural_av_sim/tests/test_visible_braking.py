"""The camera footprint limits propulsion without becoming a motion permit."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.surface_evidence import visible_braking_speed
from ruralav.planning.camera_decision import camera_decision
from ruralav.types import Advisory
from ruralav.vehicle.camera_policy import CameraPolicy
from ruralav.vehicle.controller import VehicleController
from test_surface_observation_flow import CAM, _submit, _unconfirmed_frame


@pytest.mark.parametrize('reaction, decel', [(1., 2.5), (.5, 1.), (0., 4.)])
def test_stopping_budget_ends_at_the_visible_road(reaction, decel):
    speed = visible_braking_speed(CAM, 240., .30, .875, reaction, decel)
    depth, _ = CAM.image_to_ground([320., 320.], [312., 419.])
    assert speed*reaction+speed**2/(2*decel) == pytest.approx(depth[0]-depth[1])
    assert visible_braking_speed(CAM, 240., .30, .82, reaction, decel) < speed
    assert visible_braking_speed(CAM, 240., .34, .875, reaction, decel) < speed
    assert visible_braking_speed(CAM, 240., .30, .875, reaction+.2, decel) < speed


@pytest.mark.parametrize('cam, horizon, mid, bottom, decel', [
    (None, 240., .3, .875, 2.), (replace(CAM, calibrated=False), 240., .3, .875, 2.),
    (CAM, math.nan, .3, .875, 2.), (CAM, 240., .3, .6, 2.), (CAM, 240., .3, .875, 0.),
    (CAM, 240., .3, np.nan, 2.), (CAM, 240., 1., .875, 2.)])
def test_no_invented_distance(cam, horizon, mid, bottom, decel):
    assert visible_braking_speed(cam, horizon, mid, bottom, 1., decel) is None


@pytest.mark.parametrize('mode', ['CRUISE', 'SLOW', 'WAIT', 'STOP'])
def test_speed_feedback_only_tightens_the_current_target(mode):
    cfg = load_config()
    c = VehicleController(cfg['vehicle'])
    c.engage(10.)
    c.motion, c.gear, c.steer, c.throttle = 'rolling', 'D', 0, 170
    policy = CameraPolicy(cfg, c, True)
    frame = _unconfirmed_frame(cfg, 'pending')
    frame.obstacles = []
    frame.road_guidance = replace(frame.road_guidance, restart_path_verified=True, restart_path_blocked=False)
    frame.prediction = replace(frame.prediction, raw_speed_mps=1.6)
    frame.advisory = camera_decision(Advisory(mode), frame.road_guidance, frame.steering_wheel_turn,
                                     visible_braking_speed_mps=2.)
    target = _submit(cfg, policy, frame)
    if mode in ('WAIT', 'STOP'):
        assert target.mode in ('hold', 'estop')
        assert policy.limit_throttle(target, 9.) is target
        return
    assert c.throttle_for[target.mode] < target.throttle_floor < c.released
    assert policy.limit_throttle(target, 4.) == target
    step = c.poll(11.1)
    assert step.kind == 'throttle' and step.value == target.throttle_floor
    coast = policy.limit_throttle(target, 7.3)
    assert coast.mode == 'coast' and coast.valid_until == target.valid_until
    assert coast.steer_units == target.steer_units
    assert policy.limit_throttle(coast, 1.) is coast
