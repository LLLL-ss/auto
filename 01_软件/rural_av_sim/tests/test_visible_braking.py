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


@pytest.mark.parametrize('low', [False, True])
@pytest.mark.parametrize('speed', [0., .2, 1.6])
def test_visibility_limited_by_nearest_current_foot_even_on_restart(speed, low):
    from ruralav.perception.surface_evidence import NearFieldGuard
    from test_camera_near_field import contact

    guard = NearFieldGuard()
    options = dict(reaction=1., decel=2.5)
    ob = contact(box=(300., 351., 322., 360.), clear_kind='low', low_profile_confirmed=low)
    ahead = contact(77, box=(310., 307., 328., 315.))
    other = replace(ob, track_id=78, in_corridor=False, box=(55., 387., 71., 398.))
    depths, _ = CAM.image_to_ground([320., 320.], [360., 419.])
    stopped = guard.update([ahead, ob, other], CAM, .875, speed, .2, **options)
    limit = guard.contact_limit_mps
    assert limit + limit**2/5. == pytest.approx(depths[0]-depths[1])
    assert stopped == (not low and speed >= limit)
    guard.update([ob], CAM, .875, 0., .4, covers={id(ob)}, **options)
    assert guard.contact_limit_mps is None
    guard.update([replace(ob, box=(300., 401., 322., 419.))], CAM, .875, 0., .6, **options)
    assert guard.contact_limit_mps == 0.
    guard.reset()
    assert guard.contact_limit_mps is None


@pytest.mark.parametrize('adapter', [False, True])
@pytest.mark.parametrize('speed, limit', [(0., .8), (.4, .8), (.7, .8), (1., .8), (0., 0.), (0., .0001)])
def test_near_contact_limits_first_pedal_command_with_or_without_adapter(adapter, speed, limit):
    from ruralav.vehicle.camera_policy import CameraFeedback
    from ruralav.vehicle.controller import DriveTarget

    cfg = load_config()
    c = VehicleController(cfg['vehicle'])
    c.engage(10.)
    c.motion, c.gear, c.steer, c.throttle = 'rolling', 'D', 0, 200
    policy = CameraPolicy(cfg, c, True)
    frame = _unconfirmed_frame(cfg, 'pending')
    frame.obstacles = []
    frame.road_guidance = replace(frame.road_guidance, restart_path_verified=True, restart_path_blocked=False)
    frame.prediction = replace(frame.prediction, raw_speed_mps=speed)
    frame.advisory = camera_decision(Advisory('SLOW'), frame.road_guidance, frame.steering_wheel_turn,
                                     visible_braking_speed_mps=limit)
    feedback = CameraFeedback(speed*3.6, 'sensor', 11.35, observed_at=11.) if adapter else None
    action = policy.evaluate(frame, DriveTarget('slow', 0, 'test'), 11.05,
                             fresh=True, outage=False, feedback=feedback)
    if speed >= limit or limit < .001:
        assert action.mode == 'coast'
    else:
        assert action.mode == 'slow' and 200 < action.throttle_floor < c.released
    c.set_target(action, 11.05)
    command = c.poll(11.07)
    assert command.kind == 'throttle' and command.value > 200
    assert command.value == (c.released if action.mode == 'coast' else action.throttle_floor)


@pytest.mark.parametrize('fault', ['clear', 'driver', 'stale', 'other', 'missing', 'camera_faster',
                                   'starting', 'blocked', 'red', 'unknown', 'veto', 'contact', 'same'])
def test_measured_passage_feedback_only_on_fresh_unobstructed_roll(fault):
    from ruralav.types import TrafficSignal
    from ruralav.vehicle.camera_policy import CameraFeedback
    from ruralav.vehicle.controller import DriveTarget

    cfg = load_config()
    c = VehicleController(cfg['vehicle'])
    c.engage(10.)
    c.motion, c.gear, c.steer = 'braked' if fault == 'starting' else 'rolling', 'D', 0
    policy = CameraPolicy(cfg, c, True)
    frame = _unconfirmed_frame(cfg, 'pending')
    frame.obstacles = []
    frame.signal = TrafficSignal(enabled=True, raw_state=fault if fault in ('red', 'unknown') else 'none')
    frame.road_guidance = replace(frame.road_guidance, restart_path_verified=fault != 'blocked',
                                 restart_path_blocked=fault == 'blocked')
    src = 'live_operator' if fault == 'driver' else 'sensor'
    frame.prediction = replace(frame.prediction, raw_speed_mps=.5 if fault == 'camera_faster' else .05,
                               speed_source=src)
    frame.advisory = camera_decision(Advisory('SLOW' if fault == 'contact' else 'CRUISE'),
                                     frame.road_guidance, frame.steering_wheel_turn, passing_low=True,
                                     visible_braking_speed_mps=.38, crosswalk=fault == 'veto')
    feedback = CameraFeedback(.18, 'can' if fault == 'other' else src, 11.35,
                              observed_at=10. if fault == 'stale' else 11.)
    action = policy.evaluate(frame, DriveTarget('slow', 0, 'test'), 11.05, fresh=fault != 'same',
                             outage=False, feedback=None if fault == 'missing' else feedback)
    assert policy._passage_feedback == (fault in ('clear', 'camera_faster'))
    if fault == 'camera_faster':
        assert action.mode == 'coast'
    if fault == 'clear':
        assert 0 < c.released-action.throttle_floor <= (c.released-c.throttle_for['slow'])*.38*3.6/9.*1.25
        slower = policy.limit_throttle(action, 1.)
        assert slower.throttle_floor > action.throttle_floor
        assert policy.limit_throttle(slower, .1) == slower
        assert policy.limit_throttle(action, 1.36).mode == 'coast'
