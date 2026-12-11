"""Exercise the actual smooth display configuration, including missing frames."""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.steering_wheel import SteeringWheelEstimator
from ruralav.types import VisualMotion


def smooth_estimator():
    cfg = load_config(overrides={"steering_wheel": {"sensor_csv": None, "parameters_estimated": False}})
    return SteeringWheelEstimator(cfg, "smooth_test.mp4")


def sample(est, angle, frame, fps=16, valid=True):
    speed = 10.
    yaw = math.degrees(speed / est.wheelbase * math.tan(math.radians(angle / est.ratio)))
    motion = VisualMotion(valid=valid, confidence=.95, sd_rate_deg_s=.05,
                          raw_yaw_rate_deg_s=yaw, yaw_rate_deg_s=yaw, observation_dt_s=1/fps)
    return est.update(motion, frame/fps, speed, "osd_csv_causal", speed_observation_key=frame//8)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_sixty_to_thirty_moves_in_small_steps_and_reaches_the_full_target(fps):
    est = smooth_estimator()
    for k in range(2*fps):
        previous = sample(est, 60., k, fps)
    transition = [sample(est, 30., k, fps) for k in range(2*fps, 5*fps)]
    assert all(row.valid for row in transition)
    angles = np.array([previous.angle_deg, *[row.angle_deg for row in transition]])
    assert max(abs(np.diff(angles))) <= 45./fps+1e-8
    assert max(abs(row.angle_acceleration_deg_s2) for row in transition) <= 180.+1e-8
    assert np.max(angles) <= 60.+.1 and np.min(angles) >= 30.-.1
    assert transition[-1].angle_deg == pytest.approx(30., abs=.1)
    reached = next(k/fps for k, row in enumerate(transition) if row.angle_deg <= 33.)
    assert reached < 1.2  # Smooth transition without leaving the old value stuck.
    assert transition[0].raw_angle_deg == pytest.approx(30.)


def test_alternating_sixty_thirty_is_stable_without_changing_the_average():
    est = smooth_estimator()
    rows = [sample(est, 60. if k % 2 else 30., k) for k in range(8*16)]
    angles = np.array([row.angle_deg for row in rows[4*16:]])
    assert np.std(angles) < .25
    assert np.mean(angles) == pytest.approx(45., abs=.25)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_missing_frames_do_not_create_a_catchup_jump(fps):
    est = smooth_estimator()
    last_valid = None
    missing_start = 3*fps
    missing_frames = max(1, math.ceil(.18*fps))
    recovered = False
    for k in range(5*fps):
        target = 60. if k < 2*fps else max(-30., 60.-30.*(k/fps-2.))
        missing = missing_start <= k < missing_start+missing_frames
        row = sample(est, target, k, fps, valid=not missing)
        if missing:
            assert not row.valid and math.isnan(row.angle_deg)
        elif row.valid:
            if last_valid is not None:
                # This intentionally compares with the last displayed angle,
                # including the first valid observation after the blank gap.
                assert abs(row.angle_deg-last_valid.angle_deg) <= 45./fps+1e-8
            if k == missing_start+missing_frames:
                recovered = True
            last_valid = row
    assert recovered


def test_return_to_center_remains_bounded_and_completes():
    est = smooth_estimator()
    for k in range(32):
        sample(est, 60., k)
    returned = [sample(est, 0., k) for k in range(32, 96)]
    reached = next(k/16 for k, row in enumerate(returned) if abs(row.angle_deg) <= 6.)
    assert reached <= 1.6
    assert all(-.1 <= row.angle_deg <= 60.1 for row in returned)
    assert abs(returned[-1].angle_deg) < .1
