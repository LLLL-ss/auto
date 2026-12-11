"""Changing bends recover from current unoccluded flow, without renewing holds."""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.motion import VisualMotionTracker
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.types import VisualMotion
from test_motion_occlusion_mask import scene
from test_wiper_steering_stability import make_predictor, observation


@pytest.mark.parametrize("sign", [-1., 1.])
def test_changing_two_mode_bend_reacquires_after_a_short_missing_interval(sign):
    pred = make_predictor()
    wheel = CorridorSteeringEstimator(load_config())
    pred.predict(observation(14.*sign), 6., "sensor", t_s=1.)
    pred.predict(VisualMotion(), 6., "sensor", t_s=1.0625, wiper_active=True)
    weak = observation(14.*sign)
    weak.confidence = .4
    pred.predict(weak, 6., "sensor", t_s=1.125)
    rows = []
    for k, rate in enumerate([26., 12., 24., 20., 10., 18., 9., 16., 8., 14., 7.]):
        t = 1.1875+k/16.
        current, pixels = pred.predict(observation(sign*rate), 6., "sensor", t_s=t,
                                       wiper_active=True)
        rows.append(current)
        if k >= 2:
            assert current.valid and pixels is not None
            if current.source == "constant_speed_yaw":
                assert current.motion_observation_age_s == 0.
                assert current.motion_observation_status == "observed"
            else:
                assert current.source == "wiper_short_motion_prediction"
                assert 0 < current.motion_observation_age_s <= .18
            assert wheel.update(current, t).valid
            assert np.sign(current.yaw_rate_deg_s) == sign
    assert not rows[0].valid and not rows[1].valid
    assert rows[2].source == "constant_speed_yaw"
    assert sum(row.source == "constant_speed_yaw" for row in rows[2:]) >= 7
    assert abs(rows[-1].yaw_rate_deg_s) < abs(rows[2].yaw_rate_deg_s)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_repeated_same_sign_spikes_cannot_form_a_new_turn_mode(sign):
    pred = make_predictor()
    for k in range(17):
        pred.predict(observation(sign*12.), 6., "sensor", t_s=k/16.)
    for k in range(1, 17):
        raw = sign*(40. if k % 2 else 12.)
        current, _ = pred.predict(observation(raw), 6., "sensor", t_s=1.+k/16., wiper_active=True)
        assert current.valid
        assert current.yaw_rate_deg_s == pytest.approx(sign*12.)
        assert current.motion_observation_status == ("occlusion_rejected" if k % 2 else "observed")


def test_a_single_new_moderate_spike_cannot_borrow_old_samples_for_consensus():
    pred = make_predictor()
    for k in range(20):
        pred.predict(observation(12.), 6., "sensor", t_s=k/16., wiper_active=k >= 16)
    current, _ = pred.predict(observation(18.), 6., "sensor", t_s=20/16., wiper_active=True)
    assert current.source == "wiper_short_motion_prediction"
    assert current.yaw_rate_deg_s == pytest.approx(12.)


def test_missing_intervals_cannot_accumulate_a_fresh_motion_consensus():
    pred = make_predictor()
    pred.predict(observation(12.), 6., "sensor", t_s=1.)
    for k in range(1, 13):
        m = observation(28.) if k % 2 else VisualMotion()
        current, _ = pred.predict(m, 6., "sensor", t_s=1.+k/16., wiper_active=True)
        if k >= 3:
            assert not current.valid
        assert pred.last_observation_t == 1.


@pytest.mark.parametrize("yaw_step", [-.028, .028])
def test_shallow_masked_flow_reacquires_a_large_turn_from_real_image_matches(yaw_step):
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    rows = []
    for k in range(9):
        image, mask = render(k, yaw_step, blade=k >= 3)
        rows.append(tracker.update(image, k/16., occlusion_mask=mask))
    supported = [m for m in rows[3:] if m.valid]
    assert len(supported) >= 4
    truth = math.degrees(yaw_step)*16.
    assert max(abs(m.raw_yaw_rate_deg_s-truth) for m in supported) < 1.
    assert all(m.n_inliers >= 30 and m.points_px is not None for m in supported)
    lost = tracker.update(np.zeros_like(image), 9/16., occlusion_mask=mask)
    assert not lost.valid and math.isnan(lost.raw_yaw_rate_deg_s)
