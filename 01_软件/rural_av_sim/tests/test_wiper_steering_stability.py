"""Occlusion transients cannot masquerade as measured steering changes.

These tests use known constant-turn motion to distinguish suppression of an
isolated bad observation from loss of a genuine sustained manoeuvre.
"""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.prediction import MotionPredictor, constant_turn
from ruralav.types import PredictionOutput, VisualMotion


FPS = [10, 16, 30, 60]


def make_predictor(**options):
    cfg = load_config(overrides={"prediction": options})
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., .05, 0., 1.5, True)
    return MotionPredictor(cfg, cam)


def observation(rate=12., fps=16):
    return VisualMotion(valid=True, confidence=.95, raw_yaw_rate_deg_s=rate,
                        yaw_rate_deg_s=rate, sd_rate_deg_s=.05,
                        observation_dt_s=1/fps)


def prime(pred, fps, rate=12.):
    for k in range(fps + 1):
        result, _ = pred.predict(observation(rate, fps), 10., "sensor", t_s=k/fps)
    return result


def corridor_prediction(angle, guard=False):
    curvature = math.tan(math.radians(angle/15.))/2.7
    yaw = math.degrees(10.*curvature)
    times = np.linspace(0., 2.5, 501)
    center, theta = constant_turn(10., yaw, times)
    normal = np.column_stack((-np.sin(theta), np.cos(theta)))
    polygon = np.vstack((center+normal, (center-normal)[::-1]))
    return PredictionOutput(valid=True, source="constant_speed_yaw", speed_mps=10.,
                            yaw_rate_deg_s=yaw, confidence=.95,
                            center_ground=center, polygon_ground=polygon,
                            wiper_guard_active=guard)


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("spike", [-12., 0., 40.])
def test_one_occluded_bad_frame_does_not_bend_a_constant_turn(fps, spike):
    pred = make_predictor()
    baseline = prime(pred, fps)
    raw = observation(spike, fps)
    guarded, _ = pred.predict(raw, 10., "sensor", t_s=1.+1/fps, wiper_active=True)
    assert guarded.valid
    assert guarded.wiper_guard_active
    assert guarded.source == "wiper_short_motion_prediction"
    assert guarded.motion_observation_status == "occlusion_rejected"
    assert guarded.motion_observation_age_s == pytest.approx(1/fps)
    assert guarded.yaw_rate_deg_s == pytest.approx(baseline.yaw_rate_deg_s)
    # Rejection is a prediction decision; the original motion observation is
    # retained for diagnostics, with its validity and literal value untouched.
    assert raw.valid and raw.raw_yaw_rate_deg_s == spike
    assert raw.yaw_rate_deg_s == spike and raw.confidence == .95
    for k in range(2, max(4, round(.35*fps))):
        restored, _ = pred.predict(observation(12., fps), 10., "sensor", t_s=1.+k/fps)
        assert restored.valid
        assert restored.yaw_rate_deg_s == pytest.approx(12., abs=.05)


@pytest.mark.parametrize("fps", FPS)
def test_single_clear_zero_cannot_be_mistaken_for_a_completed_turn(fps):
    pred = make_predictor()
    prime(pred, fps)
    zero, _ = pred.predict(observation(0., fps), 10., "sensor", t_s=1.+1/fps)
    back, _ = pred.predict(observation(12., fps), 10., "sensor", t_s=1.+2/fps)
    assert zero.valid and back.valid
    assert zero.yaw_rate_deg_s == pytest.approx(12., abs=.05)
    assert back.yaw_rate_deg_s == pytest.approx(12., abs=.05)


@pytest.mark.parametrize("fps", FPS)
def test_sustained_clear_zero_still_returns_within_two_tenths(fps):
    pred = make_predictor()
    prime(pred, fps)
    for k in range(1, math.ceil(.20*fps)+1):
        result, _ = pred.predict(observation(0., fps), 10., "sensor", t_s=1.+k/fps)
    assert result.valid
    assert abs(result.yaw_rate_deg_s) <= .25


@pytest.mark.parametrize("fps", FPS)
def test_first_clear_frame_after_a_blade_is_still_guarded(fps):
    pred = make_predictor()
    prime(pred, fps)
    pred.predict(observation(12., fps), 10., "sensor", t_s=1.+1/fps, wiper_active=True)
    result, _ = pred.predict(observation(0., fps), 10., "sensor", t_s=1.+2/fps)
    assert result.valid and result.wiper_guard_active
    assert result.source == "wiper_short_motion_prediction"
    assert result.yaw_rate_deg_s == pytest.approx(12., abs=.05)
    assert result.motion_observation_age_s == pytest.approx(1/fps)


@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("target", [-12., 0., 24.])
def test_real_sustained_motion_is_not_frozen_by_wiper_protection(fps, target):
    pred = make_predictor()
    prime(pred, fps)
    for k in range(1, 2*fps+1):
        result, _ = pred.predict(observation(target, fps), 10., "sensor", t_s=1.+k/fps,
                                 wiper_active=True)
    assert result.valid and result.wiper_guard_active
    assert result.source == "constant_speed_yaw"
    assert result.motion_observation_status == "observed"
    assert result.motion_observation_age_s == 0.
    assert result.yaw_rate_deg_s == pytest.approx(target, abs=.30)


@pytest.mark.parametrize("fps", FPS)
def test_occlusion_prediction_expires_without_refreshing_its_own_age(fps):
    pred = make_predictor(wiper_bridge_max_age_s=.18)
    prime(pred, fps)
    valid_ages = []
    for k in range(1, math.ceil(.40*fps)+1):
        result, pixels = pred.predict(VisualMotion(), 10., "sensor", t_s=1.+k/fps,
                                      wiper_active=True)
        if k/fps <= .18+1e-9:
            assert result.valid and pixels is not None
            assert result.source == "wiper_short_motion_prediction"
            assert result.motion_observation_age_s == pytest.approx(k/fps)
            valid_ages.append(result.motion_observation_age_s)
        else:
            assert not result.valid and pixels is None
    assert valid_ages and valid_ages == sorted(set(valid_ages))


def test_alternating_rejected_innovations_cannot_refresh_a_trusted_anchor():
    pred = make_predictor(wiper_bridge_max_age_s=.18)
    prime(pred, 16)
    for k in range(1, 9):
        raw = observation(0. if k % 2 else 40.)
        result, pixels = pred.predict(raw, 10., "sensor", t_s=1.+k/16,
                                      wiper_active=True)
        assert raw.valid
        assert result.motion_observation_status == "occlusion_rejected"
        if k <= 2:
            assert result.valid
            assert result.motion_observation_age_s == pytest.approx(k/16)
            assert result.yaw_rate_deg_s == 12.
        else:
            assert not result.valid and pixels is None


@pytest.mark.parametrize("fps", FPS)
def test_small_oscillating_occlusion_noise_is_reduced_without_changing_turn_gain(fps):
    protected, clear = make_predictor(), make_predictor()
    prime(protected, fps)
    prime(clear, fps)
    guarded_rates, clear_rates = [], []
    for k in range(1, 3*fps+1):
        raw = 12.+(.4 if k % 2 else -.4)
        a, _ = protected.predict(observation(raw, fps), 10., "sensor", t_s=1.+k/fps,
                                  wiper_active=True)
        b, _ = clear.predict(observation(raw, fps), 10., "sensor", t_s=1.+k/fps)
        assert a.valid and b.valid
        if k > fps:
            guarded_rates.append(a.yaw_rate_deg_s)
            clear_rates.append(b.yaw_rate_deg_s)
    assert np.std(guarded_rates) < .70*np.std(clear_rates)
    assert np.mean(guarded_rates) == pytest.approx(12., abs=.10)


@pytest.mark.parametrize("fps", FPS)
def test_guarded_return_uses_the_smooth_profile_instead_of_fast_release(fps):
    cfg = load_config()
    est = CorridorSteeringEstimator(cfg)
    before = est.update(corridor_prediction(60.), 0.)
    assert before.valid
    for k in range(1, 2*fps+1):
        current = est.update(corridor_prediction(0., guard=True), k/fps)
        assert current.valid
        assert abs(current.angle_deg-before.angle_deg) <= 45./fps+1e-7
        assert abs(current.angle_rate_deg_s) <= 45.+1e-7
        assert abs(current.angle_acceleration_deg_s2) <= 180.+1e-7
        before = current
    assert abs(current.angle_deg) < .5


def test_repeated_osd_row_cannot_confirm_its_own_speed_jump():
    pred = make_predictor()
    prime(pred, 16)
    for k in range(1, 17):
        result, _ = pred.predict(observation(), 2.5, "osd_csv_causal", t_s=1.+k/16,
                                 speed_observation_key=100.)
        assert result.valid
        assert result.raw_speed_mps == 2.5
        assert result.speed_conditioned
        assert result.speed_mps == pytest.approx(10.)
    for k in range(17, 81):
        result, _ = pred.predict(observation(), 2.5, "osd_csv_causal", t_s=1.+k/16,
                                 speed_observation_key=100.+k)
    assert result.valid
    assert result.raw_speed_mps == 2.5
    assert result.speed_mps == pytest.approx(2.5, abs=.1)


def test_preexisting_alternating_flow_modes_remain_available_during_wiper_recovery():
    pred = make_predictor()
    for k in range(32):
        result, _ = pred.predict(observation(9. if k % 2 else 19.), 10., "sensor", t_s=k/16.)
    rates = []
    for k in range(32, 64):
        result, _ = pred.predict(observation(9. if k % 2 else 19.), 10., "sensor", t_s=k/16.,
                                 wiper_active=True)
        assert result.valid and result.motion_observation_status == "observed"
        if k >= 48:
            rates.append(result.yaw_rate_deg_s)
    assert np.mean(rates) == pytest.approx(14., abs=.3)


def test_leaving_motion_guard_does_not_immediately_enable_fast_return():
    est = CorridorSteeringEstimator(load_config())
    est.update(corridor_prediction(60.), 0.)
    last = est.update(corridor_prediction(60., guard=True), 1/16.)
    for k in range(2, 6):
        row = est.update(corridor_prediction(0.), k/16.)
        assert row.valid and row.status == "occlusion_guarded"
        assert abs(row.angle_deg-last.angle_deg) <= 45/16.+1e-7
        last = row
    for k in range(6, 50):
        row = est.update(corridor_prediction(0.), k/16.)
    assert abs(row.angle_deg) < .1


@pytest.mark.parametrize("fps", FPS)
def test_application_default_return_is_bounded_and_still_completes(fps):
    est = CorridorSteeringEstimator(load_config())
    previous = est.update(corridor_prediction(60.), 0.)
    rows = []
    for k in range(1, 3*fps+1):
        current = est.update(corridor_prediction(0.), k/fps)
        assert current.valid
        # Application defaults since v0.23.0: the return is allowed 120 deg/s and 960 deg/s^2.
        assert abs(current.angle_deg-previous.angle_deg) <= 120./fps+1e-7
        assert abs(current.angle_acceleration_deg_s2) <= 960.+1e-7
        assert current.angle_deg >= -.1
        rows.append(current)
        previous = current
    reached = next((k+1)/fps for k, row in enumerate(rows) if abs(row.angle_deg) <= 6.)
    assert reached <= 1.3
    assert abs(rows[-1].angle_deg) < .1


@pytest.mark.parametrize("speed", [math.nan, -1., 61.])
def test_occlusion_never_supplies_a_missing_or_invalid_current_speed(speed):
    pred = make_predictor()
    prime(pred, 16)
    result, pixels = pred.predict(VisualMotion(), speed, "osd_csv_causal", t_s=1.0625,
                                  wiper_active=True, speed_observation_key=1.)
    assert not result.valid and pixels is None
    if math.isnan(speed):
        assert math.isnan(result.raw_speed_mps)
    else:
        assert result.raw_speed_mps == speed


@pytest.mark.parametrize("restart", ["reset", "backwards"])
def test_restart_cannot_reuse_future_or_discarded_motion(restart):
    pred = make_predictor()
    prime(pred, 16)
    pred.predict(observation(), 10., "sensor", t_s=1.0625, wiper_active=True)
    timestamp = .5 if restart == "backwards" else 1.125
    if restart == "reset":
        pred.reset()
    result, pixels = pred.predict(VisualMotion(), 10., "sensor", t_s=timestamp,
                                  wiper_active=True)
    assert not result.valid and pixels is None
    current, _ = pred.predict(observation(-8.), 10., "sensor", t_s=timestamp+.0625)
    assert current.valid and current.source == "constant_speed_yaw"
    assert current.yaw_rate_deg_s == pytest.approx(-8.)
    assert current.motion_observation_age_s == 0.
