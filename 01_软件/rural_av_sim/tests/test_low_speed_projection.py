"""Separate visible curvature previews from hidden low-speed timed motion."""
import math
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor, constant_turn
from ruralav.types import VisualMotion


def predictor(**preview):
    cfg = load_config(overrides={"prediction": {"low_speed_preview": preview}})
    # Reported vehicle: the closest visible centre ground is ~6.36 metres.
    cam = CameraModel(1280, 720, 2259.44, 2259.44, 640., 360., .069683, .0001766)
    return MotionPredictor(cfg, cam, {"cam_height_m": 1.471})


def motion(rate=1.6, std=.05, confidence=.95):
    return VisualMotion(valid=True, confidence=confidence, raw_yaw_rate_deg_s=rate,
                        yaw_rate_deg_s=rate, sd_rate_deg_s=std, observation_dt_s=1/16.)


def confirmed(pred, sample=None, speed=5./3.6):
    sample = motion() if sample is None else sample
    rows = [pred.predict(sample, speed, "sensor", t_s=1.+k/16.) for k in range(3)]
    assert all(row[0].corridor_preview_px is None for row in rows[:2])
    return rows[-1]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_hidden_timed_band_gets_separate_bounded_visible_curvature_preview(sign):
    pred = predictor()
    result, pixels = confirmed(pred, motion(sign*1.6))
    assert result.valid and pixels is None
    assert result.corridor_preview_source == "low_speed_curvature_preview"
    assert result.corridor_preview_px is not None
    assert result.horizon_s == 3.
    expected, theta = constant_turn(5./3.6, sign*1.6, np.linspace(0., 3., 121))
    assert np.array_equal(result.center_ground, expected)
    assert result.displacement_forward_m == expected[-1, 0]
    assert result.displacement_left_m == expected[-1, 1]
    assert result.heading_change_deg == math.degrees(theta[-1])
    assert 3. < result.corridor_preview_horizon_s <= 8.
    assert 5./3.6*3. < result.corridor_preview_distance_m <= 10.
    assert result.corridor_preview_distance_m == pytest.approx(result.speed_mps*result.corridor_preview_horizon_s)
    assert result.corridor_preview_ground is not result.polygon_ground
    points = result.corridor_preview_px
    assert np.isfinite(points).all() and np.ptp(points[:, 1]) >= .08*720
    assert np.all(points >= -1e-8) and np.all(points <= [1279.+1e-8, 719.+1e-8])
    assert "不是未来" in result.corridor_preview_reason


@pytest.mark.parametrize("speed", [0., .1, .8, 3., 10.])
def test_stationary_too_slow_and_normal_speed_do_not_get_preview(speed):
    result, _ = confirmed(predictor(), speed=speed)
    assert result.corridor_preview_px is None
    assert result.corridor_preview_source == "unavailable"


@pytest.mark.parametrize("options", [
    {"enabled": False}, {"max_distance_m": 5.}, {"max_equivalent_horizon_s": 3.},
    {"max_heading_change_deg": 5.}, {"min_visible_height_ratio": .25, "max_distance_m": 8.},
])
def test_preview_limits_cannot_be_exceeded_just_to_fill_the_screen(options):
    result, _ = confirmed(predictor(**options))
    assert result.valid and result.corridor_preview_px is None


@pytest.mark.parametrize("std,confidence", [(math.nan, .95), (.5, .95), (.05, .5)])
def test_noisy_current_observations_cannot_create_longer_preview(std, confidence):
    result, _ = confirmed(predictor(), motion(std=std, confidence=confidence))
    assert result.valid and result.corridor_preview_px is None


def test_current_speed_and_motion_loss_never_return_the_previous_preview():
    pred = predictor()
    result, _ = confirmed(pred)
    assert result.corridor_preview_px is not None
    for timestamp, sample, speed in [(1.1875, VisualMotion(), 5./3.6), (1.25, motion(), math.nan)]:
        result, pixels = pred.predict(sample, speed, "sensor", t_s=timestamp)
        assert not result.valid and pixels is None and result.corridor_preview_px is None


def test_bridge_keeps_only_the_original_timed_prediction_without_a_preview():
    pred = predictor()
    pred.predict(motion(), 5./3.6, "sensor", t_s=1.)
    result, pixels = pred.predict(VisualMotion(), 5./3.6, "sensor", t_s=1.0625, wiper_active=True)
    assert result.valid and pixels is None and result.source == "wiper_short_motion_prediction"
    assert math.isnan(result.yaw_rate_std_deg_s)
    assert result.corridor_preview_px is None


def test_zero_speed_stops_immediately_and_resets_a_conditioned_moving_speed():
    pred = predictor()
    for k in range(32):
        row, _ = pred.predict(motion(), 1.5, "osd_csv_causal", t_s=k/16., speed_observation_key=k//8)
    stopped, pixels = pred.predict(motion(), 0., "osd_csv_causal", t_s=2., speed_observation_key=4)
    assert stopped.speed_mps == 0. and stopped.raw_speed_mps == 0.
    assert stopped.displacement_forward_m == 0. and stopped.displacement_left_m == 0.
    assert stopped.polygon_ground is None and stopped.corridor_preview_px is None and pixels is None
    resumed, _ = pred.predict(motion(), 1., "osd_csv_causal", t_s=2.0625, speed_observation_key=5)
    assert resumed.speed_mps == 1.


def test_low_speed_ocr_jump_has_the_same_independent_observation_protection():
    pred = predictor()
    for k in range(32):
        pred.predict(motion(), 1.4, "osd_csv_causal", t_s=k/16., speed_observation_key=k//8)
    rows = [pred.predict(motion(), 8., "osd_csv_causal", t_s=2.+k/16., speed_observation_key=99)[0]
            for k in range(16)]
    assert all(row.speed_mps == pytest.approx(1.4) for row in rows)
    assert all(row.speed_conditioned for row in rows)
    # A held incorrect sample is not a current low-speed observation.
    assert all(row.corridor_preview_px is None for row in rows)


def test_yaw_uncertainty_is_current_observation_provenance_not_bridge_confidence():
    pred = predictor()
    result, _ = pred.predict(motion(std=.025), 1.4, "sensor", t_s=1.)
    assert result.yaw_rate_std_deg_s == .025
    result, _ = pred.predict(VisualMotion(), 1.4, "sensor", t_s=1.0625, wiper_active=True)
    assert math.isnan(result.yaw_rate_std_deg_s)


def test_repeated_timestamp_does_not_supply_new_preview_confirmation():
    pred = predictor()
    first, _ = pred.predict(motion(), 1.4, "sensor", t_s=1.)
    for _ in range(8):
        repeated, _ = pred.predict(motion(), 1.4, "sensor", t_s=1.)
        assert repeated is first and repeated.corridor_preview_px is None
    assert len(pred.preview_observations) == 1
    second, _ = pred.predict(motion(), 1.4, "sensor", t_s=1.0625)
    assert second.corridor_preview_px is None
    third, _ = pred.predict(motion(), 1.4, "sensor", t_s=1.125)
    assert third.corridor_preview_px is not None


@pytest.mark.parametrize("loss", ["missing", "bridge", "noise", "confidence", "speed"])
def test_preview_confirmation_cannot_borrow_samples_across_missing_or_poor_evidence(loss):
    pred = predictor()
    confirmed(pred)
    sample, speed, wiper = motion(), 1.4, False
    if loss in ("missing", "bridge"):
        sample = VisualMotion()
        wiper = loss == "bridge"
    elif loss == "noise":
        sample = motion(std=1.)
    elif loss == "confidence":
        sample = motion(confidence=.5)
    else:
        speed = .2
    current, _ = pred.predict(sample, speed, "sensor", t_s=1.1875, wiper_active=wiper)
    assert current.corridor_preview_px is None
    rows = [pred.predict(motion(), 1.4, "sensor", t_s=1.25+k/16.)[0] for k in range(3)]
    assert rows[0].corridor_preview_px is None and rows[1].corridor_preview_px is None
    assert rows[2].corridor_preview_px is not None


def test_a_first_extreme_yaw_cannot_immediately_establish_spatial_preview():
    pred = predictor()
    rows = [pred.predict(motion(rate), 1.4, "sensor", t_s=1.+k/16.)[0]
            for k, rate in enumerate([6., 0., 0.])]
    assert all(row.corridor_preview_px is None for row in rows)
    later = [pred.predict(motion(0.), 1.4, "sensor", t_s=1.+k/16.)[0] for k in range(3, 12)]
    assert later[-1].corridor_preview_px is not None


def test_rejected_clear_frame_innovation_does_not_pair_current_noise_with_old_yaw():
    pred = predictor()
    for k in range(16):
        pred.predict(motion(1.6), 1.4, "sensor", t_s=k/16.)
    current, _ = pred.predict(motion(30.), 1.4, "sensor", t_s=1.)
    assert current.valid and current.yaw_rate_deg_s == pytest.approx(1.6)
    assert math.isnan(current.yaw_rate_std_deg_s)
    assert current.corridor_preview_px is None


def test_a_new_large_yaw_cannot_borrow_established_straight_samples_for_preview():
    pred = predictor()
    for k in range(16):
        result, _ = pred.predict(motion(0.), 1.4, "sensor", t_s=k/16.)
    assert result.corridor_preview_px is not None
    current, _ = pred.predict(motion(6.), 1.4, "sensor", t_s=1.)
    assert current.corridor_preview_px is None


@pytest.mark.parametrize("sign", [-1., 1.])
def test_current_bend_release_and_reversal_is_a_trend_not_fixed_yaw_noise(sign):
    pred = predictor()
    for k in range(16):
        result, _ = pred.predict(motion(sign*6.), 1.4, "sensor", t_s=k/16.)
    assert result.corridor_preview_px is not None
    # The measured yaw decreases continuously, passes zero and reverses.
    # All fits have current low residual noise. A constant-value scatter gate
    # would incorrectly withdraw the preview in the middle of the release.
    rates = [5.5, 4.5, 3., 1., -.5, -1.5, -2.5]
    rows = [pred.predict(motion(sign*rate), 1.4, "sensor", t_s=1.+k/16.)[0]
            for k, rate in enumerate(rates)]
    assert all(row.corridor_preview_px is not None for row in rows[3:])
    assert all(row.horizon_s == 3. for row in rows)


def test_alternating_extreme_new_modes_do_not_gain_a_trend_confirmation():
    pred = predictor()
    for k in range(16):
        result, _ = pred.predict(motion(0.), 1.4, "sensor", t_s=k/16.)
    # Test the spatial gate directly, independently of the upstream yaw
    # response which can legitimately average symmetric raw modes to zero.
    for k, rate in enumerate([6., -6., 6., -6., 6., -6.]):
        result = replace(result, yaw_rate_deg_s=rate, corridor_preview_px=None,
                         corridor_preview_source="unavailable")
        pred._low_speed_preview(result, 1.15, 1.+k/16.)
        assert result.corridor_preview_px is None


@pytest.mark.parametrize("speed", [.2, .8])
def test_raw_very_low_speed_never_inherits_a_faster_filtered_displacement(speed):
    pred = predictor()
    for k in range(32):
        pred.predict(motion(), 3., "osd_csv_causal", t_s=k/16., speed_observation_key=k//8)
    result, _ = pred.predict(motion(), speed, "osd_csv_causal", t_s=2., speed_observation_key=100)
    assert result.speed_mps == speed and result.raw_speed_mps == speed
    assert math.hypot(result.displacement_forward_m, result.displacement_left_m) <= 3.*speed+1e-8
    assert result.corridor_preview_px is None and pred.speed_filter.value is None
    resumed, _ = pred.predict(motion(), .9, "osd_csv_causal", t_s=2.0625, speed_observation_key=101)
    assert resumed.speed_mps == .9
