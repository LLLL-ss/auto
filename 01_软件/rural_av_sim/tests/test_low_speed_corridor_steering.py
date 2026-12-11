"""Known-curvature low-speed suggestions require fresh identifiable motion."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import VisualMotion
from test_corridor_steering import prediction


def estimator(**options):
    return CorridorSteeringEstimator({"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
        "corridor_control": {"low_speed": options}}})


def measured(angle=45., speed=1.4, **options):
    options.setdefault("raw_speed_mps", speed)
    return prediction(angle, speed=speed, speed_source="osd_csv_causal",
                      motion_observation_status="observed", yaw_rate_std_deg_s=.05, **options)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("speed", [1., 1.4, 1.9, 2.])
@pytest.mark.parametrize("angle", [-60., 0., 60.])
def test_precise_low_speed_circle_recovers_geometry_after_confirmation(fps, speed, angle):
    est = estimator()
    rows = [est.update(measured(angle, speed), k/fps) for k in range(fps)]
    assert not rows[0].valid
    first = next(i/fps for i, row in enumerate(rows) if row.valid)
    assert .12 <= first <= .3
    final = rows[-1]
    assert final.valid and final.status == ("straight_zero" if angle == 0. else "low_speed_tracking")
    assert final.raw_angle_deg == pytest.approx(angle, abs=.002)
    assert final.angle_deg == pytest.approx(angle, abs=.002)
    assert math.isfinite(final.uncertainty_deg)


@pytest.mark.parametrize("bad", [
    replace(measured(), speed_mps=0.),
    replace(measured(), speed_mps=.2),
    replace(measured(), confidence=.3),
    replace(measured(), confidence=.60),
    replace(measured(), yaw_rate_std_deg_s=math.nan),
    replace(measured(), yaw_rate_std_deg_s=8.),
    replace(measured(), motion_observation_status="occlusion_rejected"),
    replace(measured(), source="wiper_short_motion_prediction"),
    replace(measured(), speed_source="constant_assumption"),
    replace(measured(), speed_source="unavailable"),
])
def test_no_low_speed_suggestion_from_unidentifiable_or_predicted_only_motion(bad):
    est = estimator()
    for k in range(16):
        assert not est.update(bad, k/16.).valid


def test_low_speed_transient_spike_does_not_borrow_confirmation_or_jump_display():
    est = estimator()
    for k in range(16):
        old = est.update(measured(45.), k/16.)
    spike = est.update(measured(130.), 1.)
    assert spike.valid
    assert abs(spike.angle_deg-old.angle_deg) < .05
    back = est.update(measured(45.), 1.0625)
    assert back.valid and back.angle_deg == pytest.approx(45., abs=.05)


def test_stop_or_missing_observation_does_not_hold_angle_or_accumulate_confirmation():
    est = estimator()
    for k in range(16):
        old = est.update(measured(45.), k/16.)
    assert old.valid
    for k in range(16, 25):
        current = est.update(replace(measured(), speed_mps=0.), k/16.)
        assert not current.valid and math.isnan(current.angle_deg)
    a = est.update(measured(-45.), 25/16.)
    b = est.update(measured(-45.), 26/16.)
    c = est.update(measured(-45.), 27/16.)
    assert not a.valid and not b.valid
    assert c.valid and c.angle_deg == pytest.approx(-45., abs=.002)


def test_low_speed_recovery_requires_new_confirmation_after_quality_loss():
    est = estimator()
    for k in range(16):
        old = est.update(measured(45.), k/16.)
    lost = est.update(replace(measured(), confidence=.2), 1.)
    assert not lost.valid
    recovered = [est.update(measured(-45.), 1.+(k+1)/16.) for k in range(3)]
    assert not recovered[0].valid and not recovered[1].valid
    assert recovered[-1].valid
    assert abs(recovered[-1].angle_deg-old.angle_deg) <= 45./16.+1e-6


def test_speed_threshold_oscillation_retains_identifiable_recent_evidence():
    est = estimator()
    rows = []
    for k, speed in enumerate([2.05, 1.95]*20):
        rows.append(est.update(measured(45., speed), k/16.))
    assert all(row.valid for row in rows[3:])
    assert max(abs(row.angle_deg-45.) for row in rows if row.valid) < .005


def test_time_reversal_and_duplicate_timestamps_cannot_create_low_speed_evidence():
    est = estimator()
    first = est.update(measured(), 1.)
    for _ in range(6):
        assert est.update(measured(), 1.) is first
    assert not first.valid
    assert not est.update(measured(), .5).valid
    assert not est.update(measured(), .5625).valid
    assert est.update(measured(), .625).valid


def test_low_speed_noisy_straight_is_smoothed_without_direction_flip_chatter():
    est = estimator()
    values = []
    for k in range(64):
        current = est.update(measured(4.*(-1 if k%2 else 1)), k/16.)
        if current.valid:
            values.append(current)
    assert values and all(row.direction == "straight" for row in values)
    assert np.max(np.abs(np.diff([row.angle_deg for row in values]))) <= 45./16.+1e-8


def test_disabling_low_speed_extension_preserves_the_original_gate():
    est = estimator(enabled=False)
    assert not any(est.update(measured(), k/16.).valid for k in range(16))
    assert est.update(measured(speed=3.), 1.).valid


@pytest.mark.parametrize("raw_speed", [0., .1, .79, math.nan])
def test_low_speed_filtered_speed_cannot_override_current_stopped_or_unknown_speed(raw_speed):
    est = estimator()
    for k in range(16):
        moving = est.update(measured(), k/16.)
    assert moving.valid
    bad = replace(measured(), raw_speed_mps=raw_speed, speed_conditioned=True)
    for k in range(16, 24):
        current = est.update(bad, k/16.)
        assert not current.valid
        assert "原始车速" in current.note
    assert not est.update(measured(), 24/16.).valid
    assert not est.update(measured(), 25/16.).valid
    assert est.update(measured(), 26/16.).valid


def test_low_speed_small_speed_conditioning_is_allowed_with_larger_uncertainty():
    baseline, smoothed = estimator(), estimator()
    for k in range(16):
        a = baseline.update(measured(), k/16.)
        b = smoothed.update(measured(raw_speed_mps=1.6, speed_conditioned=True), k/16.)
    assert a.valid and b.valid
    assert b.uncertainty_deg > a.uncertainty_deg


def test_low_speed_large_speed_disagreement_is_not_precise_current_curvature():
    est = estimator()
    for k in range(16):
        row = est.update(measured(raw_speed_mps=8., speed_conditioned=True), k/16.)
        assert not row.valid and "不确定度" in row.note


def test_current_speed_floor_applies_even_when_conditioned_speed_is_above_normal_threshold():
    cfg = load_config()
    camera = CameraModel(1280, 720, 1000., 1000., 640., 360., .05, 0., 1.5, True)
    pred = MotionPredictor(cfg, camera)
    est = CorridorSteeringEstimator(cfg)
    motion = VisualMotion(valid=True, confidence=.95, raw_yaw_rate_deg_s=1.,
                          yaw_rate_deg_s=1., sd_rate_deg_s=.05, observation_dt_s=1/16.)
    for k in range(32):
        current, _ = pred.predict(motion, 3., "osd_csv_causal", t_s=k/16., speed_observation_key=k//8)
        previous = est.update(current, k/16.)
    assert previous.valid
    for k in range(8):
        current, _ = pred.predict(motion, .2, "osd_csv_causal", t_s=2.+k/16., speed_observation_key=100)
        assert current.speed_mps == pytest.approx(.2)
        rejected = est.update(current, 2.+k/16.)
        assert not rejected.valid and "原始车速" in rejected.note


@pytest.mark.parametrize("raw_speed", [.8, .2, 0., -.1, math.inf])
def test_normal_branch_cannot_hide_a_finite_current_speed_below_the_floor(raw_speed):
    est = estimator()
    for k in range(8):
        current = est.update(measured(speed=3., raw_speed_mps=raw_speed, speed_conditioned=True), k/16.)
        assert not current.valid


def test_conditioned_high_speed_uses_low_quality_gate_when_current_speed_is_low():
    est = estimator()
    for k in range(8):
        current = est.update(measured(speed=3., raw_speed_mps=1.4, confidence=.6,
                                      speed_conditioned=True), k/16.)
        assert not current.valid
    current = est.update(measured(speed=3., raw_speed_mps=3., confidence=.6), 1.)
    assert current.valid


def test_conditioned_high_speed_low_current_observation_confirms_in_low_branch():
    est = estimator()
    rows = [est.update(measured(13.5, speed=3., raw_speed_mps=1.4, speed_conditioned=True), k/16.)
            for k in range(8)]
    assert not rows[0].valid and not rows[1].valid
    assert all(row.valid and row.status == "low_speed_tracking" for row in rows[2:])
    assert all(math.isfinite(row.uncertainty_deg) for row in rows[2:])


def test_normal_legacy_prediction_without_raw_speed_keeps_its_original_support():
    current = estimator().update(prediction(45., speed=3.), 0.)
    assert current.valid


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_continuous_low_speed_entry_and_exit_are_not_constant_model_noise(fps, sign):
    est = estimator()
    rows = []
    for k in range(2*fps):
        angle = sign*180.*min(k/fps, 2.-k/fps)
        rows.append(est.update(measured(angle), k/fps))
    # Linear entry/exit remain identifiable. The instantaneous derivative
    # reversal at the triangular peak may briefly fail a local linear model.
    assert all(row.valid for k, row in enumerate(rows)
               if k/fps >= .3 and abs(k/fps-1.) >= .2)
    assert sum(not row.valid for row in rows[math.ceil(.3*fps):]) <= math.ceil(.2*fps)
    valid = [row for row in rows if row.valid]
    assert max(abs(row.angle_rate_deg_s) for row in valid) <= 45.+1e-8
    assert max(abs(row.angle_acceleration_deg_s2) for row in valid) <= 180.+1e-8


@pytest.mark.parametrize("sign", [-1., 1.])
def test_fast_decreasing_curvature_preserves_identifiability_and_smoothness(sign):
    est = estimator()
    for k in range(16):
        est.update(measured(sign*162.), k/16.)
    rows = [est.update(measured(sign*angle), 1.+k/16.)
            for k, angle in enumerate([162.43, 174.42, 158.18, 133.98, 47.02])]
    assert rows[-1].valid
    assert rows[-1].raw_angle_deg == pytest.approx(sign*47.02, abs=.002)
    assert rows[-1].status == "low_speed_tracking"


def test_wide_alternating_low_speed_modes_do_not_establish_a_precise_turn():
    est = estimator()
    for k in range(32):
        row = est.update(measured(100. if k%2 else -50.), k/16.)
        assert not row.valid


def test_one_spike_still_cannot_change_an_established_low_speed_mode():
    est = estimator()
    for k in range(32):
        old = est.update(measured(45.), k/16.)
    spike = est.update(measured(-130.), 2.)
    assert spike.valid and spike.angle_deg == pytest.approx(old.angle_deg, abs=.05)
    assert spike.filter_target_deg == pytest.approx(old.filter_target_deg, abs=.05)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_trending_alternating_modes_cannot_borrow_the_robust_linear_fit(sign):
    est = estimator()
    # A positive underlying ramp does not make its +/- alternating residual
    # a precise current turn. Recent changes must themselves be monotonic.
    angles = [0., 42., 24., 66., 48., 90., 72., 114., 96., 138., 120., 162.]
    for k, angle in enumerate(angles):
        current = est.update(measured(sign*angle), k/16.)
        assert not current.valid
