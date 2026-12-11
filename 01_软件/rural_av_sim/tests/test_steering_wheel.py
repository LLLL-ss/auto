"""Sensor causality, model identifiability and robust current-angle response."""
import csv
import math

import numpy as np
import pytest

from ruralav.planning.steering_wheel import SteeringWheelEstimator
from ruralav.types import VisualMotion


def motion(rate=8., **kwargs):
    values = dict(valid=True, yaw_rate_deg_s=rate, raw_yaw_rate_deg_s=rate,
                  confidence=.9, sd_rate_deg_s=.1)
    values.update(kwargs)
    return VisualMotion(**values)


def estimator(**options):
    # Retain the earlier response profile for the analytical/sensor regressions.
    # The application's new default smooth profile has dedicated tests.
    return SteeringWheelEstimator({"steering_wheel": {
        "wheelbase_m": 2.8, "steering_ratio": 16.,
        "aggregation_window_s": .18, "filter_min_cutoff_hz": 1.2,
        "filter_max_cutoff_hz": 6., "filter_beta": .025,
        "model_rate_limit_deg_s": 240., "model_acceleration_limit_deg_s2": 1200.,
        **options}}, "clip.mp4")


def sensor_csv(tmp_path, rows):
    path = tmp_path / "angle.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", "steering_wheel_deg"])
        writer.writerows(rows)
    return str(path)


@pytest.mark.parametrize("rate", [-12., 0., 12.])
@pytest.mark.parametrize("speed", [3., 10., 20.])
def test_current_model_matches_known_kinematics_without_road_or_history(rate, speed):
    m = motion(rate, turn_angle_deg=-800., local_turn_angle_deg=500., direction="unknown")
    result = estimator().update(m, 0., speed, "osd_csv_causal")
    expected = math.degrees(math.atan(2.8*math.radians(rate)/speed))*16.
    assert result.valid and result.measurement_kind == "estimated"
    assert result.source == "steering_wheel_kinematic"
    assert result.angle_deg == pytest.approx(expected)
    assert result.raw_angle_deg == pytest.approx(expected)
    assert result.uncertainty_deg >= 2.


def test_unset_vehicle_parameters_never_become_invented_defaults():
    est = SteeringWheelEstimator({}, "clip.mp4")
    result = est.update(motion(), 0., 10., "osd_csv_causal")
    assert not result.valid and math.isnan(result.angle_deg)
    assert "轴距" in result.note


@pytest.mark.parametrize("speed,source", [(0., "osd_csv_causal"), (1., "osd_csv_causal"),
    (math.nan, "osd_csv_causal"), (10., "constant_assumption"), (10., "unavailable")])
def test_missing_stationary_or_assumed_speed_does_not_estimate_steering(speed, source):
    result = estimator().update(motion(), 0., speed, source)
    assert not result.valid and result.measurement_kind == "unavailable"


@pytest.mark.parametrize("m", [motion(valid=False), motion(confidence=.1),
    motion(math.nan), motion(confidence=math.nan)])
def test_current_invalid_motion_is_not_replaced_with_old_angle(m):
    est = estimator()
    assert est.update(motion(), 0., 10., "osd_csv_causal").valid
    result = est.update(m, .0625, 10., "osd_csv_causal")
    assert not result.valid and math.isnan(result.angle_deg)


def test_short_loss_recovers_without_three_frame_reheating():
    est = estimator()
    first = est.update(motion(), 0., 10., "osd_csv_causal")
    assert not est.update(motion(valid=False), .0625, 10., "osd_csv_causal").valid
    recovered = est.update(motion(), .125, 10., "osd_csv_causal")
    assert recovered.valid and recovered.angle_deg == pytest.approx(first.angle_deg)


@pytest.mark.parametrize("time", [-1., 3.])
def test_seek_and_long_gap_reset_old_angle(time):
    est = estimator()
    est.update(motion(-20.), 0., 10., "osd_csv_causal")
    result = est.update(motion(20.), time, 10., "osd_csv_causal")
    expected = math.degrees(math.atan(2.8*math.radians(20.)/10.))*16.
    assert result.valid and result.angle_deg == pytest.approx(expected)


def test_real_sustained_turn_is_tracked_but_an_isolated_spike_is_rejected():
    est = estimator()
    for k in range(8):
        est.update(motion(0.), k/16., 10., "osd_csv_causal")
    spike = est.update(motion(24.), 8/16., 10., "osd_csv_causal")
    assert spike.angle_deg == pytest.approx(0.) and spike.raw_angle_deg > 100.
    assert est.update(motion(0.), 9/16., 10., "osd_csv_causal").angle_deg == pytest.approx(0.)
    responses = [est.update(motion(12.), (10+k)/16., 10., "osd_csv_causal") for k in range(12)]
    target = responses[-1].raw_angle_deg
    assert responses[0].angle_deg == pytest.approx(0.)
    # A 53.7-degree step cannot instantaneously respect a 1200 deg/s^2
    # acceleration bound. Verify a measured response budget and full gain,
    # rather than requiring the previous abrupt three-frame response.
    reached = next(k/16. for k, r in enumerate(responses) if r.angle_deg > .90*target)
    assert reached <= .5
    assert responses[-1].angle_deg == pytest.approx(target, abs=.1)
    assert all(0. <= r.angle_deg <= target for r in responses)


def test_filter_reduces_static_noise_without_turn_gain_change():
    est = estimator()
    rng = np.random.default_rng(41)
    outputs = [est.update(motion(8.+rng.normal(0., .6)), k/16., 10., "osd_csv_causal")
               for k in range(150)]
    raw = np.asarray([r.raw_angle_deg for r in outputs[20:]])
    filtered = np.asarray([r.angle_deg for r in outputs[20:]])
    assert np.std(filtered) < .8*np.std(raw)
    expected = math.degrees(math.atan(2.8*math.radians(8.)/10.))*16.
    assert abs(np.mean(filtered)-expected) < 1.


def test_sensor_is_independent_of_speed_motion_and_vehicle_parameters(tmp_path):
    path = sensor_csv(tmp_path, [(0., -72.), (.1, -74.)])
    est = SteeringWheelEstimator({"steering_wheel": {"sensor_csv": path}}, "clip.mp4")
    result = est.update(VisualMotion(), 0.)
    assert result.valid and result.measurement_kind == "measured"
    assert result.angle_deg == -72. and result.direction == "right"
    assert result.source == "steering_wheel_sensor"
    assert math.isnan(result.yaw_rate_deg_s)


def test_sensor_selection_is_causal_with_sign_offset_and_duplicate_rows(tmp_path):
    path = sensor_csv(tmp_path, [(1., 40.), (1.1, 50.), (1., 42.), (1.2, 400.)])
    est = estimator(sensor_csv=path, sensor_sign=-1, sensor_time_offset_s=-1., sensor_max_age_s=.04)
    early = est.update(motion(), -.01, 10., "osd_csv_causal")
    assert not early.valid
    current = est.update(motion(), 0., 10., "osd_csv_causal")
    assert current.raw_angle_deg == -42.
    future = est.update(motion(), .09, 10., "osd_csv_causal")
    assert not future.valid  # The .1 observation must not be used early.
    current = est.update(motion(), .1, 10., "osd_csv_causal")
    assert current.valid and current.raw_angle_deg == -50.


def test_expired_or_missing_sensor_never_silently_falls_back_to_model(tmp_path):
    path = sensor_csv(tmp_path, [(0., 40.)])
    est = estimator(sensor_csv=path, sensor_max_age_s=.05)
    assert est.update(motion(), 0., 10., "osd_csv_causal").valid
    expired = est.update(motion(), .0625, 10., "osd_csv_causal")
    assert not expired.valid and expired.source == "steering_wheel_sensor"
    missing = estimator(sensor_csv=str(tmp_path / "missing.csv")).update(motion(), 0., 10., "osd_csv_causal")
    assert not missing.valid and "读取失败" in missing.note


def test_sensor_seek_resets_filter_without_reusing_later_observation(tmp_path):
    path = sensor_csv(tmp_path, [(0., -90.), (.1, 90.)])
    est = estimator(sensor_csv=path)
    assert est.update(VisualMotion(), .1).angle_deg == 90.
    assert est.update(VisualMotion(), 0.).angle_deg == -90.


def test_reference_parameters_are_labelled_and_measured_vehicle_parameters_win():
    cfg = {"steering_wheel": {"wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": True}}
    nominal = SteeringWheelEstimator(cfg, "clip.mp4").update(motion(), 0., 10., "osd_csv_causal")
    assert "家用车参考参数" in nominal.note
    calibrated = SteeringWheelEstimator(cfg, "clip.mp4", {"wheelbase_m": 3., "steering_ratio": 18.})
    result = calibrated.update(motion(), 0., 10., "osd_csv_causal")
    assert result.wheelbase_m == 3. and result.steering_ratio == 18.
    assert "家用车参考参数" not in result.note
    explicit = SteeringWheelEstimator({"steering_wheel": {"wheelbase_m": 2.5, "steering_ratio": 12.}},
                                     "clip.mp4", {"wheelbase_m": 3., "steering_ratio": 18.})
    assert explicit.wheelbase == 2.5 and explicit.ratio == 12.


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_alternating_cadence_noise_is_suppressed_without_reducing_turn_gain(fps):
    est = estimator(parameters_estimated=True)
    outputs = []
    for k in range(5*fps):
        m = motion(8.+(3.2 if k % 2 else -3.2), observation_dt_s=1/fps)
        outputs.append(est.update(m, k/fps, 10., "sensor"))
    raw = np.asarray([r.raw_angle_deg for r in outputs[2*fps:]])
    displayed = np.asarray([r.angle_deg for r in outputs[2*fps:]])
    assert np.std(displayed) < .25*np.std(raw)
    # Keep the actual average of the observations, rather than shrinking
    # every angle or assigning a smaller arbitrary steering ratio.
    assert np.mean(displayed) == pytest.approx(np.mean(raw), abs=.8)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_turn_entry_and_return_to_center_reach_ninety_percent_within_half_second(fps, sign):
    est = estimator(parameters_estimated=True)
    def update(rate, k):
        return est.update(motion(rate, observation_dt_s=1/fps), k/fps, 10., "sensor")
    for k in range(fps):
        update(0., k)
    onset = [update(sign*12., fps+k) for k in range(fps)]
    expected = sign*math.degrees(math.atan(2.8*math.radians(12.)/10.))*16.
    reached = next(k/fps for k, r in enumerate(onset) if sign*r.angle_deg >= .9*abs(expected))
    assert reached < .5
    assert onset[-1].angle_deg == pytest.approx(expected, abs=.1)
    returned = [update(0., 2*fps+k) for k in range(fps)]
    reached = next(k/fps for k, r in enumerate(returned) if abs(r.angle_deg) <= .1*abs(expected))
    assert reached < .5
    assert all(0. <= sign*r.angle_deg <= abs(expected)+1e-9 for r in onset+returned)


@pytest.mark.parametrize("fps", [10, 16, 30])
def test_sustained_ramp_remains_monotonic_and_catches_the_full_angle(fps):
    est = estimator(parameters_estimated=True)
    outputs = []
    for k in range(4*fps):
        rate = min(18., max(0., (k/fps-1.)*9.))
        outputs.append(est.update(motion(rate, observation_dt_s=1/fps), k/fps, 10., "sensor"))
    displayed = [r.angle_deg for r in outputs]
    assert all(b >= a-1e-9 for a, b in zip(displayed, displayed[1:]))
    # At this ramp slope, a lag of .3 seconds would mean over 10 degrees.
    assert max(r.raw_angle_deg-r.angle_deg for r in outputs) < 9.
    assert outputs[-1].angle_deg == pytest.approx(outputs[-1].raw_angle_deg, abs=.2)


def test_sensor_binding_prevents_other_videos_from_using_the_same_log(tmp_path):
    path = sensor_csv(tmp_path, [(0., 90.)])
    wrong = estimator(sensor_csv=path, sensor_video_stem="other_clip")
    result = wrong.update(motion(), 0., 10., "sensor")
    assert not result.valid and result.source == "steering_wheel_sensor"
    assert "其他录像" in result.note
    correct = estimator(sensor_csv=path, sensor_video_stem="CLIP")
    assert correct.update(VisualMotion(), 0.).angle_deg == 90.


def test_video_stem_template_resolves_the_matching_sensor_without_a_binding(tmp_path):
    path = tmp_path / "clip.csv"
    path.write_text("t_s,steering_wheel_deg\n0,-45\n", encoding="utf-8")
    est = estimator(sensor_csv=str(tmp_path / "{video_stem}.csv"), sensor_video_stem="old_clip")
    result = est.update(VisualMotion(), 0.)
    assert result.valid and result.angle_deg == -45.


def test_repainting_one_sensor_spike_cannot_count_as_two_confirming_observations(tmp_path):
    path = sensor_csv(tmp_path, [(0., 0.), (.1, 100.), (.2, 0.)])
    est = estimator(sensor_csv=path, sensor_max_age_s=.1)
    assert est.update(VisualMotion(), 0.).angle_deg == 0.
    assert est.update(VisualMotion(), .1).angle_deg == 0.
    duplicate = est.update(VisualMotion(), .15)
    assert duplicate.angle_deg == 0. and duplicate.status == "filtered"
    assert est.update(VisualMotion(), .2).angle_deg == 0.


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_model_rate_acceleration_and_reversal_are_bounded_without_turn_gain_loss(fps):
    est = estimator()
    outputs = []
    for k in range(7*fps):
        t = k/fps
        yaw = 0. if t < 1. or t >= 5. else 12. if t < 3. else -12.
        outputs.append(est.update(motion(yaw, observation_dt_s=1/fps), t, 10., "sensor"))
    angles = np.asarray([r.angle_deg for r in outputs])
    rates = np.asarray([r.angle_rate_deg_s for r in outputs])
    accelerations = np.asarray([r.angle_acceleration_deg_s2 for r in outputs])
    assert all(r.valid for r in outputs)
    assert np.max(np.abs(rates)) <= 240.+1e-8
    assert np.max(np.abs(accelerations)) <= 1200.+1e-8
    assert np.diff(angles)*fps == pytest.approx(rates[1:], abs=1e-8)
    assert np.diff(rates)*fps == pytest.approx(accelerations[1:], abs=1e-7)
    target = abs(outputs[fps].raw_angle_deg)
    # Entry, full reversal and return all use the same explicit model limits.
    assert max(angles) <= target+.1 and min(angles) >= -target-.1
    assert outputs[3*fps-1].angle_deg == pytest.approx(target, abs=.1)
    assert outputs[5*fps-1].angle_deg == pytest.approx(-target, abs=.1)
    assert abs(outputs[-1].angle_deg) < .1
    assert next(k/fps for k, r in enumerate(outputs[fps:3*fps]) if r.angle_deg >= .9*target) <= .5
    assert next(k/fps for k, r in enumerate(outputs[3*fps:5*fps]) if r.angle_deg <= -.9*target) <= .65
    assert next(k/fps for k, r in enumerate(outputs[5*fps:]) if abs(r.angle_deg) <= .1*target) <= .5


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_isolated_valid_osd_speed_drop_cannot_amplify_the_angle(fps):
    est = estimator()
    for k in range(fps):
        prior = est.update(motion(), k/fps, 10., "osd_csv_causal")
    dropped = est.update(motion(), 1., 2.1, "osd_csv_causal")
    # Preserve the literal raw inverse-model observation for audit, while
    # preventing a one-frame OCR speed error from increasing displayed turn.
    assert dropped.raw_angle_deg > 4.*prior.raw_angle_deg
    assert dropped.filtered_speed_mps == 10.
    assert dropped.speed_mps == 2.1
    assert dropped.angle_deg == pytest.approx(prior.angle_deg)
    assert dropped.status == "stabilized"
    recovered = est.update(motion(), 1.+1/fps, 10., "osd_csv_causal")
    assert recovered.angle_deg == pytest.approx(prior.angle_deg)


def test_confirmed_speed_change_eventually_reaches_full_kinematic_angle():
    est = estimator()
    values = []
    for k in range(9*16):
        speed = 10. if k < 16 else 4.
        values.append(est.update(motion(), k/16., speed, "osd_csv_causal"))
    speeds = [v.filtered_speed_mps for v in values]
    assert max(abs(b-a)*16. for a, b in zip(speeds, speeds[1:])) <= 4.+1e-8
    assert values[-1].filtered_speed_mps == pytest.approx(4., abs=.001)
    assert values[-1].angle_deg == pytest.approx(values[-1].raw_angle_deg, abs=.1)


@pytest.mark.parametrize("speed", [0., 1., 2., math.nan])
def test_conditioned_speed_never_makes_missing_or_unidentifiable_input_valid(speed):
    est = estimator()
    assert est.update(motion(), 0., 10., "osd_csv_causal").valid
    invalid = est.update(motion(), .0625, speed, "osd_csv_causal")
    assert not invalid.valid and math.isnan(invalid.angle_deg)
    assert math.isnan(invalid.filtered_speed_mps)


def test_sensor_measurement_bypasses_inverse_model_comfort_projection(tmp_path):
    path = sensor_csv(tmp_path, [(0., -300.), (.1, 300.), (.2, 300.)])
    est = estimator(sensor_csv=path, model_rate_limit_deg_s=1., model_acceleration_limit_deg_s2=1.)
    first = est.update(VisualMotion(), 0.)
    est.update(VisualMotion(), .1)
    final = est.update(VisualMotion(), .2)
    assert first.raw_angle_deg == -300. and final.raw_angle_deg == 300.
    assert final.angle_deg-first.angle_deg > 100.
    assert math.isnan(final.angle_rate_deg_s) and math.isnan(final.filtered_speed_mps)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_model_bootstrap_waits_for_time_coverage_without_zero_bias_or_raw_loss(fps):
    est = estimator(model_startup_window_s=.18)
    rows = [est.update(motion(12., observation_dt_s=1/fps), k/fps, 10., "sensor") for k in range(fps)]
    first_valid = next(k for k, r in enumerate(rows) if r.valid)
    assert .18 <= first_valid/fps <= .18+1/fps
    for row in rows[:first_valid]:
        assert not row.valid and row.status == "warming_up" and math.isnan(row.angle_deg)
        assert row.raw_angle_deg > 50.
    assert rows[first_valid].angle_deg == pytest.approx(rows[first_valid].raw_angle_deg)
    # A short missing interval retains an already-initialized model state.
    assert not est.update(motion(valid=False), 1., 10., "sensor").valid
    assert est.update(motion(12.), 1.+1/fps, 10., "sensor").valid


def test_bootstrap_uses_current_observation_mean_instead_of_first_frame_outlier():
    est = estimator(model_startup_window_s=.18)
    rows = [est.update(motion(rate, observation_dt_s=.0625), k*.0625, 10., "sensor")
            for k, rate in enumerate([28., 12., 12., 12.])]
    assert all(not row.valid for row in rows[:3])
    assert rows[-1].valid
    assert rows[-1].angle_deg == pytest.approx(rows[-1].raw_angle_deg)
    assert rows[-1].angle_deg > 50.  # No arbitrary recentering or gain shrinkage.


def test_irregular_observation_intervals_preserve_continuous_constraints():
    est = estimator(model_startup_window_s=.18)
    timestamps = np.r_[0., np.cumsum(np.random.default_rng(81).uniform(.012, .12, 180))]
    rows = []
    for k, timestamp in enumerate(timestamps):
        dt = timestamp-timestamps[k-1] if k else .05
        rate = 18.*math.sin(2.*math.pi*.35*timestamp)
        row = est.update(motion(rate, observation_dt_s=dt), timestamp, 10., "sensor")
        if row.valid:
            rows.append((timestamp, row))
    assert len(rows) > 170
    assert max(abs(row.angle_rate_deg_s) for _, row in rows) <= 240.+1e-8
    assert max(abs(row.angle_acceleration_deg_s2) for _, row in rows) <= 1200.+1e-8
    for (ta, a), (tb, b) in zip(rows, rows[1:]):
        assert (b.angle_deg-a.angle_deg)/(tb-ta) == pytest.approx(b.angle_rate_deg_s, abs=1e-8)
        assert (b.angle_rate_deg_s-a.angle_rate_deg_s)/(tb-ta) == pytest.approx(b.angle_acceleration_deg_s2, abs=1e-7)


@pytest.mark.parametrize("initial_speed", [2.1, 25.])
def test_bootstrap_speed_consensus_is_not_poisoned_by_first_ocr_row(initial_speed):
    est = estimator(model_startup_window_s=.18)
    rows = [est.update(motion(8., observation_dt_s=1/16.), k/16.,
                       initial_speed if k == 0 else 10., "osd_csv_causal") for k in range(24)]
    valid = [row for row in rows if row.valid]
    assert valid[0].filtered_speed_mps == 10.
    expected = math.degrees(math.atan(2.8*math.radians(8.)/10.))*16.
    assert all(row.angle_deg == pytest.approx(expected) for row in valid)
    assert rows[0].speed_mps == initial_speed and math.isfinite(rows[0].raw_angle_deg)


@pytest.mark.parametrize("true_speed", [2.1, 4., 10.])
def test_bootstrap_preserves_constant_true_speed_and_a_persistent_new_speed(true_speed):
    est = estimator(model_startup_window_s=.18)
    rows = [est.update(motion(8., observation_dt_s=1/16.), k/16.,
                       10. if k == 0 else true_speed, "osd_csv_causal") for k in range(24)]
    valid = [row for row in rows if row.valid]
    assert valid[0].filtered_speed_mps == true_speed
    assert valid[0].angle_deg == pytest.approx(valid[0].raw_angle_deg)
    assert valid[-1].angle_deg == pytest.approx(valid[-1].raw_angle_deg)


def test_bootstrap_and_speed_conditioner_follow_continuous_true_deceleration():
    est = estimator(model_startup_window_s=.18)
    rows = []
    for k in range(10*16):
        speed = max(4., 10.-k/16.)
        rows.append(est.update(motion(8., observation_dt_s=1/16.), k/16., speed, "sensor"))
    assert all(row.valid for row in rows[3:])
    assert rows[-1].filtered_speed_mps == pytest.approx(4., abs=.001)
    assert rows[-1].angle_deg == pytest.approx(rows[-1].raw_angle_deg, abs=.1)


def test_one_held_osd_row_cannot_confirm_its_own_speed_anomaly():
    est = estimator()
    for k in range(16):
        prior = est.update(motion(), k/16., 10., "osd_csv_causal", speed_observation_key=0.)
    rows = [est.update(motion(), 1.+k/16., 2.1, "osd_csv_causal", speed_observation_key=1.)
            for k in range(12)]
    assert all(row.filtered_speed_mps == 10. for row in rows)
    assert all(row.angle_deg == pytest.approx(prior.angle_deg) for row in rows)
    assert all(row.raw_angle_deg > 4.*prior.raw_angle_deg for row in rows)


def test_two_distinct_osd_rows_with_same_value_can_confirm_after_elapsed_time():
    est = estimator()
    est.update(motion(), 0., 10., "osd_csv_causal", speed_observation_key=0.)
    est.update(motion(), .2, 10., "osd_csv_causal", speed_observation_key=0.)
    first = est.update(motion(), .4, 4., "osd_csv_causal", speed_observation_key=.4)
    second = est.update(motion(), .5, 4., "osd_csv_causal", speed_observation_key=.5)
    assert first.filtered_speed_mps == second.filtered_speed_mps == 10.
    # The independent second row arrived before the elapsed-time threshold;
    # its next allowed-age repaint may complete that separate requirement.
    confirmed = est.update(motion(), .7, 4., "osd_csv_causal", speed_observation_key=.5)
    assert confirmed.filtered_speed_mps < 10.
    for k in range(1, 80):
        final = est.update(motion(), .7+k/16., 4., "osd_csv_causal", speed_observation_key=.5+k/16.)
    assert final.filtered_speed_mps == pytest.approx(4., abs=.001)
    assert final.angle_deg == pytest.approx(final.raw_angle_deg, abs=.1)


def test_new_osd_row_identity_does_not_change_a_stable_speed_or_steering():
    est = estimator(model_startup_window_s=.18)
    outputs = [est.update(motion(8., observation_dt_s=1/16.), k/16., 10., "osd_csv_causal",
                          speed_observation_key=k//4/4.) for k in range(32)]
    valid = [row for row in outputs if row.valid]
    assert valid and all(row.filtered_speed_mps == 10. for row in valid)
    assert all(row.angle_deg == pytest.approx(row.raw_angle_deg) for row in valid)
