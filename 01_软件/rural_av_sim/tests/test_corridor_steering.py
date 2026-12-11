"""Corridor geometry, causal recommendations, hysteresis and fast release."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.prediction import constant_turn
from ruralav.types import PredictionOutput


def estimator(**options):
    return CorridorSteeringEstimator({"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
        "corridor_control": options}}, "clip.mp4")


def prediction(angle, speed=10., **kwargs):
    curvature = math.tan(math.radians(angle/15.))/2.7
    yaw = math.degrees(speed*curvature)
    points, theta = constant_turn(speed, yaw, np.linspace(0., 2.5, 501))
    normals = np.column_stack((-np.sin(theta), np.cos(theta)))
    polygon = np.vstack((points+normals, (points-normals)[::-1]))
    values = dict(valid=True, source="constant_speed_yaw", speed_mps=speed,
                  yaw_rate_deg_s=yaw, center_ground=points, polygon_ground=polygon,
                  confidence=.95, scale_source="synthetic")
    values.update(kwargs)
    return PredictionOutput(**values)


@pytest.mark.parametrize("angle", [-120., -60., -5., 0., 5., 60., 120.])
@pytest.mark.parametrize("speed", [3., 10., 15.])
def test_circle_points_recover_local_pure_pursuit_curvature(angle, speed):
    row = estimator().update(prediction(angle, speed), 0.)
    assert row.valid and row.source == "steering_wheel_corridor"
    assert row.measurement_kind == "suggested"
    assert row.raw_angle_deg == pytest.approx(angle, abs=.001)
    assert row.angle_deg == (0. if abs(angle) <= 8. else row.raw_angle_deg)
    assert row.corridor_curvature_1pm == pytest.approx(math.tan(math.radians(angle/15.))/2.7, abs=1e-6)
    assert row.corridor_lookahead_m == pytest.approx(np.clip(speed, 3., 12.))


def test_path_geometry_determines_angle_even_if_yaw_metadata_disagrees():
    left = prediction(45., yaw_rate_deg_s=-12.)
    row = estimator().update(left, 0.)
    assert row.valid and row.angle_deg > 44.9
    assert row.direction == "left" and row.corridor_target_y_m > 0.


@pytest.mark.parametrize("angle", [-5., 5., -8., 8.])
def test_small_numeric_correction_is_straight_zero_with_raw_angle_preserved(angle):
    row = estimator().update(prediction(angle), 0.)
    assert row.direction == "straight"
    assert row.angle_deg == 0.
    assert row.raw_angle_deg == pytest.approx(angle, abs=.001)


def test_direction_hysteresis_avoids_threshold_chatter():
    est = estimator(tracking_tau_s=.001, return_tau_s=.001,
                    turn_rate_limit_deg_s=1000., turn_acceleration_limit_deg_s2=10000.,
                    return_rate_limit_deg_s=1000., return_acceleration_limit_deg_s2=10000.)
    values = [9., 11., 9., 7., 9., -9., -11., -9., -5.]
    directions = []
    for k, value in enumerate(values):
        # Give each plateau time to settle to avoid testing a transient angle.
        for j in range(16):
            row = est.update(prediction(value), (k*16+j)/16.)
        directions.append(row.direction)
    assert directions == ["straight", "left", "left", "straight", "straight",
                          "straight", "right", "right", "straight"]


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_entry_is_smooth_and_return_is_faster_without_losing_full_gain(fps):
    est = estimator()
    for k in range(fps):
        est.update(prediction(0.), k/fps)
    entry = [est.update(prediction(60.), 1.+k/fps) for k in range(3*fps)]
    assert all(row.valid for row in entry)
    assert max(abs(row.angle_rate_deg_s) for row in entry) <= 45.+1e-8
    assert max(abs(row.angle_acceleration_deg_s2) for row in entry) <= 180.+1e-8
    assert entry[-1].angle_deg == pytest.approx(60., abs=.1)
    entry_time = next(k/fps for k, row in enumerate(entry) if row.angle_deg >= 54.)
    returned = [est.update(prediction(0.), 4.+k/fps) for k in range(2*fps)]
    assert all(row.valid for row in returned)
    assert max(abs(row.angle_rate_deg_s) for row in returned) <= 120.+1e-8
    assert max(abs(row.angle_acceleration_deg_s2) for row in returned) <= 720.+1e-8
    assert min(row.angle_deg for row in returned) >= -.1
    return_time = next(k/fps for k, row in enumerate(returned) if abs(row.angle_deg) <= 6.)
    assert return_time < entry_time and return_time <= .8
    assert abs(returned[-1].angle_deg) < .1


def test_short_missing_interval_does_not_accumulate_a_motion_budget():
    est = estimator()
    for k in range(32):
        est.update(prediction(60.), k/16.)
    for k in range(32, 36):
        previous = est.update(prediction(0.), k/16.)
    for k in range(36, 39):
        missing = est.update(None, k/16.)
        assert not missing.valid and math.isnan(missing.angle_deg)
    returned = est.update(prediction(0.), 39/16.)
    assert returned.valid
    assert abs(returned.angle_deg-previous.angle_deg) <= 120./16.+1e-8


def test_duplicate_time_is_idempotent_and_backward_or_long_gap_resets():
    est = estimator()
    before = est.update(prediction(60.), 1.)
    duplicate = est.update(prediction(0.), 1.)
    assert duplicate is before
    backwards = est.update(prediction(-30.), .5)
    assert backwards.angle_deg == pytest.approx(-30., abs=.001)
    est.update(prediction(60.), .5625)
    fresh = est.update(prediction(0.), 2.)
    assert fresh.valid and fresh.angle_deg == 0.
    assert not est.update(None, 2.0625).valid
    assert not est.update(None, 2.4).valid
    fresh = est.update(prediction(-20.), 2.4625)
    assert fresh.angle_deg == pytest.approx(-20., abs=.001)


@pytest.mark.parametrize("bad", [None, prediction(10., valid=False), prediction(10., speed=2.),
    prediction(10., speed=math.nan), prediction(10., confidence=.1), prediction(10., confidence=math.nan),
    prediction(10., center_ground=None), prediction(10., center_ground=np.zeros((2, 3))),
    prediction(10., center_ground=np.array([[0., 0.], [1., math.nan]])),
    prediction(10., polygon_ground=None), prediction(10., polygon_ground=np.array([[0., 0.]])),
    prediction(10., center_ground=np.array([[10., 0.], [11., 1.]])),
    prediction(10., center_ground=np.array([[0., 0.], [-1., 0.]]))])
def test_invalid_prediction_never_falls_back_to_the_previous_suggestion(bad):
    est = estimator()
    assert est.update(prediction(60.), 0.).valid
    row = est.update(bad, .0625)
    assert not row.valid and math.isnan(row.angle_deg)
    assert row.source == "steering_wheel_corridor" and row.measurement_kind == "unavailable"


def test_invalid_time_and_missing_vehicle_parameters_are_unavailable():
    est = estimator()
    assert est.update(prediction(60.), 0.).valid
    assert not est.update(prediction(0.), math.nan).valid
    empty = CorridorSteeringEstimator({}, "clip.mp4").update(prediction(60.), 0.)
    assert not empty.valid and "轴距" in empty.note


def test_constructor_compatibility_and_measured_vehicle_parameters():
    est = CorridorSteeringEstimator({"steering_wheel": {"wheelbase_m": 2.7, "steering_ratio": 15.,
        "parameters_estimated": True}}, {"wheelbase_m": 3., "steering_ratio": 18.})
    assert est.wheelbase == 3. and est.ratio == 18. and not est.parameters_estimated
