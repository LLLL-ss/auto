"""Reference robustness and failure boundaries, independent of vehicle yaw."""
import csv
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.export import ReferenceCSV, SteeringCSV
from ruralav.planning.reference_filter import AngleReferenceFilter
from ruralav.planning.steering import SteeringEstimator
from ruralav.types import FrameResult, VisualMotion
from test_steering import cam, road, VEH


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_steps_reversals_and_jitter_obey_both_limits(fps):
    f = AngleReferenceFilter(angle_limit=35.)
    rng = np.random.default_rng(84)
    previous, previous_rate = None, 0.
    for k in range(8*fps):
        target = (0 if k < fps else 30 if k < 3*fps else -34 if k < 5*fps else 0)
        result = f.update(target + rng.normal(0, .15), k/fps)
        if result.valid and previous is not None:
            rate = (result.value - previous) * fps
            assert abs(rate) <= 45. + 1e-8
            assert abs((rate - previous_rate) * fps) <= 180. + 1e-7
            previous_rate = rate
        if result.valid:
            assert abs(result.value) <= 35. + 1e-8
            previous = result.value
    assert abs(result.value) < .5


def test_repeated_timestamp_cannot_add_history_or_jump_to_a_new_target():
    f = AngleReferenceFilter()
    for k in range(6):
        result = f.update(2., k/16)
    for _ in range(20):
        assert f.update(70., 5/16) == result
    assert f.update(2., 6/16).value == pytest.approx(2.)


@pytest.mark.parametrize("bad_t", [-1., 1., float("nan")])
def test_time_discontinuity_withdraws_reference_and_rewarms(bad_t):
    f = AngleReferenceFilter()
    for k in range(5):
        result = f.update(20., k/16)
    segment = result.segment
    result = f.update(-30., bad_t)
    assert not result.valid and math.isnan(result.value)
    assert result.segment > segment


def test_single_large_straight_road_impulse_is_rejected():
    f = AngleReferenceFilter()
    samples = [0.] * 20 + [70.] + [0.] * 20
    values = [f.update(x, k/16).value for k, x in enumerate(samples)]
    assert max(abs(x) for x in values if math.isfinite(x)) == 0.


def test_short_visible_path_never_extrapolates_to_a_pursuit_point():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    g = road(0., 0., .02)
    g.x_far = 2.
    for k in range(5):
        result = st.update(g, 10., k/16)
    assert not result.front_wheel_reference_valid
    assert math.isnan(result.front_wheel_deg) and math.isnan(result.target_x_m)
    assert "可见" in result.command_reason


def test_effective_lookahead_uses_actual_visible_point_distance():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    g = road(1., 0., 0.)
    g.x_near, g.x_far = 8., 20.
    for k in range(3):
        result = st.update(g, 3., k/16)
    actual = math.hypot(8.+1.5, 1.)
    assert result.lookahead_m == pytest.approx(actual)
    assert result.curvature_1pm == pytest.approx(2./actual**2)
    assert result.front_wheel_deg == pytest.approx(math.degrees(math.atan(3*2/actual**2)))


@pytest.mark.parametrize("change", ["nan_conf", "nan_coef", "inferred", "one_boundary", "support"])
def test_unsupported_road_withdraws_reference_even_with_valid_yaw(change):
    st = SteeringEstimator(load_config(), cam(True), VEH)
    g = road(.5, 0., 0.)
    for k in range(4):
        result = st.update(g, 6., k/16)
    assert result.front_wheel_reference_valid
    if change == "nan_conf": g.confidence = math.nan
    if change == "nan_coef": g.ref_coef[1] = math.nan
    if change == "inferred": g.conf_parts["inferred_fraction"] = .7
    if change == "one_boundary": g.conf_parts["bilateral"] = .1
    if change == "support": g.support_mask = np.zeros((180, 320), np.uint8)
    result = st.update(g, 6., 4/16)
    assert not result.front_wheel_reference_valid and not result.path_reference_valid
    assert math.isnan(result.front_wheel_deg)


@pytest.mark.parametrize("speed", [float("nan"), -2., float("inf")])
def test_invalid_speed_cannot_produce_a_wheel_reference(speed):
    st = SteeringEstimator(load_config(), cam(True), VEH)
    result = st.update(road(.5, 0., 0.), speed, 0.)
    assert not result.front_wheel_reference_valid


@pytest.mark.parametrize("limit", [None, 0., -5., float("nan")])
def test_missing_or_invalid_steering_limit_is_not_replaced_by_an_invented_limit(limit):
    vehicle = {**VEH, "max_steer_deg": limit}
    st = SteeringEstimator(load_config(), cam(True), vehicle)
    for k in range(4):
        result = st.update(road(.5, 0., 0.), 6., k/16)
    assert not result.front_wheel_reference_valid and math.isnan(result.front_wheel_deg)


def test_straight_heading_keeps_a_real_lateral_correction():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    for k in range(8):
        result = st.update(road(1., 0., 0.), 6., k/16)
    assert result.road_heading_deg == 0.
    assert result.front_wheel_reference_valid and result.front_wheel_deg > 5.


def test_yaw_validity_cannot_be_used_as_reference_validity(tmp_path):
    s = SteeringEstimator(load_config(), cam(False), None).update(road(1., 0., 0.), 6., 0.)
    r = FrameResult(0, 0., road(1., 0., 0.), s, motion=VisualMotion(valid=True,
        direction="straight", turn_angle_deg=0., local_turn_angle_deg=0., confidence=.9))
    for writer, name in [(SteeringCSV, "steering.csv"), (ReferenceCSV, "steering_reference.csv")]:
        w = writer(tmp_path/name); w.write(r); w.close()
        with (tmp_path/name).open(encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle))
        assert row["front_wheel_reference_valid"] == "0"
        assert row["front_wheel_reference_deg"] == ""
        if name == "steering.csv": assert row["valid"] == "1"


@pytest.mark.parametrize("key,value", [("command_rate_limit_deg_s", -1),
    ("command_acceleration_limit_deg_s2", float("nan")), ("command_min_confidence", 2.)])
def test_invalid_filter_settings_rejected(key, value):
    with pytest.raises(ConfigError):
        load_config(overrides={"steering": {key: value}})
