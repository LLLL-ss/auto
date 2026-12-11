"""Keep current road guidance independent of motion extrapolation and its lag."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.prediction import constant_turn
from ruralav.types import PredictionOutput, RoadGuidanceOutput


def estimator():
    return CorridorSteeringEstimator({"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
    }})


def guidance(sign=1., **changes):
    values = dict(valid=True, confidence=.9, speed_mps=1.4,
                  target_x_m=15., target_y_m=sign*2., lookahead_m=15., distance_m=20.)
    values.update(changes)
    return RoadGuidanceOutput(**values)


def prediction(angle=-60., speed=1.4, **changes):
    curvature = math.tan(math.radians(angle/15.))/2.7
    yaw = math.degrees(speed*curvature)
    points, theta = constant_turn(speed, yaw, np.linspace(0., 3., 121))
    normal = np.column_stack((-np.sin(theta), np.cos(theta)))
    values = dict(valid=True, source="constant_speed_yaw", speed_mps=speed,
                  raw_speed_mps=speed, confidence=.95, yaw_rate_deg_s=yaw,
                  yaw_rate_std_deg_s=.05, motion_observation_status="observed",
                  speed_source="sensor", center_ground=points,
                  polygon_ground=np.vstack((points+normal, (points-normal)[::-1])))
    values.update(changes)
    return PredictionOutput(**values)


def expected_angle(road):
    return 15.*math.degrees(math.atan(2.7*2.*road.target_y_m/
                                      (road.target_x_m**2+road.target_y_m**2)))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_current_road_target_overrides_opposite_motion_prediction(sign):
    road = guidance(sign)
    row = estimator().update(prediction(-sign*60.), 1., road)
    assert row.valid and row.measurement_kind == "suggested"
    assert row.source == "steering_wheel_corridor"
    assert row.corridor_source == "visible_road_guidance"
    assert row.angle_deg == pytest.approx(expected_angle(road))
    assert row.raw_angle_deg == pytest.approx(expected_angle(road))
    assert row.corridor_target_x_m == 15. and row.corridor_target_y_m == sign*2.
    assert row.direction == ("left" if sign > 0 else "right")


def test_missing_road_guidance_never_falls_back_to_motion_or_previous_road():
    est = estimator()
    assert est.update(prediction(), 1., guidance()).valid
    missing = est.update(prediction(-90., speed=10.), 1.0625,
                         guidance(valid=False, reason="current road unsupported"))
    assert not missing.valid and math.isnan(missing.angle_deg)
    assert missing.note == "current road unsupported"
    assert missing.direction == "unknown"


@pytest.mark.parametrize("missing_prediction", [None, PredictionOutput()])
def test_reliable_road_target_does_not_require_valid_motion_prediction(missing_prediction):
    road = guidance()
    row = estimator().update(missing_prediction, 1., road)
    assert row.valid and row.angle_deg == pytest.approx(expected_angle(road))
    assert row.speed_mps == road.speed_mps
    assert math.isnan(row.yaw_rate_deg_s)


@pytest.mark.parametrize("noise", [10., math.nan])
def test_low_speed_yaw_noise_does_not_veto_independent_current_road(noise):
    motion = prediction(yaw_rate_std_deg_s=noise)
    row = estimator().update(motion, 1., guidance())
    assert row.valid and row.angle_deg > 0.
    assert row.corridor_source == "visible_road_guidance"


@pytest.mark.parametrize("speed", [0., .2, .8, math.nan])
def test_stopped_or_extremely_slow_guidance_cannot_reuse_old_angle(speed):
    est = estimator()
    assert est.update(prediction(), 1., guidance()).valid
    row = est.update(prediction(speed=10.), 1.0625, guidance(speed_mps=speed))
    assert not row.valid and math.isnan(row.angle_deg)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_real_road_reversal_hides_old_opposite_turn_then_converges(sign):
    est = estimator()
    for index in range(16):
        row = est.update(prediction(), index/16., guidance(sign))
    assert row.valid and row.angle_deg*sign > 10.
    new_road = guidance(-sign)
    rows = [est.update(prediction(), 1.+index/16., new_road) for index in range(48)]
    assert any(not row.valid for row in rows), "old opposite turn must be withdrawn during reversal"
    assert all(not row.valid or row.angle_deg*sign <= 8. for row in rows)
    assert rows[-1].valid
    assert rows[-1].angle_deg == pytest.approx(expected_angle(new_road), abs=.1)
    assert rows[-1].direction == ("right" if sign > 0 else "left")


@pytest.mark.parametrize("sign", [-1., 1.])
def test_switching_from_motion_to_road_discards_old_filter_and_direction(sign):
    est = estimator()
    old = est.update(prediction(-sign*90., speed=10.), 1.)
    assert old.valid and old.angle_deg*sign < -80.
    road = guidance(sign)
    current = est.update(prediction(-sign*90.), 1.0625, road)
    assert current.valid and current.angle_deg == pytest.approx(expected_angle(road))
    assert current.corridor_source == "visible_road_guidance"
    assert current.angle_rate_deg_s == 0.


def test_disabled_guidance_keeps_legacy_motion_mode():
    motion = prediction(-60., speed=10.)
    road = guidance(enabled=False, valid=False)
    baseline = estimator().update(motion, 1.)
    with_disabled = estimator().update(motion, 1., road)
    assert baseline.valid and with_disabled.valid
    assert with_disabled.angle_deg == pytest.approx(baseline.angle_deg)
    assert with_disabled.angle_deg == pytest.approx(-60., abs=.01)
    assert with_disabled.corridor_source == "motion_prediction"


def test_switching_back_to_legacy_drops_road_target_filter():
    est = estimator()
    assert est.update(None, 1., guidance()).angle_deg > 0.
    motion = prediction(-70., speed=10.)
    row = est.update(motion, 1.0625, replace(guidance(), enabled=False))
    assert row.valid and row.angle_deg == pytest.approx(-70., abs=.01)
    assert row.corridor_source == "motion_prediction"
