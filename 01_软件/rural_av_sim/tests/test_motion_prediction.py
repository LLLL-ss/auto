"""Analytic trajectory, causal inputs, projection and export contract checks."""
import csv
import math

import cv2
import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor, constant_turn, project_band
from ruralav.speed import SpeedSource
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VisualMotion


@pytest.mark.parametrize("offset", [-3., -1., 0., .3, 1., 3.])
def test_band_clipping_preserves_crossings_and_vertex_order(offset):
    from ruralav.planning.prediction import _clip_polygon

    points = np.array([[1., 0.], [-1., 1.], [0., 2.], [-1., 3.], [1., 4.], [-2., 2.]])
    reference = []
    for a, b in zip(np.roll(points, 1, axis=0), points):
        if (a[0] >= -offset) != (b[0] >= -offset):
            reference.append(a + (a[0]+offset)/(a[0]-b[0])*(b-a))
        if b[0] >= -offset:
            reference.append(b)
    clipped = _clip_polygon(points, np.array([1., 0.]), offset)
    np.testing.assert_allclose(clipped, np.asarray(reference).reshape(-1, 2), atol=1e-12)


def camera():
    return CameraModel(1280, 720, 2314.65, 2314.65, 640., 360., .008, -.012)


def motion(rate=-13.5):
    return VisualMotion(valid=True, yaw_rate_deg_s=rate, confidence=.95)


def predictor():
    return MotionPredictor(load_config(), camera(), {"cam_height_m": 1.5})


def test_ctrv_right_turn_matches_analytic_circle_and_left_is_mirror():
    p, _ = predictor().predict(motion(), 20 / 3.6, "osd_csv_causal")
    assert p.valid and p.horizon_s == 3.
    radius = (20 / 3.6) / math.radians(-13.5)
    assert p.displacement_forward_m == pytest.approx(radius * math.sin(math.radians(-40.5)), abs=1e-10)
    assert p.displacement_left_m == pytest.approx(radius * (1 - math.cos(math.radians(-40.5))), abs=1e-10)
    assert p.heading_change_deg == pytest.approx(-40.5)
    left, _ = predictor().predict(motion(13.5), 20 / 3.6, "osd_csv_causal")
    assert left.displacement_forward_m == pytest.approx(p.displacement_forward_m)
    assert left.displacement_left_m == pytest.approx(-p.displacement_left_m)


def test_straight_and_tiny_yaw_limit_has_no_numerical_cancellation():
    straight, _ = constant_turn(5., 0., [0., 1., 3.])
    assert np.array_equal(straight, [[0., 0.], [5., 0.], [15., 0.]])
    tiny, _ = constant_turn(5., 1e-10, [3.])
    assert tiny[0, 0] == pytest.approx(15.)
    assert tiny[0, 1] > 0.


def test_prediction_displacement_uses_actual_shortened_time():
    p, polygon = predictor().predict(motion(40.), 20., "osd_csv_causal")
    assert p.horizon_s == pytest.approx(1.25)  # 25-m travel bound wins.
    expected, _ = constant_turn(20., 40., [p.horizon_s])
    assert np.allclose(expected[-1], [p.displacement_forward_m, p.displacement_left_m])
    assert p.heading_change_deg <= 80.


def test_no_old_corridor_is_returned_after_input_loss():
    pred = predictor()
    assert pred.predict(motion(), 5.)[0].valid
    for observation, speed in [(VisualMotion(), 5.), (motion(), math.nan), (motion(), -1.),
                               (VisualMotion(valid=True, confidence=.1, yaw_rate_deg_s=10.), 5.)]:
        result, polygon = pred.predict(observation, speed)
        assert not result.valid and polygon is None and result.center_ground is None


def test_unknown_scale_never_fabricates_metric_displacement():
    result, polygon = MotionPredictor(load_config(), camera()).predict(motion(), 5.)
    assert not result.valid and polygon is None and math.isnan(result.displacement_forward_m)


def test_projection_is_finite_bounded_and_retains_full_ground_prediction():
    p, polygon = predictor().predict(motion(), 20 / 3.6)
    assert p.valid and polygon is not None
    assert len(p.center_ground) == 121
    assert np.isfinite(polygon).all()
    assert (polygon >= 0).all()
    assert (polygon[:, 0] <= 1279.000001).all() and (polygon[:, 1] <= 719.000001).all()
    assert abs(cv2.contourArea(polygon.astype(np.float32))) > 0
    assert p.displacement_left_m < -5.


def test_calibrated_and_height_scaled_projection_match():
    band = np.array([[0., 1.], [20., 1.], [20., -1.], [0., -1.]])
    cam = camera()
    scaled = project_band(band, cam, 1.5)
    cam.height_m, cam.calibrated = 1.5, True
    metric = project_band(band, cam, 1.)
    assert np.allclose(scaled, metric)


@pytest.mark.parametrize("factor", [-1e6, -1., 1e-6, 1e6])
def test_homography_sign_and_scale_do_not_change_visible_corridor(factor):
    cam = camera()
    cam.height_m, cam.calibrated = 1.5, True
    ground = np.array([[5., -2.], [5., 2.], [10., -2.], [10., 2.], [30., -3.], [30., 3.]])
    u, v = cam.ground_to_image(ground[:, 0], ground[:, 1])
    cam.H, _ = cv2.findHomography(np.c_[u, v], ground, 0)
    band = np.array([[0., 1.], [20., 1.], [20., -1.], [0., -1.]])
    original = project_band(band, cam, 1.)
    cam.H *= factor
    scaled = project_band(band, cam, 1.)
    assert original is not None and scaled is not None
    assert np.allclose(original, scaled, atol=1e-6)


@pytest.mark.parametrize("speed,rate", [(0., 0.), (.1, 13.5)])
def test_stationary_or_impossible_small_radius_has_no_degenerate_band(speed, rate):
    p, polygon = predictor().predict(motion(rate), speed)
    assert p.valid and polygon is None and p.polygon_ground is None


def test_speed_is_causal_and_gaps_do_not_fall_back_to_constant(tmp_path):
    path = tmp_path / "speed.csv"
    path.write_text("t_s,speed_kmh\n2,20\n0,30\n2,21\n4,\n5,999\n6,40\n", encoding="utf-8")
    cfg = load_config(overrides={"prediction": {"osd_csv": str(path), "speed_max_age_s": 1.5}})
    speed = SpeedSource(cfg)
    assert math.isnan(speed.observed_at(-.01)[0])
    assert speed.observed_at(1.) == (30 / 3.6, "osd_csv_causal")
    assert speed.observed_at(2.1)[0] == 21 / 3.6
    assert math.isnan(speed.observed_at(3.6)[0])
    assert math.isnan(speed.observed_at(5.)[0])
    # Default hold (3 s since v0.23.0): still a past reading, never the configured constant, and it expires.
    default = SpeedSource(load_config(overrides={"prediction": {"osd_csv": str(path)}}))
    assert default.observed_at(4.9)[0] == 21 / 3.6 and math.isnan(default.observed_at(5.1)[0])


def test_rows_dropped_for_a_misread_unit_are_recovered_from_the_stored_ocr_text(tmp_path):
    path = tmp_path / "speed.csv"
    path.write_text("t_s,speed_kmh,raw_speed\n0,29,29KM/H\n0.5,,29RM/H\n1,,30M/H\n1.5,,ORM/H\n2,,H\n"
                    "2.5,,TKM/H\n3,,2026-08-13\n3.5,,31/H\n", encoding="utf-8")
    speed = SpeedSource(load_config(overrides={"prediction": {"osd_csv": str(path)}}))
    assert speed.recovered == 3                       # 29RM/H, 30M/H, 31/H
    assert speed.observed_at(.6)[0] == 29 / 3.6 and speed.observed_at(1.1)[0] == 30 / 3.6
    # "ORM/H" parses as 0 km/h: an implausible drop from 30 within half a second is not accepted.
    assert speed.observed_at(1.6)[0] == 30 / 3.6
    assert speed.observed_at(3.6)[0] == 31 / 3.6
    assert speed.observation_key_at(.6) == .5         # a recovered row is its own observation
    off = SpeedSource(load_config(overrides={"prediction": {"osd_csv": str(path), "recover_osd_speed": False}}))
    assert off.recovered == 0 and off.observed_at(1.1)[0] == 29 / 3.6


def test_speed_text_parser_accepts_misread_units_but_not_other_text():
    from ruralav.osd import parse_speed_candidates as parse
    assert parse("39KM/H") == [39.] and parse("29RM/H") == [29.] and parse("44M/H") == [44.]
    assert parse("48H") == [48.] and parse("26RI/H") == [26.] and 59. in parse("S9KM/H")
    for text in ("H", "AH", "TKM/H", "2026-08-13", "24mmH", "", None, "999KM/H"):
        assert parse(text) == []


@pytest.mark.parametrize("key,value", [("horizon_s", math.nan), ("width_m", -1.), ("margin_m", -1.),
    ("max_heading_change_deg", 100.), ("speed_max_age_s", math.nan), ("speed_source", "future")])
def test_invalid_prediction_configuration_is_rejected(key, value):
    with pytest.raises(ConfigError):
        load_config(overrides={"prediction": {key: value}})


def test_prediction_csv_roundtrip_and_invalid_values_are_blank(tmp_path):
    from ruralav.export import FrameCSV, PredictionCSV
    result = FrameResult(301, 18.8125, RoadGeometry(), SteeringOutput())
    result.prediction, result.corridor_px = predictor().predict(motion(), 20 / 3.6)
    for cls, name in [(FrameCSV, "frames.csv"), (PredictionCSV, "prediction.csv")]:
        writer = cls(tmp_path / name, 12) if cls is FrameCSV else cls(tmp_path / name)
        if cls is FrameCSV:
            writer.write(result, {})
        else:
            writer.write(result)
        writer.close()
        with (tmp_path / name).open(encoding="utf-8-sig", newline="") as f:
            row = next(csv.DictReader(f))
        assert None not in row
        assert row["prediction_valid"] == "1"
        assert float(row["prediction_left_m"]) == pytest.approx(result.prediction.displacement_left_m, abs=1e-6)
