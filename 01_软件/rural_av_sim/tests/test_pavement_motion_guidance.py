"""Motion previews need fresh normal-speed evidence and current full width."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import constant_turn
from ruralav.planning.road_guidance import PavementSupportedMotionGuidance
from ruralav.types import PredictionOutput


def scene(sign=1.):
    camera = CameraModel(1280, 720, 650., 650., 640., 360., .14, 0., 1.5, True)
    speed, yaw = 5., sign * 3.
    visible, heading = constant_turn(speed, yaw, np.linspace(1., 5., 401))
    normal = np.c_[-np.sin(heading), np.cos(heading)]
    ground_polygon = np.vstack((visible + 3. * normal, (visible - 3. * normal)[::-1]))
    pixels = np.column_stack(camera.ground_to_image(*ground_polygon.T))
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.rint(pixels).astype(np.int32)], 1)
    points, _ = constant_turn(speed, yaw, np.linspace(0., 3., 81))
    prediction = PredictionOutput(
        valid=True, source="constant_speed_yaw", confidence=.9, speed_mps=speed,
        raw_speed_mps=speed, speed_source="osd_csv_causal", yaw_rate_deg_s=yaw,
        yaw_rate_std_deg_s=.1, motion_observation_status="observed",
        horizon_s=3., center_ground=points, displacement_forward_m=float(points[-1, 0]),
        displacement_left_m=float(points[-1, 1]))
    cfg = {"road_guidance": {"enabled": True, "min_confidence": .45,
        "min_speed_mps": .8, "confirm_s": .12, "min_length_m": 3.,
        "max_distance_m": 25., "preview_distance_m": 8.,
        "width_m": 1.8, "margin_m": .25, "min_visible_height_ratio": .08,
        "max_lateral_adjustment_m": 1.8}}
    return cfg, camera, prediction, mask


def warm(estimator, prediction, mask, speed=5.):
    return [estimator.update(prediction, index/16., mask, speed) for index in range(3)][-1]


def test_current_motion_preview_left_and_right_are_mirrors_without_changing_prediction():
    results = []
    for sign in (1., -1.):
        cfg, camera, prediction, mask = scene(sign)
        previous = {key: value.copy() if isinstance(value, np.ndarray) else value
                    for key, value in vars(prediction).items()}
        estimator = PavementSupportedMotionGuidance(cfg, camera)
        assert not estimator.update(prediction, 0., mask, 5.).valid
        assert not estimator.update(prediction, 1./16., mask, 5.).valid
        result = estimator.update(prediction, 2./16., mask, 5.)
        assert result.valid and result.source == "pavement_supported_motion_preview"
        assert result.confidence <= .55
        assert "完整路面带宽复核" in result.reason and "非3秒位移" in result.reason
        assert sign * result.target_y_m > 0.
        assert result.distance_m <= 25.
        # The preview follows this motion circle exactly, with no lateral
        # search that could turn off-road motion into a different path.
        curvature = math.radians(prediction.yaw_rate_deg_s)/prediction.speed_mps
        x, y = result.center_ground.T
        assert 2.*y/(x*x+y*y) == pytest.approx(curvature, abs=2e-5)
        for key, value in previous.items():
            if isinstance(value, np.ndarray):
                assert np.array_equal(getattr(prediction, key), value)
            elif isinstance(value, float) and math.isnan(value):
                assert math.isnan(getattr(prediction, key))
            else:
                assert getattr(prediction, key) == value
        results.append(result)
    assert results[0].target_x_m == pytest.approx(results[1].target_x_m, abs=.03)
    assert results[0].target_y_m == pytest.approx(-results[1].target_y_m, abs=.03)


@pytest.mark.parametrize("change", [
    {"valid": False}, {"source": "wiper_short_motion_prediction"},
    {"motion_observation_status": "occlusion_rejected"},
    {"motion_observation_status": "missing"}, {"wiper_guard_active": True},
    {"motion_observation_age_s": .1}, {"yaw_rate_std_deg_s": math.nan},
    {"yaw_rate_std_deg_s": -.1}, {"confidence": .2},
    {"raw_speed_mps": 2.}, {"raw_speed_mps": 0.},
    {"speed_mps": 1.9}, {"speed_mps": math.nan},
])
def test_invalid_or_bridged_motion_never_borrows_previous_confirmation(change):
    cfg, camera, prediction, mask = scene()
    estimator = PavementSupportedMotionGuidance(cfg, camera)
    assert warm(estimator, prediction, mask).valid
    result = estimator.update(replace(prediction, **change), 3./16., mask, 5.)
    assert not result.valid and result.polygon_px is None
    assert not estimator.update(prediction, 4./16., mask, 5.).valid


@pytest.mark.parametrize("speed", [0., .8, 1.4, 2., math.nan])
def test_current_low_speed_cannot_be_hidden_by_a_fast_prediction(speed):
    cfg, camera, prediction, mask = scene()
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask, speed)
    assert not result.valid and result.polygon_px is None


def test_offroad_motion_has_no_spatial_preview_even_with_precise_motion():
    cfg, camera, prediction, mask = scene()
    mask[:] = 0
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask)
    assert not result.valid and result.polygon_px is None
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, None)
    assert not result.valid and result.polygon_px is None


def test_motion_heading_is_not_shifted_to_fit_a_different_supported_path():
    cfg, camera, prediction, mask = scene()
    # The observed road bends left; a corresponding rightward motion arc
    # cannot be relabelled as a supported leftward guidance path.
    prediction = replace(prediction, yaw_rate_deg_s=-prediction.yaw_rate_deg_s)
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask)
    if result.valid:
        assert result.target_y_m < 0.
        assert result.center_ground[:, 1].max() <= 0.
        assert result.center_ground[:, 0].max() < 15.
    else:
        assert result.polygon_px is None


def test_current_internal_pavement_hole_cannot_be_bridged_or_side_stepped():
    cfg, camera, prediction, mask = scene()
    rows, columns = np.indices(mask.shape)
    ground_x, _ = camera.image_to_ground(columns, rows)
    ground_x = ground_x.reshape(mask.shape)
    mask[(ground_x >= 10.) & (ground_x <= 12.)] = 0
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask)
    if result.valid:
        assert result.center_ground[:, 0].max() < 10.
    else:
        assert result.polygon_px is None


def test_missing_scale_cannot_fabricate_metric_motion_preview():
    cfg, camera, prediction, mask = scene()
    camera = replace(camera, calibrated=False)
    result = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask)
    assert not result.valid and result.polygon_px is None


def test_selfcal_height_and_calibrated_motion_preview_agree():
    cfg, camera, prediction, mask = scene()
    metric = warm(PavementSupportedMotionGuidance(cfg, camera), prediction, mask)
    normal_camera = replace(camera, height_m=1., calibrated=False)
    normal = warm(PavementSupportedMotionGuidance(cfg, normal_camera, {"cam_height_m": 1.5}),
                  prediction, mask)
    assert metric.valid and normal.valid
    assert normal.target_x_m == pytest.approx(metric.target_x_m, abs=.03)
    assert normal.target_y_m == pytest.approx(metric.target_y_m, abs=.03)
    assert normal.distance_m == pytest.approx(metric.distance_m, abs=.05)
