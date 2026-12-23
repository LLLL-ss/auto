"""Visible-road guidance uses fresh, connected pavement in physical units."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import RoadGeometry


def scene(sign=1., *, calibrated=True):
    camera = CameraModel(1280, 720, 650., 650., 640., 360., .14, 0.,
                         height_m=1.5, calibrated=calibrated)
    x = np.linspace(5., 25., 401)
    points = np.c_[x, sign * .01 * x * x]
    tangent = np.c_[np.ones(len(x)), sign * .02 * x]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    left, right = points + 3. * normal, points - 3. * normal
    polygon = np.vstack((left, right[::-1]))
    pixels = np.column_stack(camera.ground_to_image(*polygon.T))
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [np.rint(pixels).astype(np.int32)], 1)
    reference_px = np.column_stack(camera.ground_to_image(*points.T))
    road = RoadGeometry(
        status="ok", confidence=.9, unit=camera.unit, path_model="polyline",
        ref_ground=points, ref_px=reference_px, center_ground=points.copy(),
        center_px=reference_px.copy(), left_ground=left, right_ground=right,
        path_camera=camera, support_mask=mask, width=6.,
        x_near=5., x_far=25., conf_parts={"paired_visible": 1., "bilateral": 1.})
    cfg = {"road_guidance": {
        "enabled": True, "min_speed_mps": .8, "min_confidence": .45,
        "confirm_s": .12, "min_length_m": 3., "preview_distance_m": 8.,
        "max_distance_m": 25., "width_m": 1.8, "margin_m": .25,
        "min_visible_height_ratio": .08}}
    return cfg, camera, road


def warm(estimator, road, *, start=0., speed=1.4):
    return [estimator.update(road, start + index / 16., speed)
            for index in range(3)][-1]


def assert_supported_polygon(result, mask):
    assert result.polygon_px is not None
    pixels = np.asarray(result.polygon_px)
    assert pixels.ndim == 2 and pixels.shape[1] == 2
    assert np.isfinite(pixels).all()
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(raster, [np.rint(pixels).astype(np.int32)], 1)
    covered = raster > 0
    assert covered.any()
    assert np.mean(mask[covered] > 0) >= .99


def test_left_and_right_road_guidance_are_mirrors_and_stay_on_pavement():
    outputs = []
    for sign in (1., -1.):
        cfg, camera, road = scene(sign)
        result = warm(VisibleRoadGuidance(cfg, camera), road)
        assert result.enabled and result.valid
        assert result.source == "visible_road_guidance"
        assert result.target_x_m > 0. and sign * result.target_y_m > 0.
        assert result.distance_m >= cfg["road_guidance"]["min_length_m"]
        assert result.lookahead_m > 0. and result.speed_mps == pytest.approx(1.4)
        assert result.polygon_ground is not None
        # The visible path starts ahead of the camera. An origin-to-path
        # connector must never be passed off as observed road geometry.
        assert np.min(result.center_ground[:, 0]) >= 4.9
        assert_supported_polygon(result, road.support_mask)
        outputs.append(result)
    left, right = outputs
    assert right.target_x_m == pytest.approx(left.target_x_m, abs=.03)
    assert right.target_y_m == pytest.approx(-left.target_y_m, abs=.03)
    assert right.distance_m == pytest.approx(left.distance_m, abs=.05)


def test_three_distinct_current_frames_confirm_guidance():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert not estimator.update(road, 0., 1.4).valid
    assert not estimator.update(road, 1. / 16., 1.4).valid
    assert estimator.update(road, 2. / 16., 1.4).valid


@pytest.mark.parametrize("interval", [.18, .228, .313])
def test_three_fresh_frames_confirm_at_measured_low_live_analysis_rates(interval):
    cfg, camera, road = scene()
    cfg["road_guidance"].update(max_gap_s=.35, window_s=.70)
    estimator = VisibleRoadGuidance(cfg, camera)
    assert not estimator.update(road, 0., 1.4).valid
    assert not estimator.update(road, interval, 1.4).valid
    assert estimator.update(road, 2 * interval, 1.4).valid


def test_unexpected_stall_still_restarts_a_confirmed_live_cadence():
    cfg, camera, road = scene()
    cfg["road_guidance"].update(max_gap_s=.35, window_s=.70)
    estimator = VisibleRoadGuidance(cfg, camera)
    for t in (0., .228, .456):
        result = estimator.update(road, t, 1.4)
    assert result.valid
    # The normal interval is 228 ms. This 379 ms gap adds 151 ms of jitter.
    assert not estimator.update(road, .835, 1.4).valid
    assert not estimator.update(road, 1.063, 1.4).valid
    assert estimator.update(road, 1.291, 1.4).valid


def test_repeated_timestamp_cannot_accumulate_current_road_confirmation():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    for _ in range(5):
        assert not estimator.update(road, 0., 1.4).valid
    assert not estimator.update(road, 1. / 16., 1.4).valid
    assert estimator.update(road, 2. / 16., 1.4).valid


@pytest.mark.parametrize("interval", [.20, .40, .60])
def test_three_fresh_camera_frames_confirm_guidance_at_carla_five_fps(interval):
    cfg, camera, road = scene()
    cfg["road_guidance"].update(max_gap_s=.65, window_s=1.30)
    estimator = VisibleRoadGuidance(cfg, camera)

    assert not estimator.update(road, 0., 1.4).valid
    assert not estimator.update(road, interval, 1.4).valid
    assert estimator.update(road, 2 * interval, 1.4).valid


def test_a_dropped_camera_interval_restarts_guidance_confirmation():
    cfg, camera, road = scene()
    cfg["road_guidance"].update(max_gap_s=.65, window_s=1.30)
    estimator = VisibleRoadGuidance(cfg, camera)

    assert not estimator.update(road, 0., 1.4).valid
    assert not estimator.update(road, .20, 1.4).valid
    assert not estimator.update(road, .90, 1.4).valid
    assert not estimator.update(road, 1.10, 1.4).valid
    assert estimator.update(road, 1.30, 1.4).valid


@pytest.mark.parametrize("speed", [0., .2, .8])
def test_a_known_stop_or_crawl_can_use_only_the_current_supported_road(speed):
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    first_slow = estimator.update(road, 3. / 16., speed)
    second_slow = estimator.update(road, 4. / 16., speed)
    third_slow = estimator.update(road, 5. / 16., speed)
    assert not first_slow.valid and not second_slow.valid and not third_slow.valid
    stopped = estimator.update(road, 6. / 16., speed)
    assert stopped.valid
    assert stopped.speed_mps == pytest.approx(speed)
    assert_supported_polygon(stopped, road.support_mask)
    # A stop never authorizes a cached path when today's pavement is missing.
    missing = replace(road, support_mask=np.zeros_like(road.support_mask))
    rejected = estimator.update(missing, 7. / 16., speed)
    assert not rejected.valid and rejected.polygon_px is None


def test_an_unidentifiable_speed_does_not_hold_the_previous_corridor():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    stopped = estimator.update(road, 3. / 16., math.nan)
    assert not stopped.valid
    assert stopped.polygon_px is None


@pytest.mark.parametrize("change", [
    {"status": "hold"}, {"status": "fail"}, {"confidence": .2},
    {"conf_parts": {"motion_guided": 1.}},
    {"conf_parts": {"verge_hold": 1.}},
])
def test_old_or_low_confidence_road_cannot_refresh_visible_guidance(change):
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    rejected = estimator.update(replace(road, **change), 3. / 16., 1.4)
    assert not rejected.valid and rejected.polygon_px is None


def test_current_pavement_is_required_even_when_path_confidence_is_high():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    rejected = estimator.update(replace(road, support_mask=None), 3. / 16., 1.4)
    assert not rejected.valid and rejected.polygon_px is None
    road.support_mask[:] = 0
    assert not warm(VisibleRoadGuidance(cfg, camera), road).valid


def test_metres_are_not_invented_without_calibration_or_height_scale():
    cfg, camera, road = scene(calibrated=False)
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert not result.valid and result.polygon_px is None


def test_known_height_normalised_road_matches_the_calibrated_metric_geometry():
    cfg, camera, road = scene()
    metric = warm(VisibleRoadGuidance(cfg, camera), road)
    normal_camera = replace(camera, height_m=1., calibrated=False)
    normal_road = replace(
        road, unit="h", path_camera=normal_camera, width=road.width / 1.5,
        ref_ground=road.ref_ground / 1.5, center_ground=road.center_ground / 1.5,
        left_ground=road.left_ground / 1.5, right_ground=road.right_ground / 1.5,
        x_near=road.x_near / 1.5, x_far=road.x_far / 1.5)
    normal = warm(VisibleRoadGuidance(cfg, normal_camera, {"cam_height_m": 1.5}), normal_road)
    assert metric.valid and normal.valid
    assert normal.target_x_m == pytest.approx(metric.target_x_m, abs=.03)
    assert normal.target_y_m == pytest.approx(metric.target_y_m, abs=.03)
    assert normal.distance_m == pytest.approx(metric.distance_m, abs=.05)
    assert np.min(normal.center_ground[:, 0]) >= 4.9


def test_middle_pavement_gap_is_not_bridged_to_reach_a_far_supported_section():
    cfg, camera, road = scene()
    rows, columns = np.indices(road.support_mask.shape)
    ground_x, _ = camera.image_to_ground(columns, rows)
    ground_x = ground_x.reshape(road.support_mask.shape)
    road.support_mask[(ground_x >= 11.) & (ground_x <= 14.)] = 0
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    # A supported fragment can remain available, but one polygon must never
    # connect the near fragment to the far one across the missing pavement.
    if result.valid:
        points = np.asarray(result.center_ground)
        assert points[:, 0].max() < 11. or points[:, 0].min() > 14.
        assert_supported_polygon(result, road.support_mask)
    else:
        assert result.polygon_px is None


def test_centerline_support_alone_cannot_justify_full_vehicle_width():
    cfg, camera, road = scene()
    road.support_mask[:] = 0
    cv2.polylines(road.support_mask, [np.rint(road.ref_px).astype(np.int32)], False, 1, 3)
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert not result.valid and result.polygon_px is None


def offset_reference(road, camera, distance):
    tangent = np.gradient(road.ref_ground, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    points = road.ref_ground + distance * normal
    pixels = np.column_stack(camera.ground_to_image(*points.T))
    return replace(road, ref_ground=points, ref_px=pixels)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_verge_reference_is_adjusted_inward_without_shrinking_vehicle_width(sign):
    cfg, camera, road = scene(sign)
    road = offset_reference(road, camera, sign * 2.6)
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert result.valid
    assert result.width_m == pytest.approx(2.3)
    polygon = np.asarray(result.polygon_ground)
    sides = polygon[:len(polygon)//2], polygon[len(polygon)//2:][::-1]
    assert np.linalg.norm(sides[0] - sides[1], axis=1) == pytest.approx(2.3, abs=1e-6)
    assert_supported_polygon(result, road.support_mask)


def test_lateral_adjustment_cannot_exceed_the_configured_limit_to_find_road():
    cfg, camera, road = scene()
    road = offset_reference(road, camera, 2.6)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = .3
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert not result.valid and result.polygon_px is None


def test_real_narrow_road_is_rejected_instead_of_narrowing_the_band():
    cfg, camera, road = scene()
    tangent = np.gradient(road.ref_ground, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    narrow = np.vstack((road.ref_ground + .9 * normal,
                        (road.ref_ground - .9 * normal)[::-1]))
    pixels = np.column_stack(camera.ground_to_image(*narrow.T))
    road.support_mask[:] = 0
    cv2.fillPoly(road.support_mask, [np.rint(pixels).astype(np.int32)], 1)
    road.width = 1.8
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert not result.valid and result.polygon_px is None


def test_local_occlusion_does_not_create_an_abrupt_lateral_detour():
    cfg, camera, road = scene()
    rows, columns = np.indices(road.support_mask.shape)
    ground_x, ground_y = camera.image_to_ground(columns, rows)
    ground_x = ground_x.reshape(road.support_mask.shape)
    ground_y = ground_y.reshape(road.support_mask.shape)
    # A small central foreground object occludes the reference. Guidance
    # cannot turn independent cross-section fits into an avoidance planner.
    hole = ((ground_x >= 10.) & (ground_x <= 11.)
            & (np.abs(ground_y - .01 * ground_x ** 2) <= .3))
    road.support_mask[hole] = 0
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    if result.valid:
        assert result.center_ground[:, 0].max() < 10.
        assert_supported_polygon(result, road.support_mask)
    else:
        assert result.polygon_px is None
