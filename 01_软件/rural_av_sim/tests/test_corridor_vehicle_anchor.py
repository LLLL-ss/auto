"""Vehicle anchoring and currently supported junction connections."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.planning.guidance_selection import RoadMotionGuidanceSelector
from ruralav.planning.prediction import constant_turn
from ruralav.types import RoadGeometry
from test_road_guidance import assert_supported_polygon, scene, warm


@pytest.mark.parametrize("sign", [-1., 1.])
def test_wide_road_reference_offset_does_not_translate_vehicle_corridor(sign):
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 1.8
    shifted = replace(road, ref_ground=road.ref_ground+[0., sign*1.5])
    result = warm(VisibleRoadGuidance(cfg, camera), shifted, speed=8.)
    assert result.valid
    assert abs(result.center_ground[0, 1]) <= .11
    assert_supported_polygon(result, road.support_mask)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_steady_bend_jitter_is_filtered_without_flattening_the_bend(sign):
    cfg, camera, road = scene(sign)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    filtered = VisibleRoadGuidance(cfg, camera)
    raw = VisibleRoadGuidance({"road_guidance": {**cfg["road_guidance"], "geometry_tau_s": 0.}}, camera)
    actual, baseline = [], []
    for index in range(32):
        current = replace(road, ref_ground=road.ref_ground+[0., .12 if index % 2 else -.12])
        a, b = (tracker.update(current, index/16., 8.) for tracker in (filtered, raw))
        if index >= 8:
            assert a.valid and b.valid
            assert a.target_y_m*sign > 0.
            assert_supported_polygon(a, road.support_mask)
            actual.append(a.target_y_m)
            baseline.append(b.target_y_m)
    assert np.std(actual) < .5*np.std(baseline)


def far_verge(road):
    return replace(road, ref_ground=road.ref_ground[road.ref_ground[:, 0] >= 15.],
                   conf_parts={"visible_verge": 1., "inferred_fraction": 1.})


def test_far_junction_verge_can_recover_current_visible_near_pavement():
    cfg, camera, road = scene(0.)
    result = warm(VisibleRoadGuidance(cfg, camera), far_verge(road), speed=8.)
    assert result.valid
    assert result.center_ground[0, 0] < 6.
    assert result.center_ground[-1, 0] > 20.
    assert_supported_polygon(result, road.support_mask)


def test_junction_connection_stops_at_current_unobserved_or_object_gap():
    cfg, camera, road = scene(0.)
    rows, columns = np.indices(road.support_mask.shape)
    x, _ = camera.image_to_ground(columns, rows)
    x = x.reshape(road.support_mask.shape)
    road.support_mask[(x >= 10.) & (x <= 11.)] = 0
    result = warm(VisibleRoadGuidance(cfg, camera), far_verge(road), speed=8.)
    assert result.valid
    assert result.center_ground[-1, 0] < 10.
    assert_supported_polygon(result, road.support_mask)


def test_no_near_connection_is_created_for_motion_or_history_only_geometry():
    cfg, camera, road = scene(0.)
    current = far_verge(road)
    tracker = VisibleRoadGuidance(cfg, camera)
    for parts in ({}, {"motion_guided": 1.}):
        geometry = replace(current, conf_parts=parts)
        proposed = tracker._near_reference(geometry.ref_ground, geometry, camera, 1.)
        assert proposed is geometry.ref_ground


@pytest.mark.parametrize("sign", [-1., 1.])
def test_side_of_turn_may_leave_image_without_erasing_visible_corridor(sign):
    cfg, original_camera, _ = scene()
    camera = replace(original_camera, fx=2315., fy=2315., pitch=.0085, height_m=1.47)
    points, _ = constant_turn(5.55, sign*13., np.linspace(0., 25./5.55, 160))
    mask = np.ones((camera.height, camera.width), np.uint8)
    road = RoadGeometry(status="ok", confidence=.9, unit="m", path_model="polyline", ref_ground=points,
                        path_camera=camera, support_mask=mask, width=6.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    result = warm(VisibleRoadGuidance(cfg, camera), road, speed=5.55)
    assert result.valid and result.partially_visible
    assert result.distance_m >= 3.
    assert result.confidence <= .45
    assert "侧缘出画" in result.reason
    n = len(result.center_ground)
    widths = np.linalg.norm(result.polygon_ground[:n]-result.polygon_ground[n:][::-1], axis=1)
    assert widths == pytest.approx(2.3)
    assert_supported_polygon(result, mask)
    cfg["road_guidance"]["allow_side_clipping"] = False
    assert not warm(VisibleRoadGuidance(cfg, camera), road, speed=5.55).valid


def test_camera_crop_does_not_make_an_observed_narrow_strip_drivable():
    cfg, original_camera, _ = scene()
    camera = replace(original_camera, fx=2315., fy=2315., pitch=.0085, height_m=1.47)
    points, _ = constant_turn(5.55, -13., np.linspace(0., 25./5.55, 160))
    import cv2
    mask = np.zeros((camera.height, camera.width), np.uint8)
    pixels = np.column_stack(camera.ground_to_image(*points.T))
    finite = np.isfinite(pixels).all(axis=1)
    cv2.polylines(mask, [np.rint(pixels[finite]).astype(np.int32)], False, 1, 3)
    road = RoadGeometry(status="ok", confidence=.9, unit="m", path_model="polyline", ref_ground=points,
                        path_camera=camera, support_mask=mask, width=6.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    assert not warm(VisibleRoadGuidance(cfg, camera), road, speed=5.55).valid


def selection_scene():
    cfg, camera, geometry = scene(0.)
    road = warm(VisibleRoadGuidance(cfg, camera), geometry, speed=8.)
    motion = replace(road, source="pavement_supported_motion_preview")
    return cfg, road, motion


def test_brief_road_recovery_does_not_toggle_a_valid_motion_corridor():
    cfg, road, motion = selection_scene()
    selector = RoadMotionGuidanceSelector()
    missing = replace(road, valid=False, polygon_px=None)
    assert selector.update(missing, motion, cfg, 0.) is motion
    first = replace(road, center_ground=road.center_ground+[0., 1.])
    second = replace(road, center_ground=road.center_ground+[0., -1.])
    assert selector.update(first, motion, cfg, 1./16.) is motion
    assert selector.update(first, motion, cfg, 2./16.) is motion
    assert selector.update(second, motion, cfg, 3./16.) is motion
    assert selector.update(second, motion, cfg, 4./16.) is motion
    assert selector.update(second, motion, cfg, 5./16.) is second


def test_disagreeing_startup_sources_confirm_road_before_leaving_vehicle_motion():
    cfg, road, motion = selection_scene()
    road = replace(road, center_ground=road.center_ground+[0., 1.])
    selector = RoadMotionGuidanceSelector()
    for _ in range(4):
        assert selector.update(road, motion, cfg, 0.) is motion
    assert selector.update(road, motion, cfg, 1./16.) is motion
    assert selector.update(road, motion, cfg, 2./16.) is road


def test_source_loss_yields_immediately_without_drawing_old_geometry():
    cfg, road, motion = selection_scene()
    selector = RoadMotionGuidanceSelector()
    assert selector.update(road, motion, cfg, 0.) is road
    missing = replace(road, valid=False, polygon_px=None)
    assert selector.update(missing, motion, cfg, 1./16.) is motion
    assert selector.update(road, replace(motion, valid=False), cfg, 2./16.) is road
    assert not selector.update(missing, replace(motion, valid=False), cfg, 3./16.).valid

