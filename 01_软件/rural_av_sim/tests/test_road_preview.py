"""Road preview geometry and causal state; these are not vehicle commands."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.config import ConfigError, load_config
from ruralav.planning.road_preview import RoadPreviewEstimator, _RoadHeadingFilter
from ruralav.types import RoadGeometry


def camera(calibrated=False):
    return CameraModel(1280, 720, 600., 600., 640., 360., .10, 0.,
                       1.5 if calibrated else 1., calibrated)


def curve(points, **kwargs):
    return RoadGeometry(status="ok", confidence=.9, path_model="polyline",
                        ref_ground=np.asarray(points, float), **kwargs)


def estimator(distance=16., **options):
    return RoadPreviewEstimator({"steering": {"road_preview": {
        "fallback_distance_h": distance, **options}}}, camera())


def warm(est, road, start=0., speed=math.nan):
    return [est.update(road, start + k / 16., speed) for k in range(3)][-1]


def circle(sign=1., count=401):
    theta = np.linspace(.18, 1.35, count)
    radius = 14.
    return curve(np.column_stack((radius * np.sin(theta),
                                  sign * radius * (1. - np.cos(theta)))))


def test_laterally_offset_straight_uses_tangent_and_not_target_bearing():
    x = np.linspace(4., 40., 31)
    result = warm(estimator(), curve(np.c_[x, np.full(len(x), 4.)]))
    assert result.valid and result.direction == "straight"
    assert result.angle_deg == pytest.approx(0., abs=1e-10)
    assert result.preview_bearing_deg > 10.
    assert result.source == "road_preview_heading"
    assert result.definition == "visible_road_preview_heading_relative_to_vehicle"


def test_left_and_right_circle_match_analytic_heading_and_are_mirrors():
    left = warm(estimator(), circle())
    right = warm(estimator(), circle(-1.))
    near_theta = .18
    expected = math.degrees(near_theta + 16. / 14.)
    assert left.valid and left.angle_deg == pytest.approx(expected, abs=.1)
    assert right.angle_deg == pytest.approx(-left.angle_deg, abs=1e-9)
    assert left.angle_deg > 50. and left.direction == "left" and right.direction == "right"
    assert left.preview_distance_h == pytest.approx(16.)
    assert "前方可见道路预瞄目标的切线" in left.note and "近车段不可见" in left.note
    assert "16.0h" not in left.note


def test_preview_depends_on_physical_speed_and_horizon_only_when_scale_available():
    path = circle()
    cfg = {"steering": {"road_preview": {}}}
    slow = warm(RoadPreviewEstimator(cfg, camera(), {"cam_height_m": 2.}), path, speed=4.)
    fast = warm(RoadPreviewEstimator(cfg, camera(), {"cam_height_m": 2.}), path, speed=10.)
    missing = warm(RoadPreviewEstimator(cfg, camera()), path, speed=10.)
    assert slow.preview_distance_h == pytest.approx(6.)
    assert fast.preview_distance_h == pytest.approx(15.)
    assert missing.preview_distance_h == pytest.approx(16.)
    assert fast.angle_deg > slow.angle_deg + 30.


def test_uniform_arc_sampling_is_stable_to_point_density_and_duplicate_vertices():
    dense = warm(estimator(), circle(count=4001))
    sparse_path = circle(count=25)
    sparse_path.ref_ground = np.repeat(sparse_path.ref_ground, 3, axis=0)
    sparse = warm(estimator(), sparse_path)
    assert sparse.angle_deg == pytest.approx(dense.angle_deg, abs=.25)


def test_foldback_keeps_producer_path_order_even_when_end_is_closer_to_camera():
    t = np.linspace(0., 1., 60)
    road = curve(np.c_[10. - 4. * t, 5. * t])
    result = warm(estimator(6.), road)
    assert result.valid and result.direction == "left"
    assert result.angle_deg == pytest.approx(math.degrees(math.atan2(5., -4.)), abs=1e-9)
    assert result.preview_distance_h == pytest.approx(6.)


def test_s_bend_uses_local_target_tangent_and_keeps_its_direction_change():
    x = np.linspace(4., 35., 600)
    road = curve(np.c_[x, 3. * np.sin((x - 4.) / 7.)])
    early = warm(estimator(7.), road)
    late = warm(estimator(24.), road)
    assert early.angle_deg > 10. and late.angle_deg < -15.


def test_short_visible_path_caps_preview_and_does_not_extrapolate():
    road = circle(count=50)
    road.ref_ground = road.ref_ground[:20]
    result = warm(estimator(25.), road)
    end = road.ref_ground[-1]
    theta_end = math.atan2(end[1], end[0] - 0.) * 2.
    assert result.valid
    assert result.angle_deg == pytest.approx(math.degrees(theta_end), abs=.3)
    assert result.preview_distance_h < 10.
    assert "可见道路末端" in result.note
    assert result.preview_distance_h == pytest.approx(np.linalg.norm(np.diff(road.ref_ground, axis=0), axis=1).sum())


def test_distant_visible_start_does_not_consume_unobserved_preview_distance():
    road = circle()
    road.ref_ground += [14., 0.]
    original = warm(estimator(), circle())
    shifted = warm(estimator(), road)
    assert shifted.valid and shifted.preview_distance_h == pytest.approx(16.)
    assert shifted.angle_deg == pytest.approx(original.angle_deg, abs=1e-9)


@pytest.mark.parametrize("change", [
    {"status": "hold"}, {"status": "fail"}, {"confidence": .1},
    {"conf_parts": {"motion_guided": 1.}}, {"conf_parts": {"verge_hold": 1.}}])
def test_lost_or_transported_geometry_clears_previous_angle(change):
    est = estimator()
    road = circle()
    assert warm(est, road).valid
    result = est.update(replace(road, **change), .25)
    assert not result.valid and math.isnan(result.angle_deg)
    assert result.status == "unavailable"
    assert not est.update(road, .3125).valid


def test_current_low_confidence_geometry_is_shown_as_reference_without_commands():
    road = replace(circle(), status="low", confidence=.35,
                   conf_parts={"approach_connector": 1.})
    result = warm(estimator(), road)
    assert result.valid and result.status == "low" and result.confidence == .35
    assert "推算" in result.note


def test_duplicate_frames_do_not_fill_warmup_and_seek_restarts_it():
    est = estimator()
    road = circle()
    assert not est.update(road, 0.).valid
    assert not est.update(road, 0.).valid
    assert not est.update(road, .0625).valid
    assert est.update(road, .125).valid
    assert not est.update(road, 4.).valid
    assert not est.update(road, 3.).valid
    assert not est.update(road, 3.0625).valid
    assert not est.update(road, 3.125).valid
    assert est.update(road, 3.1875).valid


def test_pavement_support_rejects_missing_road_and_clears_filter():
    x = np.linspace(4., 35., 100)
    road = curve(np.c_[x, np.zeros(len(x))], support_mask=np.ones((360, 640), np.uint8))
    est = estimator()
    assert warm(est, road).valid
    road.support_mask[:] = 0
    result = est.update(road, .1875)
    assert not result.valid and "路面支持" in result.note


@pytest.mark.parametrize("missing_pixel", [100, 95])
def test_target_and_local_tangent_must_be_on_pavement_despite_high_overall_coverage(missing_pixel):
    cam = camera()
    cam.width, cam.height = 200, 100
    cam.ground_to_image = lambda x, y: (np.asarray(x) * 5., np.full(len(x), 50.))
    x = np.linspace(4., 35., 100)
    mask = np.ones((100, 200), np.uint8)
    road = curve(np.c_[x, np.zeros(len(x))], support_mask=mask)
    est = RoadPreviewEstimator({"steering": {"road_preview": {}}}, cam)
    assert warm(est, road).valid
    # The entire path loses only 1/86 pixels, but the target or its tangent
    # support is now absent. Averaged path coverage must not retain it.
    mask[50, missing_pixel] = 0
    result = est.update(road, .1875)
    assert not result.valid and "路面支持" in result.note


def test_offscreen_target_is_rejected_even_with_over_ninety_percent_visible_approach():
    cam = camera()
    cam.width, cam.height = 100, 100
    cam.ground_to_image = lambda x, y: (np.asarray(x) * 5., np.full(len(x), 50.))
    x = np.linspace(4., 35., 100)
    road = curve(np.c_[x, np.zeros(len(x))], support_mask=np.ones((100, 100), np.uint8))
    result = warm(RoadPreviewEstimator({"steering": {"road_preview": {}}}, cam), road)
    assert not result.valid and "路面支持" in result.note


def test_nonfinite_internal_point_is_not_bridged_over():
    road = circle()
    road.ref_ground[20] = np.nan
    result = warm(estimator(), road)
    assert not result.valid and result.status == "unavailable"


def test_polynomial_without_cached_points_uses_same_visible_geometry():
    coefficient = np.array([2., .1, .01])
    road = RoadGeometry(status="ok", confidence=.9, coef=coefficient,
                        ref_coef=coefficient, x_near=4., x_far=30.)
    result = warm(estimator(), road)
    assert result.valid and result.angle_deg > 15.
    assert result.preview_point_px is not None


def test_calibrated_and_normalised_paths_produce_same_angle():
    road = circle()
    normal = warm(estimator(), road)
    metric = replace(road, ref_ground=road.ref_ground * 1.5, unit="m")
    est = RoadPreviewEstimator({"steering": {"road_preview": {}}}, camera(True))
    actual = warm(est, metric)
    assert actual.angle_deg == pytest.approx(normal.angle_deg, abs=1e-9)


def test_reference_filter_rejects_isolated_spike_and_tracks_a_real_bend_quickly():
    x = np.linspace(4., 40., 101)
    straight = curve(np.c_[x, np.zeros(len(x))])
    turn = curve(np.c_[x, math.tan(math.radians(45.)) * x])
    est = estimator()
    assert warm(est, straight).angle_deg == pytest.approx(0., abs=1e-10)
    spike = est.update(turn, .1875)
    assert spike.angle_deg == pytest.approx(0., abs=1e-10)
    assert est.update(straight, .25).angle_deg == pytest.approx(0., abs=1e-10)
    for i in range(1, 10):
        result = est.update(turn, .25 + i / 16.)
    assert result.valid and result.angle_deg > 40.


def test_large_road_angle_falls_toward_current_target_without_actuator_overshoot():
    filt = _RoadHeadingFilter()
    history = []
    outputs = []
    targets = [-65.] * 8 + [-22.] * 12
    for i, target in enumerate(targets):
        history.append(target)
        result = filt.update(target, i / 16.)
        if result.valid:
            robust = sorted(history[-3:])[1]
            if outputs:
                assert min(outputs[-1], robust) <= result.value <= max(outputs[-1], robust)
            outputs.append(result.value)
    after_drop = outputs[6:]
    assert all(a <= b for a, b in zip(after_drop, after_drop[1:]))
    assert outputs[-1] == pytest.approx(-22., abs=.1)


def test_sign_change_moves_only_toward_new_robust_heading_and_never_past_it():
    filt = _RoadHeadingFilter()
    history = []
    previous = None
    for i, target in enumerate([55.] * 6 + [-35.] * 18):
        history.append(target)
        result = filt.update(target, i / 16.)
        if result.valid:
            robust = sorted(history[-3:])[1]
            if previous is not None:
                assert min(previous, robust) <= result.value <= max(previous, robust)
            previous = result.value
    assert previous == pytest.approx(-35., abs=.1)


def test_ambiguous_wrap_at_backwards_heading_restarts_confirmation():
    filt = _RoadHeadingFilter()
    for i in range(3):
        result = filt.update(170., i / 16.)
    assert result.valid and result.value == 170.
    result = filt.update(-170., 3 / 16.)
    assert not result.valid and math.isnan(result.value)
    assert not filt.update(-170., 4 / 16.).valid


@pytest.mark.parametrize("key,value", [
    ("horizon_s", math.nan), ("horizon_s", 0.), ("horizon_s", 6.),
    ("min_distance_h", -1.), ("max_distance_h", math.inf),
    ("fallback_distance_h", "invalid"), ("tangent_window_h", 0.),
    ("min_confidence", -.1), ("min_confidence", 1.1)])
def test_invalid_preview_config_is_rejected(key, value):
    with pytest.raises(ConfigError):
        load_config(overrides={"steering": {"road_preview": {key: value}}})


@pytest.mark.parametrize("options", [
    {"min_distance_h": 20.}, {"max_distance_h": 10.},
    {"fallback_distance_h": 4.}, {"min_distance_h": 30., "max_distance_h": 10.}])
def test_inconsistent_preview_distances_are_rejected(options):
    with pytest.raises(ConfigError):
        load_config(overrides={"steering": {"road_preview": options}})
