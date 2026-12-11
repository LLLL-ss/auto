"""High-focal-length straight roads must not become false near-field bends.

These are rendered ground-truth roads, including roads whose verges leave the
image near the vehicle. No recorded frame ID or neural prediction is used.
"""
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.obstacles import build_corridor
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.road_motion import PathContinuityFilter
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


W, H, WW, WH = 1280, 720, 640, 360


def high_focal_camera():
    focal = 2314.65
    return CameraModel(W, H, focal, focal, W / 2, H / 2,
                       math.atan((H / 2 - 340.4) / focal),
                       math.atan((W / 2 - 612.5) / focal))


def rendered_road(cam, center, width, curvature=0.):
    xs = np.linspace(.5, 120., 1600)
    middle = center + curvature * xs ** 2
    left = np.column_stack(cam.ground_to_image(xs, middle + width / 2))
    right = np.column_stack(cam.ground_to_image(xs, middle - width / 2))
    polygon = np.vstack([left, right[::-1]]) * [WW / W, WH / H]
    polygon = polygon[np.isfinite(polygon).all(axis=1)]
    prob = np.zeros((WH, WW), np.float32)
    cv2.fillPoly(prob, [polygon.astype(np.int32)], 1.)
    return prob


def track_rendered_road(center, width, curvature=0.):
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    cam = high_focal_camera()
    prob = rendered_road(cam, center, width, curvature)
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    tracker = CenterlineTracker(cfg, cam)
    for index in range(8):
        scan = extractor.extract(prob, cam.horizon_v())
        road = tracker.update(scan, index / 16)
    return cfg, cam, prob, road


@pytest.mark.parametrize("center,width", [(2., 8.), (-1., 8.), (1., 12.)])
def test_clipped_straight_road_keeps_observed_midpoint(center, width):
    _, _, _, road = track_rendered_road(center, width)
    assert road.usable, road.reason
    # Fully visible distant verges establish the true midpoint even when
    # both near verges leave the image. The image centre is not that midpoint.
    error = np.abs(road.center_ground[:, 1] - center)
    assert np.percentile(error, 90) < .25
    for points in (road.center_px, road.ref_px):
        points = points[np.isfinite(points).all(axis=1)]
        assert len(points) >= 8
        fit = np.polyfit(points[:, 1], points[:, 0], 1)
        residual = np.abs(np.polyval(fit, points[:, 1]) - points[:, 0])
        assert np.max(residual) < 4., "a straight road projected as a hook"


@pytest.mark.parametrize("curvature", [-.006, .006])
def test_observed_bend_retains_its_direction(curvature):
    _, _, _, road = track_rendered_road(0., 4., curvature)
    assert road.usable, road.reason
    # At a visible 12h preview the real tangent is 2*k*x. A straight
    # fallback, or a bend forced in the opposite direction, cannot pass.
    x = float(np.clip(12., road.x_near, road.x_far))
    derivative = np.polynomial.polynomial.polyval(
        x, np.polynomial.polynomial.polyder(road.coef))
    assert derivative * curvature > 0.
    assert abs(derivative - 2 * curvature * x) < .07


@pytest.mark.parametrize("center,width", [(2., 8.), (-1., 8.), (1., 12.)])
def test_straight_corridor_stays_on_current_pavement(center, width):
    cfg, cam, prob, road = track_rendered_road(center, width)
    assert road.usable, road.reason
    corridor = build_corridor(road, cam, cfg, None)
    assert corridor is not None
    assert np.isfinite(corridor).all()
    half = len(corridor) // 2
    left, right = corridor[:half], corridor[half:][::-1]
    assert np.all(left[:, 0] < right[:, 0])
    # Check the actual filled output rather than only its sampled vertices.
    raster = np.zeros_like(prob, np.uint8)
    cv2.fillPoly(raster, [np.rint(corridor * [WW / W, WH / H]).astype(np.int32)], 1)
    selected = raster > 0
    assert selected.any()
    # One raster pixel around a discretised verge is allowed.
    support = cv2.dilate((prob >= .5).astype(np.uint8), np.ones((3, 3), np.uint8))
    assert np.mean(support[selected] == 0) < .01


def test_side_vehicle_masks_only_the_occluded_verge():
    """A side vehicle need not cross the image centre to hide a road edge."""
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    cam = high_focal_camera()
    prob = rendered_road(cam, 0., 4.)
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    # This vehicle is wholly on the right side of the 1280 px frame. Its
    # expanded work-resolution box still covers the right road verge.
    box = (1100., 450., 1270., 650.)
    scan = extractor.extract(prob, cam.horizon_v(), [box])
    assert scan.ok
    assert extractor._ignored(600., 250.)  # (1200, 500) in work pixels
    assert np.count_nonzero(~scan.right_ok) > np.count_nonzero(~scan.left_ok)


def test_straight_reacquisition_drops_previous_bend_order():
    """A straight frame after a bend must clear curvature in both filters."""
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    cam = high_focal_camera()
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    tracker = CenterlineTracker(cfg, cam)
    path_filter = PathContinuityFilter(cfg, cam)
    last = None
    for index in range(8):
        scan = extractor.extract(rendered_road(cam, 0., 4., .006), cam.horizon_v())
        last = path_filter.update(tracker.update(scan, index / 16), None, index / 16)
    for index in range(8, 16):
        scan = extractor.extract(rendered_road(cam, 0., 4., 0.), cam.horizon_v())
        last = path_filter.update(tracker.update(scan, index / 16), None, index / 16)
    assert last is not None and last.usable
    assert last.conf_parts.get("fit_degree") == 1
    assert np.max(np.abs(last.coef[2:])) < 1e-10
    x = float(np.clip(12., last.x_near, last.x_far))
    derivative = np.polynomial.polynomial.polyval(
        x, np.polynomial.polynomial.polyder(last.coef))
    assert abs(derivative) < .03


def test_polynomial_corridor_does_not_fill_an_unobserved_gap():
    """Supported sparse vertices cannot authorize pavement between them."""
    cfg = load_config()
    cam = high_focal_camera()
    xs = np.array([8., 16., 32.])
    center = np.c_[xs, np.zeros(3)]
    reference = np.c_[xs, np.full(3, -1.)]
    mask = np.ones((WH, WW), np.uint8)
    # A 60 px horizontal obstruction spans the whole image between two
    # cross sections. None of the three reference samples falls inside it.
    mask[260:290, :] = 0
    reference_px = np.column_stack(cam.ground_to_image(*reference.T))
    assert np.all((reference_px[:, 1] < 520.) | (reference_px[:, 1] >= 580.))
    road = RoadGeometry(
        status="ok", confidence=.9, coef=np.zeros(4),
        ref_coef=np.array([-1., 0., 0., 0.]), width=4.,
        x_near=8., x_far=32., center_ground=center,
        ref_ground=reference, ref_px=reference_px,
        center_px=np.column_stack(cam.ground_to_image(*center.T)),
        left_ground=np.c_[xs, np.full(3, 2.)],
        right_ground=np.c_[xs, np.full(3, -2.)], support_mask=mask)
    assert build_corridor(road, cam, cfg, None) is None


def test_wide_straight_corridor_preserves_projective_widening():
    """A pixel-slope cap must not move a supported edge into the lane."""
    cfg = load_config()
    cam = high_focal_camera()
    xs = 1. / np.linspace(1. / 8., 1. / 80., 64)
    center = np.c_[xs, np.zeros(len(xs))]
    reference = np.c_[xs, np.full(len(xs), -2.)]
    center_px = np.column_stack(cam.ground_to_image(*center.T))
    # Default offset=.25 of an 8h road puts the reference at -2h.
    # A .5-road-width corridor therefore has its left edge at y=0,
    # exactly on the ground-truth centre. All visible pixels are supported.
    assert cfg["reference_path"]["offset_ratio"] == .25
    assert cfg["obstacles"]["corridor_width_ratio"] == .5
    road = RoadGeometry(
        status="ok", confidence=.9, conf_parts={"fit_degree": 1},
        coef=np.zeros(4), ref_coef=np.array([-2., 0., 0., 0.]),
        width=8., x_near=8., x_far=80., center_ground=center,
        center_px=center_px, ref_ground=reference,
        ref_px=np.column_stack(cam.ground_to_image(*reference.T)),
        left_ground=np.c_[xs, np.full(len(xs), 4.)],
        right_ground=np.c_[xs, np.full(len(xs), -4.)],
        support_mask=np.ones((WH, WW), np.uint8))
    corridor = build_corridor(road, cam, cfg, None)
    assert corridor is not None and len(corridor) == 2 * len(xs)
    left_edge = corridor[:len(xs)]
    assert np.max(np.linalg.norm(left_edge - center_px, axis=1)) < 3.


def test_rejected_straight_observation_does_not_relabel_retained_curve():
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    cam = high_focal_camera()
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    tracker = CenterlineTracker(cfg, cam)
    for index in range(8):
        scan = extractor.extract(rendered_road(cam, 0., 4., .006), cam.horizon_v())
        road = tracker.update(scan, index / 16)
    # The new, shifted straight observation disagrees with the stable curve
    # enough to be rejected for a frame. Its affine degree must not describe
    # the older curved state that is actually emitted.
    scan = extractor.extract(rendered_road(cam, -4., 10.), cam.horizon_v())
    road = tracker.update(scan, 8 / 16)
    assert tracker.rejects == 1 and road.usable
    assert np.max(np.abs(road.coef_raw[2:])) < 1e-10
    assert abs(road.coef[2]) > .001
    assert road.conf_parts["fit_degree"] >= 2


def test_final_path_filter_respects_current_bilateral_midpoints():
    cfg, cam, _, current = track_rendered_road(0., 8.)
    assert current.usable
    offset = np.array([1.5, 0., 0., 0.])
    old_center = current.center_ground + [0., 1.5]
    old_reference = current.ref_ground + [0., 1.5]
    previous = replace(
        current, coef=current.coef + offset, ref_coef=current.ref_coef + offset,
        center_ground=old_center, ref_ground=old_reference,
        center_px=np.column_stack(cam.ground_to_image(*old_center.T)),
        ref_px=np.column_stack(cam.ground_to_image(*old_reference.T)))
    path_filter = PathContinuityFilter(cfg, cam)
    path_filter.update(previous, None, 0.)
    result = path_filter.update(current, None, 1 / 16)
    # Both paths are on visible pavement. Only the current one agrees with
    # the measured bilateral midpoint; pavement support alone is inadequate.
    assert np.max(np.abs(result.center_ground[:, 1] - current.center_ground[:, 1])) < .1


@pytest.mark.parametrize("show_mask", [False, True])
def test_prediction_corridor_preserves_foreground_object(show_mask):
    cfg = load_config()
    cam = high_focal_camera()
    image = np.full((H, W, 3), 100, np.uint8)
    mask = np.ones((WH, WW), np.uint8)
    mask[150:180, 300:340] = 0
    polygon = np.array([[400., 600.], [400., 200.], [900., 200.], [900., 600.]])
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(),
                         obstacles=[Obstacle(1, "car", .9, (600., 300., 680., 360.))],
                         road_mask=mask, corridor_px=polygon)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers.update(corridor=True, mask=show_mask)
    painted = Renderer(cfg, cam).draw(image, result, layers)
    assert np.array_equal(painted[305:355, 605:675], image[305:355, 605:675])
    assert not np.array_equal(painted[400, 620], image[400, 620])


def test_motion_prediction_is_not_hidden_by_missing_road_segmentation():
    cfg = load_config()
    image = np.full((H, W, 3), 100, np.uint8)
    polygon = np.array([[400., 600.], [400., 200.], [900., 200.], [900., 600.]])
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(),
                         road_mask=np.zeros((WH, WW), np.uint8), corridor_px=polygon)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers["corridor"] = True
    painted = Renderer(cfg).draw(image, result, layers)
    assert not np.array_equal(painted[400, 620], image[400, 620])


def test_clipped_prediction_polygon_keeps_every_outline_edge():
    from ruralav.viz.render import C_CORR
    image = np.full((H, W, 3), 100, np.uint8)
    # Clipping can leave an odd vertex count, so it cannot be split into
    # equal left and right boundaries. In particular, close the last edge.
    polygon = np.array([[250., 600.], [400., 300.], [650., 200.],
                        [900., 300.], [1050., 600.]])
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), corridor_px=polygon)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers["corridor"] = True
    painted = Renderer(load_config()).draw(image, result, layers)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        x, y = np.rint((start + end) / 2).astype(int)
        patch = painted[y-2:y+3, x-2:x+3].astype(float)
        assert np.min(np.linalg.norm(patch - C_CORR, axis=2)) < 60.
