"""Planning connections must preserve observed geometry and current free space."""
from dataclasses import replace
import csv
import json
import math

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.export import FrameCSV
from ruralav.perception.approach_path import connect_approach
from ruralav.perception.obstacles import prepare_polynomial_corridor
from ruralav.perception.visible_verge import pixel_support, prepare_parametric_corridor
from ruralav.planning.steering import SteeringEstimator
from ruralav.types import FrameResult, RoadGeometry, VisualMotion
from test_centerline import camera


def bend_scene(sign=-1.):
    """A width-four quarter-circle road, visible near the ego and after turning."""
    cam = camera()
    cfg = load_config(overrides={"road": {"visible_verge": {"connect_approach": True}}})
    width = 4.
    angle = np.linspace(0., math.pi / 2., 180)
    arc = np.c_[2. + 6. * np.sin(angle), sign * 6. * (1. - np.cos(angle))]
    tangent = np.c_[np.cos(angle), sign * np.sin(angle)]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    near = np.c_[np.linspace(.5, 2., 40, endpoint=False), np.zeros(40)]
    # The visible reference is a lateral fragment of the actual bend, not an
    # arbitrary generated Bezier; its preceding circular arc is the oracle.
    reference = arc[130:]
    normals = normal[130:]
    centre = reference + normals
    left, right = reference + 3. * normals, reference - normals
    _, rp = pixel_support(reference, np.ones((360, 640)), cam)
    _, cp = pixel_support(centre, np.ones((360, 640)), cam)
    road = RoadGeometry(status="low", confidence=.48, width=width, path_model="polyline", path_camera=cam,
        ref_ground=reference, ref_px=rp, center_ground=centre, center_px=cp,
        left_ground=left, right_ground=right,
        conf_parts={"visible_verge": 1., "inferred_fraction": 1.},
        x_near=float(reference[:, 0].min()), x_far=float(reference[:, 0].max()))
    full_reference = np.vstack([near, arc, np.c_[np.full(39, 8.), sign * np.linspace(6., 11., 40)[1:]]])
    full_normal = np.vstack([np.tile([0., 1.], (len(near), 1)), normal,
                             np.tile([-sign, 0.], (39, 1))])
    polygon = np.vstack([full_reference + 3. * full_normal, (full_reference - full_normal)[::-1]])
    uv = np.column_stack(cam.ground_to_image(*polygon.T)) * .5
    evidence = np.zeros((360, 640), np.float32)
    cv2.fillPoly(evidence, [np.rint(uv).astype(np.int32)], 1.)
    road.support_mask = evidence.astype(np.uint8)
    motion = VisualMotion(valid=True, confidence=.9, yaw_rate_deg_s=sign * 14.)
    return cfg, cam, road, motion, evidence


@pytest.mark.parametrize("sign", [-1., 1.])
def test_visible_lateral_bend_gets_supported_near_ego_approach_without_new_centre_observations(sign):
    cfg, cam, road, motion, evidence = bend_scene(sign)
    centre_before = road.center_ground.copy()
    result = connect_approach(road, motion, cam, evidence, cfg)
    assert result is not road
    count = int(result.conf_parts["approach_points"])
    assert count > 3 and len(result.ref_ground) > len(road.ref_ground)
    assert result.ref_px[0, 1] >= .80 * cam.height
    assert result.ref_ground[0, 1] == pytest.approx(0.)
    assert result.ref_ground[0, 0] < road.ref_ground[0, 0]
    # No fake centre observations are added; every retained centre is an
    # unchanged suffix of the current visible segment.
    assert len(result.center_ground) <= len(centre_before)
    assert np.allclose(result.center_ground, centre_before[-len(result.center_ground):])
    assert np.array_equal(road.center_ground, centre_before)
    support, _ = pixel_support(result.ref_ground, evidence, cam)
    assert support.all()
    prefix = result.ref_ground[:count + 1]
    velocity = np.gradient(prefix, axis=0)
    acceleration = np.gradient(velocity, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    curvature = np.cross(velocity, acceleration) / speed ** 3
    assert np.min(np.diff(prefix[:, 0])) >= -1e-6
    assert np.min(np.diff(prefix[:, 1]) * sign) >= -1e-6
    # A normal vehicle-sized bend must not contain a cusp or opposite turn.
    assert np.max(abs(curvature)) < 1. / (road.width / 2.)
    assert np.min(curvature * sign) > -.01
    assert result.confidence <= .35


@pytest.mark.parametrize("sign", [-1., 1.])
def test_full_width_obstruction_between_ego_and_visible_fragment_rejects_connection(sign):
    cfg, cam, road, motion, evidence = bend_scene(sign)
    baseline = connect_approach(road, motion, cam, evidence, cfg)
    assert baseline is not road
    # A full image-width wall intersects every continuous projection from
    # the bottom approach to the distant path, while leaving both endpoints.
    barrier_row = int(.5 * (baseline.ref_px[0, 1] + road.ref_px[:, 1].max()))
    blocked = evidence.copy()
    blocked[max(0, barrier_row // 2 - 12):barrier_row // 2 + 13, :] = 0.
    assert pixel_support(road.ref_ground, blocked, cam)[0].all()
    assert connect_approach(road, motion, cam, blocked, cfg) is road


@pytest.mark.parametrize("case", ["no_motion", "weak_motion", "straight_motion", "disabled", "already_near"])
def test_unjustified_or_unnecessary_connection_is_not_added(case):
    cfg, cam, road, motion, evidence = bend_scene()
    if case == "no_motion":
        motion = VisualMotion()
    elif case == "weak_motion":
        motion = replace(motion, confidence=.2)
    elif case == "straight_motion":
        motion = replace(motion, yaw_rate_deg_s=0.)
    elif case == "disabled":
        cfg["road"]["visible_verge"]["connect_approach"] = False
    else:
        road = connect_approach(road, motion, cam, evidence, cfg)
        # Clear the duplicate marker so this checks its actual near path.
        road = replace(road, conf_parts={k: v for k, v in road.conf_parts.items() if k != "approach_connector"})
    assert connect_approach(road, motion, cam, evidence, cfg) is road


@pytest.mark.parametrize("calibrated", [False, True])
def test_connector_never_enables_steering_execution_even_with_vehicle_parameters(calibrated):
    cfg, cam, road, motion, evidence = bend_scene()
    cam.calibrated = calibrated
    result = connect_approach(road, motion, cam, evidence, cfg)
    assert result is not road
    estimator = SteeringEstimator(cfg, cam, {"wheelbase_m": 2.8, "rear_axle_to_camera_m": 1.,
                                           "max_steer_deg": 40., "steering_ratio": 16.})
    for index in range(5):
        out = estimator.update(result, 8., index / 16.)
        assert not out.front_wheel_reference_valid
        assert not out.path_reference_valid
        assert math.isnan(out.front_wheel_deg)


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("barrier_row", [225, 260, 299])
def test_single_work_pixel_wall_cannot_be_skipped_between_connector_vertices(sign, barrier_row):
    cfg, cam, road, motion, evidence = bend_scene(sign)
    assert connect_approach(road, motion, cam, evidence, cfg) is not road
    blocked = evidence.copy()
    blocked[barrier_row, :] = 0.
    assert pixel_support(road.ref_ground, blocked, cam)[0].all()
    assert connect_approach(road, motion, cam, blocked, cfg) is road


def test_approach_metadata_and_csv_distinguish_hypothesis_from_paired_observations(tmp_path):
    cfg, cam, road, motion, evidence = bend_scene()
    # Even an observed far fragment does not make the near connecting arc an
    # observed centreline. Its provenance must survive the public export.
    road = replace(road, conf_parts={"paired_visible": 1., "inferred_fraction": 0.})
    result = connect_approach(road, motion, cam, evidence, cfg)
    assert result is not road
    assert result.geometry_source == "pavement_supported_approach"
    prefix = result.conf_parts["approach_points"]
    assert result.conf_parts["inferred_fraction"] >= prefix / len(result.ref_ground)
    result.center_px = result.center_px.copy()
    result.center_px[2] = np.nan
    steer = SteeringEstimator(cfg, cam, None).update(result, 8., 1.)
    frame = FrameResult(16, 1., result, steer)
    path = tmp_path / "frames.csv"
    writer = FrameCSV(path, 12)
    writer.write(frame, {})
    writer.close()
    with path.open(encoding="utf-8-sig", newline="") as file:
        exported = next(csv.DictReader(file))
    assert exported["road_geometry_source"] == "pavement_supported_approach"
    assert exported["approach_connector"] == "1"
    assert int(exported["approach_points"]) == prefix
    assert float(exported["inferred_row_fraction"]) > 0.
    assert len(json.loads(exported["reference_ground_points_json"])) == len(result.ref_ground)
    visible = json.loads(exported["center_points_visible_json"])
    assert len(visible) == len(json.loads(exported["center_ground_points_json"]))
    assert visible[2] is False and sum(visible) == len(result.center_ground) - 1


@pytest.mark.parametrize("trim_observed_points", [0, 5])
def test_corridor_clipping_keeps_reference_boundaries_centre_and_preview_synchronised(trim_observed_points):
    cfg, cam, road, motion, evidence = bend_scene()
    joined = connect_approach(road, motion, cam, evidence, cfg)
    assert joined is not road
    prefix = int(joined.conf_parts["approach_points"])
    # Remove admissible left room at early cross sections, so only the
    # later section supports a corridor. This isolates index alignment from
    # segmentation errors and exercises clipping past the synthetic prefix.
    count = prefix + trim_observed_points
    tangent = np.gradient(joined.ref_ground, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    left = joined.left_ground.copy()
    left[:count] = joined.ref_ground[:count] - normal[:count]
    joined = replace(joined, left_ground=left, support_mask=np.ones_like(evidence, dtype=np.uint8))
    clipped, polygon = prepare_parametric_corridor(joined, cam, cfg)
    assert polygon is not None and clipped is not joined
    assert len(clipped.ref_ground) < len(joined.ref_ground)
    # Locate the retained physical point in the input independently of the
    # implementation's prefix/centre index calculation.
    start = int(np.argmin(np.linalg.norm(joined.ref_ground - clipped.ref_ground[0], axis=1)))
    stop = start + len(clipped.ref_ground)
    assert start >= count
    assert np.allclose(clipped.ref_ground, joined.ref_ground[start:stop])
    assert np.allclose(clipped.left_ground, joined.left_ground[start:stop])
    assert np.allclose(clipped.right_ground, joined.right_ground[start:stop])
    assert np.allclose(clipped.ref_px, joined.ref_px[start:stop])
    expected_centre = joined.center_ground[max(start - prefix, 0):max(stop - prefix, 0)]
    assert np.allclose(clipped.center_ground, expected_centre)
    assert clipped.conf_parts["approach_points"] == 0
    contour = polygon.astype(np.float32)
    assert all(cv2.pointPolygonTest(contour, tuple(map(float, point)), False) >= 0
               for point in clipped.ref_px[1:-1])
    out = SteeringEstimator(cfg, cam, None).update(clipped, 8., 1.)
    assert np.linalg.norm(clipped.ref_px - out.preview_point_px, axis=1).min() < 1e-6


@pytest.mark.parametrize("sign", [-1., 1.])
def test_polynomial_far_reference_outside_observed_verge_is_trimmed_before_preview(sign):
    cfg, cam = load_config(), camera()
    xs = np.linspace(1.5, 14., 64)
    centre_coef = np.zeros(4)
    reference_coef = np.array([-.5, 0., sign * .035, 0.])
    centre = np.c_[xs, np.zeros(len(xs))]
    reference = np.c_[xs, np.polynomial.polynomial.polyval(xs, reference_coef)]
    left, right = np.c_[xs, np.full(len(xs), 2.)], np.c_[xs, np.full(len(xs), -2.)]
    cp = np.column_stack(cam.ground_to_image(*centre.T))
    rp = np.column_stack(cam.ground_to_image(*reference.T))
    # Broad pavement support does not justify a reference outside the two
    # currently observed verges; their physical cross section is decisive.
    road = RoadGeometry(status="ok", confidence=.9, width=4., coef=centre_coef,
        ref_coef=reference_coef, center_ground=centre, center_px=cp,
        ref_ground=reference, ref_px=rp, left_ground=left, right_ground=right,
        x_near=float(xs[0]), x_far=float(xs[-1]), support_mask=np.ones((360, 640), np.uint8),
        conf_parts={"bilateral": 1., "inferred_fraction": 0.})
    assert abs(reference[-1, 1]) > 2.
    clipped, polygon = prepare_polynomial_corridor(road, cam, cfg)
    assert polygon is not None and clipped is not road
    assert 1.5 < clipped.x_far < cfg["steering"]["preview_distance_h"]
    assert clipped.x_near == road.x_near
    retained = len(clipped.ref_ground)
    assert retained < len(reference)
    for name in ("center_ground", "center_px", "ref_ground", "ref_px", "left_ground", "right_ground"):
        assert np.allclose(getattr(clipped, name), getattr(road, name)[:retained])
    assert np.array_equal(clipped.coef, centre_coef)
    assert np.array_equal(clipped.ref_coef, reference_coef)
    assert np.allclose(clipped.ref_ground[:, 1],
                       np.polynomial.polynomial.polyval(clipped.ref_ground[:, 0], clipped.ref_coef))
    assert np.allclose(clipped.center_ground[:, 1],
                       np.polynomial.polynomial.polyval(clipped.center_ground[:, 0], clipped.coef))
    assert np.all(clipped.ref_ground[:, 1] < clipped.left_ground[:, 1])
    assert np.all(clipped.ref_ground[:, 1] > clipped.right_ground[:, 1])
    contour = polygon.astype(np.float32)
    assert all(cv2.pointPolygonTest(contour, tuple(map(float, point)), True) >= -1e-4
               for point in clipped.ref_px)
    out = SteeringEstimator(cfg, cam, None).update(clipped, 8., 1.)
    assert out.preview_x == pytest.approx(clipped.x_far)
    assert np.linalg.norm(np.array(out.preview_point_px) - clipped.ref_px[-1]) < 1e-6


@pytest.mark.parametrize("sign", [-1., 1.])
def test_polynomial_reference_entirely_outside_observed_verges_is_withdrawn(sign):
    cfg, cam = load_config(), camera()
    xs = np.linspace(2., 10., 32)
    coef = np.array([3. * sign, 0., 0., 0.])
    reference = np.c_[xs, np.full(len(xs), coef[0])]
    pixels = np.column_stack(cam.ground_to_image(*reference.T))
    road = RoadGeometry(status="ok", confidence=.9, width=4., coef=coef, ref_coef=coef.copy(),
        ref_ground=reference, ref_px=pixels, center_ground=reference.copy(), center_px=pixels.copy(),
        left_ground=np.c_[xs, np.full(len(xs), 2.)],
        right_ground=np.c_[xs, np.full(len(xs), -2.)],
        x_near=2., x_far=10., support_mask=np.ones((360, 640), np.uint8))
    rejected, polygon = prepare_polynomial_corridor(road, cam, cfg)
    assert polygon is None
    assert rejected.status == "fail" and not rejected.usable
    assert rejected.ref_coef is None and rejected.coef is None
    assert rejected.ref_ground is None and rejected.center_ground is None
    assert rejected.ref_px is None and rejected.center_px is None
    assert rejected.confidence == 0.
    out = SteeringEstimator(cfg, cam, None).update(rejected, 8., 1.)
    assert out.preview_point_px is None
    assert not out.path_reference_valid and not out.front_wheel_reference_valid
    # Rejection must not erase source observations or mutate the input frame.
    assert road.usable and np.array_equal(road.ref_ground, reference)
    assert np.array_equal(rejected.left_ground, road.left_ground)
    assert np.array_equal(rejected.right_ground, road.right_ground)


@pytest.mark.parametrize("pixel_length,expected_usable", [(20., False), (240., True)])
def test_distant_fragment_uses_spatial_extent_instead_of_dense_sample_count(pixel_length, expected_usable):
    cfg, cam = load_config(), camera()
    # Both cases have 128 points. A twenty-pixel sliver cannot become a
    # useful distant reference simply by increasing its sample density.
    pixels = np.c_[np.linspace(660., 660. + pixel_length, 128), np.full(128, 450.)]
    reference = np.column_stack(cam.image_to_ground(*pixels.T))
    centre = reference + [1., 0.]
    left, right = reference + [3., 0.], reference - [1., 0.]
    cp = np.column_stack(cam.ground_to_image(*centre.T))
    edge = np.column_stack(cam.ground_to_image(*left.T))
    road = RoadGeometry(status="low", confidence=.4, width=4., path_model="polyline", path_camera=cam,
        ref_ground=reference, ref_px=pixels, center_ground=centre, center_px=cp,
        left_ground=left, right_ground=right, visible_edge_px=edge,
        x_near=float(reference[:, 0].min()), x_far=float(reference[:, 0].max()),
        support_mask=np.ones((360, 640), np.uint8),
        conf_parts={"near_approach_unavailable": 1., "visible_verge": 1., "inferred_fraction": 1.})
    result, corridor = prepare_parametric_corridor(road, cam, cfg)
    assert bool(result.usable) is expected_usable
    assert np.array_equal(result.visible_edge_px, edge)
    if expected_usable:
        assert corridor is not None
        assert len(result.ref_px) == len(pixels)
        assert np.allclose(result.ref_px, pixels)
    else:
        assert result.status == "fail" and corridor is None
        assert result.ref_px is None and result.center_px is None
        assert result.ref_ground is None and result.center_ground is None


def test_supported_near_approach_remains_when_only_a_tiny_centre_fragment_is_visible():
    cfg, cam, road, motion, evidence = bend_scene()
    joined = connect_approach(road, motion, cam, evidence, cfg)
    assert joined is not road and joined.conf_parts["approach_connector"]
    # The connector deliberately has no invented near centreline. Only a
    # tiny far centre fragment may remain, while the actual reference is long.
    joined = replace(joined, center_ground=joined.center_ground[-3:], center_px=joined.center_px[-3:],
                     support_mask=np.ones_like(evidence, dtype=np.uint8))
    centre_length = np.linalg.norm(np.diff(joined.center_px, axis=0), axis=1).sum()
    reference_length = np.linalg.norm(np.diff(joined.ref_px, axis=0), axis=1).sum()
    assert centre_length < 20. and reference_length > 200.
    result, corridor = prepare_parametric_corridor(joined, cam, cfg)
    assert result.usable and corridor is not None
    assert result.conf_parts["approach_connector"]
    assert result.ref_px[0, 1] >= .80 * cam.height
    assert len(result.center_ground) <= 3
