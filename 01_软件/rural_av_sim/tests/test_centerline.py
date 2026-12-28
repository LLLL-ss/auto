"""中线提取：用已知地面道路（直道、左弯、右弯）合成路面概率图，检查拟合结果和角度符号。"""
import math

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.geometry.calibration import nominal_intrinsics
from ruralav.geometry.camera import CameraModel
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.road_extract import RoadExtractor
from ruralav.planning.steering import SteeringEstimator

W, H, WW, WH = 1280, 720, 640, 360


def camera():
    fx, fy, cx, cy = nominal_intrinsics(W, H, 100.0)
    return CameraModel(W, H, fx, fy, cx, cy, math.radians(6.0), 0.0, 1.0, False)


def road_prob(cam, c0, c1, c2, width=4.0):
    xs = np.linspace(0.3, 60, 400)
    yc = c0 + c1 * xs + c2 * xs * xs
    lu, lv = cam.ground_to_image(xs, yc + width / 2)
    ru, rv = cam.ground_to_image(xs, yc - width / 2)
    poly = np.vstack([np.c_[lu, lv], np.c_[ru, rv][::-1]])
    poly = poly[np.isfinite(poly).all(1)] * (WW / W)
    prob = np.zeros((WH, WW), np.float32)
    cv2.fillPoly(prob, [poly.astype(np.int32)], 1.0)
    return prob


def run(c0, c1, c2, frames=6):
    cfg = load_config(overrides={"reference_path": {"mode": "center"}})
    cam = camera()
    ex = RoadExtractor(cfg, W, H, WW, WH)
    tr = CenterlineTracker(cfg, cam)
    st = SteeringEstimator(cfg, cam, None)
    prob = road_prob(cam, c0, c1, c2)
    for i in range(frames):
        g = tr.update(ex.extract(prob, cam.horizon_v()), i / 16)
        s = st.update(g, 10.0)
    return g, s


def test_straight_road():
    g, s = run(0.8, 0.0, 0.0)
    assert g.usable
    assert abs(g.coef[0] - 0.8) < 0.15 and abs(g.coef[1]) < 0.03
    assert abs(s.road_heading_deg) < 2.0 and s.direction == "straight"


def test_left_curve_positive():
    g, s = run(0.0, 0.0, 0.012)
    xp = s.preview_x
    truth = math.degrees(math.atan(2 * 0.012 * xp))
    assert s.road_heading_deg > 5.0 and abs(s.road_heading_deg - truth) < 3.0
    assert s.direction == "left"


def test_right_curve_negative():
    _, s = run(0.0, 0.0, -0.012)
    assert s.road_heading_deg < -5.0 and s.direction == "right"


def test_no_road_fails_cleanly():
    cfg = load_config()
    cam = camera()
    ex = RoadExtractor(cfg, W, H, WW, WH)
    tr = CenterlineTracker(cfg, cam)
    g = tr.update(ex.extract(np.zeros((WH, WW), np.float32), cam.horizon_v()), 0.0)
    assert g.status == "fail" and not g.usable and g.reason


def test_distorted_camera_with_both_edges_visible_has_no_inferred_near_extension():
    cfg = load_config()
    cam = camera()
    cam.calibrated = True
    cam.dist = np.array([.03, .01, .002, .001, .001])
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    tracker = CenterlineTracker(cfg, cam)
    scan = extractor.extract(road_prob(cam, 0., 0., 0., width=2.), cam.horizon_v())
    assert scan.ok and not np.any((scan.weight > 0) & ~(scan.left_ok | scan.right_ok))
    road = tracker.update(scan, 0.)
    assert road.usable and road.conf_parts["fit_degree"] == 1
    assert road.x_near == road.conf_parts["observed_x_near_h"] * cam.height_m
    assert "affine_near_extension" not in road.conf_parts


def test_offset_projection_tracks_gradual_restoration_after_a_clipped_right_edge():
    cfg, cam = load_config(), camera()
    extractor = RoadExtractor(cfg, W, H, WW, WH)
    tracker = CenterlineTracker(cfg, cam)
    scan = extractor.extract(road_prob(cam, 0., 0., 0.), cam.horizon_v())
    full = tracker.update(scan, 0.)
    assert tracker.ref_factor == 1.
    pavement = scan.prob_map.copy()
    scan.prob_map[:, int(.52 * WW):] = 0.
    tracker._geometry("ok", "", .9, {}, scan, tracker.c)
    clipped = tracker.ref_factor
    assert clipped < .9
    scan.prob_map = pavement
    restored = tracker._geometry("ok", "", .9, {}, scan, tracker.c)
    assert tracker.ref_factor == clipped + .08
    delta = full.ref_ground - full.center_ground
    np.testing.assert_allclose(restored.ref_ground, full.center_ground + tracker.ref_factor * delta)
    np.testing.assert_array_equal(restored.ref_px, np.column_stack(cam.ground_to_image(*restored.ref_ground.T)))
