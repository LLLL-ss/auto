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
