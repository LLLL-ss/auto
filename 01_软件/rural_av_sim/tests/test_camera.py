"""相机模型：像素 ↔ 地面往返、地平线、偏航与消失点、单应矩阵模式。合成数据，仅验证公式。"""
import math

import numpy as np

from ruralav.config import load_config
from ruralav.geometry.calibration import build_camera, nominal_intrinsics
from ruralav.geometry.camera import CameraModel


def make_cam(pitch_deg=8.0, yaw_deg=2.0, h=1.5):
    fx, fy, cx, cy = nominal_intrinsics(1280, 720, 100.0)
    return CameraModel(1280, 720, fx, fy, cx, cy, math.radians(pitch_deg), math.radians(yaw_deg), h, True)


def test_round_trip_pinhole():
    cam = make_cam()
    x = np.array([2.0, 5.0, 10.0, 20.0, 35.0])
    y = np.array([-3.0, 1.0, 0.0, 2.5, -4.0])
    u, v = cam.ground_to_image(x, y)
    x2, y2 = cam.image_to_ground(u, v)
    assert np.allclose(x, x2, atol=1e-6) and np.allclose(y, y2, atol=1e-6)


def test_horizon_and_vanishing_point():
    cam = make_cam(pitch_deg=10.0, yaw_deg=3.0)
    u, v = cam.ground_to_image([1e6], [0.0])
    assert abs(v[0] - cam.horizon_v()) < 0.05
    # 光轴向左偏 → 车头正前方的消失点在图像中心右侧
    assert u[0] > cam.cx
    yaw_back = math.atan((u[0] - cam.cx) * math.cos(cam.pitch) / cam.fx)
    assert abs(yaw_back - cam.yaw) < 1e-6
    _, x_above = cam.image_to_ground([640.0], [cam.horizon_v() - 5])
    assert np.isnan(x_above).all()


def test_left_is_positive():
    cam = make_cam(yaw_deg=0.0)
    u_left, _ = cam.ground_to_image([10.0], [2.0])
    assert u_left[0] < cam.cx


def test_homography_mode_matches_pinhole():
    pin = make_cam(pitch_deg=9.0, yaw_deg=0.0, h=1.6)
    cam_to_front = 1.2
    xs, ys = np.meshgrid(np.linspace(3, 20, 6), np.linspace(-4, 4, 5))
    u, v = pin.ground_to_image(xs.ravel(), ys.ravel())
    import cv2
    Hb, _ = cv2.findHomography(np.c_[u, v], np.c_[xs.ravel() - cam_to_front, ys.ravel()], 0)   # 车头坐标
    calib = {"image_size": [1280, 720], "intrinsics": {}, "extrinsics": {"camera_height_m": 1.6},
             "ground_homography": Hb.tolist(), "vehicle": {"camera_to_front_m": cam_to_front}, "verified": False}
    cam = build_camera(load_config(), 1280, 720, calib, None)
    assert cam.calibrated and cam.H is not None
    gx, gy = cam.image_to_ground(u, v)
    assert np.allclose(gx, xs.ravel(), atol=1e-4) and np.allclose(gy, ys.ravel(), atol=1e-4)


def test_uncalibrated_camera_has_no_metric_scale():
    cam = build_camera(load_config(), 1280, 720, None, None)
    assert not cam.calibrated and cam.unit == "h" and cam.height_m == 1.0
