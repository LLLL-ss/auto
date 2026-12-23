"""Generated regression properties for measured camera motion and occlusion boundaries."""
import math
from random import Random

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.motion import VisualMotionTracker
from ruralav.types import VisualMotion
from test_visual_motion import camera


def _turn_observation(rate, dt):
    return VisualMotion(valid=True, yaw_rate_deg_s=rate, turn_angle_deg=rate*dt,
                       sd_rate_deg_s=.05, confidence=.9, n_inliers=150)


def test_local_turn_equals_a_time_weighted_signed_integral_for_generated_frame_intervals():
    """v0.32.6 turn-response and v0.10.0 motion-window regressions must not depend on FPS."""
    rng = Random(41027)
    for _ in range(12):
        tracker = VisualMotionTracker(load_config(), camera())
        tracker.direction = "left"
        tracker.event_elapsed_s = 20.
        history = []
        for _ in range(80):
            dt = rng.uniform(.009, .09)
            rate = rng.uniform(-32., 32.)
            step = rate * dt
            history.append((dt, step))
            result_angle, covered = tracker._local_turn(step, dt)
            remaining = min(1., sum(row[0] for row in history))
            expected_angle = 0.
            for sample_dt, sample_step in reversed(history):
                take = min(sample_dt, remaining)
                expected_angle += sample_step * take / sample_dt
                remaining -= take
                if remaining <= 1e-9:
                    break
            want_covered = min(1., sum(row[0] for row in history))
            assert covered == pytest.approx(want_covered)
            assert result_angle == pytest.approx(expected_angle, abs=1e-10)


def test_random_track_segments_crossing_one_pixel_wiper_support_are_always_rejected():
    """wiper_robustness v0.15.0: sampled track paths, not clear endpoints, decide support."""
    tracker = VisualMotionTracker(load_config(), camera())
    rng = np.random.default_rng(9037)
    mask = np.zeros((tracker.height, tracker.width), np.uint8)
    for _ in range(128):
        mx = float(rng.uniform(100, 540))
        my = float(rng.uniform(70, 290))
        dy = float(rng.integers(-19, 20))
        a = np.array([[mx-10., my-dy/2]])
        b = np.array([[mx+10., my+dy/2]])
        mask.fill(0)
        mask[int(np.rint(my)), int(np.rint(mx))] = 255
        assert tracker._clear_occluded_tracks(a, b, mask, .0625).tolist() == [False]


def test_generated_single_pixel_original_resolution_occlusions_survive_area_scaling():
    """A thin support cannot disappear on downsampling before optical-flow padding."""
    tracker = VisualMotionTracker(load_config(), camera())
    rng = np.random.default_rng(731)
    locations = [(0, 0), (1279, 719), (1279, 0), (0, 719)]
    locations.extend((int(x), int(y)) for x, y in zip(
        rng.integers(0, 1280, 100), rng.integers(0, 720, 100)))
    for x, y in locations:
        mask = np.zeros((720, 1280), np.uint8)
        mask[y, x] = 255
        work = tracker._work_occlusion(mask, (720, 1280, 3))
        assert work is not None and np.any(work)
        assert set(np.unique(work)).issubset({0, 255})


def test_signed_yaw_fit_is_unbiased_for_generated_nonsquare_or_distorted_cameras():
    """motion_prediction_v0100: independent 3-D rays must survive calibration changes."""
    rng = np.random.default_rng(601)
    for _ in range(12):
        fx = float(rng.uniform(1050., 2200.))
        fy = float(fx*rng.uniform(.68, 1.23))
        dist = (rng.uniform(-.18, -.03), rng.uniform(.005, .065),
                rng.uniform(-.002, .002), rng.uniform(-.002, .002), 0.)
        pitch, yaw = rng.uniform(-.10, .20), rng.uniform(-.12, .12)
        cam = CameraModel(1280, 720, fx, fy, 639.5, 359.5, pitch, yaw,
                          dist=np.asarray(dist))
        omega = float(rng.choice([-1., 1.])*rng.uniform(.005, .013))
        uv = rng.uniform([70., 75.], [1210., 645.], (500, 2))
        z = rng.uniform(12., 90., len(uv))
        points = np.c_[(uv[:, 0]-cam.cx)*z/cam.fx,
                       (uv[:, 1]-cam.cy)*z/cam.fy, z]

        def basis(heading):
            forward = np.array([np.cos(heading), np.sin(heading), 0.])
            left = np.array([-np.sin(heading), np.cos(heading), 0.])
            up = np.array([0., 0., 1.])
            return np.c_[-left, -np.sin(cam.pitch)*forward-np.cos(cam.pitch)*up,
                         np.cos(cam.pitch)*forward-np.sin(cam.pitch)*up]

        world = points @ basis(cam.yaw).T
        moved = (world-[.25, 0., 0.]) @ basis(cam.yaw+omega)
        a = cv2.projectPoints(points, np.zeros(3), np.zeros(3), cam.K, cam.dist)[0][:, 0]
        b = cv2.projectPoints(moved, np.zeros(3), np.zeros(3), cam.K, cam.dist)[0][:, 0]
        result = VisualMotionTracker(load_config(), cam)._fit(a, b, 1/16)
        assert result.valid
        assert result.direction == ("left" if omega > 0 else "right")
        assert result.raw_yaw_rate_deg_s == pytest.approx(math.degrees(omega)*16, abs=.15)
        np.testing.assert_allclose(result.points_px, b, atol=0.)
        np.testing.assert_allclose(result.flow_px, b-a, atol=0.)


def test_irregular_timestamp_turn_release_tracks_elapsed_time_not_frame_count():
    """v0.32.6 noisy-turn recovery must respect measured tail duration at variable FPS."""
    rng = Random(721)
    for _ in range(20):
        tracker = VisualMotionTracker(load_config(), camera())
        t = 0.
        while t < 1.:
            dt = rng.uniform(.02, .09)
            tracker._accept(_turn_observation(18., dt), dt)
            t += dt
        assert tracker.direction == "left"
        released_at = None
        elapsed = 0.
        while elapsed < .4:
            dt = rng.uniform(.02, .09)
            result = tracker._accept(_turn_observation(.45, dt), dt)
            elapsed += dt
            if result.direction == "straight":
                released_at = elapsed
                break
        assert released_at is not None and .18 <= released_at <= .27
        assert result.turn_angle_deg == 0.

