"""Response latency, turn continuity, and recovery from independent rendered images."""
import math

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.motion import VisualMotionTracker
from test_visual_motion import camera, correspondences
from ruralav.types import VisualMotion


def observe(tracker, rate, dt):
    return tracker._accept(VisualMotion(valid=True, yaw_rate_deg_s=rate,
        turn_angle_deg=rate*dt, sd_rate_deg_s=.05, confidence=.9, n_inliers=150), dt)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1, 1])
def test_turn_tail_with_small_corrections_releases_without_waiting_for_zero(fps, sign):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(fps):
        observe(tracker, sign*24., 1/fps)
    elapsed = 0.
    while elapsed < .5:
        # Every third observation exceeds the old 0.8 threshold. The old
        # consecutive-frame condition would remain in the previous turn.
        rate = sign * (1.5 if round(elapsed*fps) % 3 == 0 else .8)
        result = observe(tracker, rate, 1/fps)
        elapsed += 1/fps
        if result.direction == "straight":
            break
    assert .18 <= elapsed <= .5  # fast current-evidence tail confirmation
    assert result.direction == "straight" and result.turn_angle_deg == 0.


@pytest.mark.parametrize("rate", [-2.2, 2.2])
def test_sustained_mild_turn_is_not_released_by_tail_threshold(rate):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(48):
        result = observe(tracker, rate, 1/16)
    assert result.direction == ("left" if rate > 0 else "right")
    assert abs(result.turn_angle_deg-rate*3.) < 1e-6


def test_low_confidence_tail_does_not_end_a_turn():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observe(tracker, 24., 1/16)
    for _ in range(16):
        result = tracker._accept(VisualMotion(valid=True, yaw_rate_deg_s=1.1,
            turn_angle_deg=1.1/16, sd_rate_deg_s=.1, confidence=.2, n_inliers=30), 1/16)
    assert result.direction == "left"


@pytest.mark.parametrize('fps', [10, 16, 30, 60])
@pytest.mark.parametrize('rate', [-2.2, 2.2])
def test_mild_onset_is_confirmed_within_150ms_and_includes_initial_rotation(fps, rate):
    tracker = VisualMotionTracker(load_config(), camera())
    a,b = correspondences(0.)
    for _ in range(fps):
        assert tracker._fit(a,b,1/fps).direction == 'straight'
    a,b = correspondences(math.radians(rate)/fps)
    elapsed = 0.
    while elapsed <= .15:
        result = tracker._fit(a,b,1/fps)
        elapsed += 1/fps
        if result.direction != 'straight':
            break
    assert result.valid and result.direction == ('left' if rate > 0 else 'right')
    assert elapsed <= .15
    assert abs(result.turn_angle_deg-rate*elapsed) < .05


@pytest.mark.parametrize('rate', [-8., 8.])
def test_clear_turn_does_not_wait_for_display_rate_filter(rate):
    tracker = VisualMotionTracker(load_config(), camera())
    a,b = correspondences(0.)
    for _ in range(20):
        tracker._fit(a,b,1/16)
    a,b = correspondences(math.radians(rate)/16)
    result = tracker._fit(a,b,1/16)
    assert result.direction == ('left' if rate > 0 else 'right')
    assert abs(result.turn_angle_deg-rate/16) < .05


def test_short_weak_impulse_does_not_start_a_turn():
    tracker = VisualMotionTracker(load_config(), camera())
    a,b = correspondences(0.)
    tracker._fit(a,b,1/16)
    aa,bb = correspondences(math.radians(2.8)/16)
    assert tracker._fit(aa,bb,1/16).direction == 'straight'
    assert tracker._fit(a,b,1/16).direction == 'straight'
    assert tracker.event_angle == 0.


def test_two_duplicate_frames_do_not_end_a_turn_but_sustained_straight_does():
    tracker = VisualMotionTracker(load_config(), camera())
    a,b = correspondences(-.008)
    for _ in range(8):
        result = tracker._fit(a,b,1/16)
    angle = result.turn_angle_deg
    a,b = correspondences(0.)
    for _ in range(2):
        result = tracker._fit(a,b,1/16)
        assert result.direction == 'right'
        assert abs(result.turn_angle_deg-angle) < .1
    for _ in range(6):
        result = tracker._fit(a,b,1/16)
    assert result.direction == 'straight' and result.turn_angle_deg == 0.


def rendered_scene():
    cam = camera()
    noise = np.random.default_rng(37).integers(0,255,(720,1280),dtype=np.uint8)
    base = cv2.GaussianBlur(noise,(3,3),.7)

    def image(step):
        c,s = np.cos(-.008*step),np.sin(-.008*step)
        rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        gray = cv2.warpPerspective(base,cam.K@rotation@np.linalg.inv(cam.K),(1280,720))
        return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    return cam,image


def test_blank_frame_is_unavailable_then_recovery_measures_the_gap_without_resetting_angle():
    cam,image = rendered_scene()
    tracker = VisualMotionTracker(load_config(),cam)
    for k in range(6):
        result = tracker.update(image(k),k/16)
    prior = result.turn_angle_deg
    missing = tracker.update(np.zeros((720,1280,3),np.uint8),6/16)
    assert not missing.valid and missing.direction == 'unknown'
    assert math.isnan(missing.turn_angle_deg)
    recovered = tracker.update(image(7),7/16)
    assert recovered.valid and recovered.direction == 'right'
    assert recovered.note == '跨帧恢复跟踪'
    assert abs((recovered.turn_angle_deg-prior)-math.degrees(-.016)) < .15


def test_time_discontinuity_discards_the_old_turn():
    cam,image = rendered_scene()
    tracker = VisualMotionTracker(load_config(),cam)
    for k in range(6):
        result = tracker.update(image(k),k/16)
    assert result.direction == 'right'
    assert not tracker.update(image(6),2.).valid
    assert tracker.event_angle == 0. and tracker.anchor is None
    result = tracker.update(image(7),2.+1/16)
    assert result.valid and abs(result.turn_angle_deg) < 1.


def test_unrelated_scene_does_not_become_a_recovered_turn():
    cam,image = rendered_scene()
    tracker = VisualMotionTracker(load_config(),cam)
    for k in range(6):
        tracker.update(image(k),k/16)
    unrelated = np.random.default_rng(98).integers(0,255,(720,1280,3),dtype=np.uint8)
    assert not tracker.update(unrelated,6/16).valid
