"""Known camera motion remains supported outside moving wiper obstructions."""
import math

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.occlusion import ShortOcclusionTracker
from ruralav.types import Obstacle
from test_visual_motion import camera


def scene():
    cam = camera()
    texture = np.random.default_rng(819).integers(30, 230, (720, 1280), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), .65)

    def render(frame, yaw_step=.004, blade=False):
        angle = yaw_step*frame
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        gray = cv2.warpPerspective(texture, cam.K@rotation@np.linalg.inv(cam.K), (1280, 720))
        mask = np.zeros_like(gray)
        if blade:
            y = (205, 285, 350, 250, 330, 220, 290, 360)[frame % 8]
            # Fine blade texture has independently moving corners and edges.
            foreground = np.random.default_rng(17).integers(0, 65, (150, 1280), dtype=np.uint8)
            gray[y:y+150] = np.roll(foreground, 35*frame, axis=1)
            mask[y:y+150] = 255
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), mask

    return cam, render


@pytest.mark.parametrize("yaw_step", [-.004, 0., .004])
def test_moving_textured_blade_does_not_override_the_known_camera_yaw(yaw_step):
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    rows = []
    for k in range(8):
        image, mask = render(k, yaw_step, blade=True)
        rows.append(tracker.update(image, k/16., occlusion_mask=mask))
    valid = [row for row in rows[1:] if row.valid]
    assert len(valid) >= 5
    truth = math.degrees(yaw_step)*16.
    assert max(abs(row.raw_yaw_rate_deg_s-truth) for row in valid) < .6
    # This checks actual returned fit evidence, not only the final lowpass.
    assert all(row.n_inliers >= 30 for row in valid)


def test_track_path_crossing_the_blade_is_rejected_even_with_clear_endpoints():
    tracker = VisualMotionTracker(load_config(), camera())
    mask = np.zeros((tracker.height, tracker.width), np.uint8)
    mask[170:175, 100:600] = 255
    a = np.array([[200., 160.], [200., 180.], [50., 160.], [200., 160.]])
    b = np.array([[200., 185.], [210., 180.], [50., 185.], [202., 165.]])
    np.testing.assert_array_equal(tracker._clear_occluded_tracks(a, b, mask, 1/16.),
                                  [False, True, True, True])


def test_previous_and_current_support_are_both_excluded_from_returned_tracks():
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    previous_mask = None
    for k in range(6):
        image, mask = render(k, blade=k in (1, 2, 4))
        result = tracker.update(image, k/16., occlusion_mask=mask)
        if result.valid:
            current_work = tracker._work_occlusion(mask, image.shape)
            blocked = np.zeros((tracker.height, tracker.width), np.uint8)
            for candidate in (previous_mask, current_work):
                if candidate is not None:
                    blocked |= candidate
            a = (result.points_px-result.flow_px)/[tracker.sx, tracker.sy]
            b = result.points_px/[tracker.sx, tracker.sy]
            assert tracker._clear_occluded_tracks(a, b, blocked, result.observation_dt_s).all()
        previous_mask = tracker._work_occlusion(mask, image.shape)


def test_new_features_avoid_the_blade_and_the_lk_window_border():
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    image, mask = render(1, blade=True)
    work = tracker._work_occlusion(mask, image.shape)
    feature_mask = tracker._feature_mask([], work, padding=12)
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (tracker.width, tracker.height))
    for spatial in (False, True):
        points = tracker._points(gray, feature_mask, spatial)
        assert points is not None and len(points) >= 30
        x, y = np.rint(points[:, 0]).astype(int).T
        assert np.all(feature_mask[y, x] > 0)
    assert np.all(feature_mask[round(285/tracker.sy)-12:round(435/tracker.sy)+12] == 0)


def test_large_occlusion_is_unavailable_then_clear_frames_recover_without_stale_mask():
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    for k in range(3):
        image, _ = render(k)
        assert tracker.update(image, k/16.).valid == (k > 0)
    image, _ = render(3)
    full = np.full(image.shape[:2], 255, np.uint8)
    invalid = tracker.update(image, 3/16., occlusion_mask=full)
    assert not invalid.valid and math.isnan(invalid.raw_yaw_rate_deg_s)
    clear = []
    for k in range(4, 7):
        image, mask = render(k)
        clear.append(tracker.update(image, k/16., occlusion_mask=mask))
    assert clear[-1].valid
    assert tracker.prev_occlusion is None and tracker.anchor_occlusion is None
    assert abs(clear[-1].raw_yaw_rate_deg_s-math.degrees(.004)*16.) < .6


def test_zero_mask_is_identical_to_no_mask_and_mask_is_not_mutated():
    cam, render = scene()
    old, masked = VisualMotionTracker(load_config(), cam), VisualMotionTracker(load_config(), cam)
    for k in range(5):
        image, mask = render(k)
        before = mask.copy()
        left = old.update(image, k/16.)
        right = masked.update(image, k/16., occlusion_mask=mask)
        np.testing.assert_array_equal(mask, before)
        assert left.valid == right.valid
        if left.valid:
            assert left.raw_yaw_rate_deg_s == right.raw_yaw_rate_deg_s
            np.testing.assert_array_equal(left.points_px, right.points_px)


def test_mask_state_is_cleared_on_reset_and_timestamp_discontinuity():
    cam, render = scene()
    tracker = VisualMotionTracker(load_config(), cam)
    image, mask = render(1, blade=True)
    tracker.update(image, 1., occlusion_mask=mask)
    assert tracker.prev_occlusion is not None and tracker.occlusion_history
    tracker.reset()
    assert tracker.prev_occlusion is None and tracker.anchor_occlusion is None
    assert not tracker.occlusion_history
    tracker.update(image, 1., occlusion_mask=mask)
    clear_image, _ = render(0)
    assert not tracker.update(clear_image, 2.).valid
    assert tracker.prev_occlusion is None
    assert not any(row[1] is not None for row in tracker.occlusion_history)
    assert not tracker.update(image, math.nan, occlusion_mask=mask).valid
    assert tracker.prev is None and tracker.prev_occlusion is None


@pytest.mark.parametrize("invalid", [np.zeros((1, 1)), np.zeros((720, 1280, 1)),
    np.full((720, 1280), np.nan)])
def test_invalid_mask_shape_or_values_are_rejected(invalid):
    tracker = VisualMotionTracker(load_config(), camera())
    with pytest.raises(ValueError, match="occlusion_mask"):
        tracker.update(np.zeros((720, 1280, 3), np.uint8), 0., occlusion_mask=invalid)


def test_a_thin_original_resolution_blade_survives_downsampling():
    tracker = VisualMotionTracker(load_config(), camera())
    mask = np.zeros((720, 1280), np.uint8)
    mask[301, 100:1100] = 255
    work = tracker._work_occlusion(mask, (720, 1280, 3))
    assert work is not None and np.count_nonzero(work) >= 490


def object_frame(dx=0):
    image = np.zeros((240, 340, 3), np.uint8)
    texture = np.random.default_rng(152).integers(40, 230, (160, 200, 3), dtype=np.uint8)
    image[50:210, 60+dx:260+dx] = texture
    return image


def test_obstacle_recovery_keeps_network_detection_despite_wiper_overlap():
    tracker = ShortOcclusionTracker(width=340)
    image = object_frame()
    ob = Obstacle(7, "bus", .8, (58., 48., 262., 212.))
    full_mask = np.full(image.shape[:2], 255, np.uint8)
    assert tracker.update(image, 0., [ob], full_mask) == [ob]
    current = Obstacle(7, "bus", .7, (61., 48., 265., 212.))
    assert tracker.update(object_frame(3), 1/16., [current], full_mask) == [current]


@pytest.mark.parametrize("masked_frame", ["previous", "current", "both"])
def test_wiper_motion_cannot_pull_a_missing_object_box(masked_frame):
    tracker = ShortOcclusionTracker(width=340)
    image = object_frame()
    ob = Obstacle(7, "bus", .8, (58., 48., 262., 212.))
    full_mask = np.full(image.shape[:2], 255, np.uint8)
    tracker.update(image, 0., [ob], full_mask if masked_frame in ("previous", "both") else None)
    result = tracker.update(object_frame(15), 1/16., [],
                             full_mask if masked_frame in ("current", "both") else None)
    assert result == [] and not tracker.tracks


def test_partial_blade_keeps_current_uncovered_object_flow_support():
    tracker = ShortOcclusionTracker(width=340)
    ob = Obstacle(7, "bus", .8, (58., 48., 262., 212.))
    before = object_frame()
    mask = np.zeros(before.shape[:2], np.uint8)
    mask[133:142] = 255
    before[mask > 0] = 0
    tracker.update(before, 0., [ob], mask)
    after = object_frame(3)
    after[mask > 0] = 0
    result = tracker.update(after, 1/16., [], mask)
    assert len(result) == 1
    assert result[0].detection_source == "optical_flow"
    assert result[0].box[0] == pytest.approx(61., abs=.7)
    assert not result[0].distance_valid and math.isinf(result[0].ttc_s)


def test_obstacle_track_path_not_only_endpoints_must_be_clear():
    mask = np.zeros((120, 180), np.uint8)
    mask[60:62] = 255
    a = np.array([[30., 50.], [90., 70.], [120., 58.]])
    b = np.array([[32., 70.], [92., 72.], [124., 59.]])
    np.testing.assert_array_equal(ShortOcclusionTracker._clear_paths(a, b, mask), [False, True, True])


def test_clear_object_flow_does_not_keep_old_mask_after_reset():
    tracker = ShortOcclusionTracker(width=340)
    image = object_frame()
    mask = np.full(image.shape[:2], 255, np.uint8)
    ob = Obstacle(7, "bus", .8, (58., 48., 262., 212.))
    tracker.update(image, 0., [ob], mask)
    tracker.reset()
    assert tracker.previous_occlusion is None
    tracker.update(image, 1., [ob])
    result = tracker.update(object_frame(3), 1.+1/16., [])
    assert len(result) == 1
    assert result[0].box[0] == pytest.approx(61., abs=.7)
