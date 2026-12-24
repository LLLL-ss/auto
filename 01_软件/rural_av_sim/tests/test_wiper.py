"""Transient blade masks must exclude local objects and never alter pixels."""
import math

import cv2
import numpy as np
import pytest

from ruralav.perception.wiper import WiperOcclusion

W, H = 320, 180


def scene():
    y, x = np.indices((H, W))
    gray = (145.+25.*x/W+20.*y/H+np.random.default_rng(19).normal(0., 3., (H, W)))
    return np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)


def blade(image, slope=0., middle=.5, thickness=12):
    yy, xx = np.indices((H, W))
    mask = abs(yy-(middle*H+slope*(xx-(W-1)/2))) <= thickness/2
    current = image.copy()
    current[mask] = (8, 10, 12)
    return current, mask


def detector(**options):
    return WiperOcclusion({"wiper": options}, W, H)


@pytest.mark.parametrize('vehicle', [{}, {'live_camera': True}, {'carla_navigation': True},
                                     {'carla_local_lane': True},
                                     {'carla_local_lane': True, 'carla_live_vision': True}])
def test_overhead_beam_does_not_hide_a_new_lower_strip_on_exterior_lane_camera(vehicle):
    original = np.full((480, 640, 3), 145, dtype=np.uint8)
    approach = original.copy()
    approach[125:142] = 10
    beam = original.copy()
    beam[104:121] = 10
    cfg = {'vehicle': vehicle, 'live': {'active': True}}
    for config in ({}, cfg):
        det = WiperOcclusion(config, 640, 480)
        det.update(approach, 0.)
        assert not det.update(beam, .1).active
    det = WiperOcclusion(cfg, 640, 480)
    det.update(original, 0.)
    assert det.update(beam, .1).active
    det.reset()
    det.update(approach, 0.)
    beam[305:316] = 10
    found = det.update(beam, .1)
    assert found.active and found.mask[310].all() and not found.mask[110].any()


@pytest.mark.parametrize('center, slope', [(250, 0.), (310, -.15), (310, .15)])
def test_exterior_opaque_strip_over_an_already_dark_endpoint(center, slope):
    clean = np.full((480, 640, 3), 145, np.uint8)
    clean[:, -96:] = 20
    vertical, horizontal = np.indices(clean.shape[:2])
    truth = abs(vertical - center - slope*(horizontal-319.5)) <= 8
    blocked = clean.copy()
    blocked[truth] = (8, 10, 12)
    cfg = {'vehicle': {'carla_local_lane': True}, 'live': {'active': True}}
    detector = WiperOcclusion(cfg, 640, 480)
    detector.update(clean, 0.)
    found = detector.update(blocked, .1)
    assert found.active and np.mean(found.mask[truth] > 0) >= .92
    assert not detector.update(clean, .2).active
    ordinary = WiperOcclusion({}, 640, 480)
    ordinary.update(clean, 0.)
    np.testing.assert_array_equal(ordinary.update(blocked, .1).mask, found.mask)


def test_exterior_single_endpoint_needs_an_opaque_strip():
    clean = np.full((480, 640, 3), 145, np.uint8)
    clean[:, -96:] = 20
    current = clean.copy()
    current[242:259] = 30
    cfg = {'vehicle': {'carla_local_lane': True}, 'live': {'active': True}}
    detector = WiperOcclusion(cfg, 640, 480)
    detector.update(clean, 0.)
    assert not detector.update(current, .1).active


@pytest.mark.parametrize("slope", [-.45, -.3, -.15, 0., .15, .3, .45])
def test_horizontal_and_tilted_blades_are_masked_on_their_first_visible_frame(slope):
    det = detector()
    original = scene()
    det.update(original, 0.)
    image, truth = blade(original, slope=slope)
    before = image.copy()
    found = det.update(image, 1/16.)
    assert found.active and found.confidence > .5
    assert found.mask.dtype == np.uint8 and found.mask.shape == (H, W)
    assert set(np.unique(found.mask)) <= {0, 255}
    assert np.mean(found.mask[truth] > 0) > .92
    assert found.coverage < .3
    assert np.array_equal(image, before)
    # Clear evidence clears the mask immediately, without a stale hold.
    cleared = det.update(original, 2/16.)
    assert not cleared.active and cleared.coverage == 0.


def test_consecutive_blade_frames_keep_detection_without_reconstructing_the_scene():
    det = detector()
    original = scene()
    det.update(original, 0.)
    blocked, truth = blade(original, thickness=20)
    for k in range(1, 4):
        row = det.update(blocked, k/16.)
        assert row.active
        assert np.mean(row.mask[truth] > 0) > .95
    assert not det.update(original, 4/16.).active


def test_stationary_new_dark_band_cannot_renew_an_old_bright_reference_forever():
    det = detector()
    original = scene()
    det.update(original, 0.)
    blocked, _ = blade(original, thickness=20)
    # Preserve the documented two/three-frame paused-blade support, then stop:
    # unchanged dark pixels cannot keep claiming a fresh temporal observation.
    results = [det.update(blocked, k/16.) for k in range(1, 25)]
    assert all(row.active for row in results[:3])
    assert not any(row.active for row in results[3:])


@pytest.mark.parametrize("dark_side", ["above", "below"])
def test_new_darkening_merging_into_a_dark_forest_has_no_two_sided_blade_support(dark_side):
    det = detector()
    clean = scene()
    if dark_side == "above":
        clean[:95] = 8
    else:
        clean[115:] = 8
    det.update(clean, 0.)
    current = clean.copy()
    current[95:115] = 8
    found = det.update(current, 1/16.)
    assert not found.active and not np.any(found.mask)


def test_expiring_a_paused_band_does_not_block_a_new_blade_position():
    det = detector()
    original = scene()
    det.update(original, 0.)
    blocked, _ = blade(original, middle=.30, thickness=14)
    for k in range(1, 4):
        assert det.update(blocked, k/16.).active
    moved, truth = blade(original, middle=.70, thickness=14)
    fresh = det.update(moved, 4/16.)
    assert fresh.active
    assert np.mean(fresh.mask[truth] > 0) > .95


def test_opaque_blade_can_overlap_a_partially_dark_background_on_one_side():
    det = detector()
    clean = scene()
    clean[45:84, :210] = 20
    det.update(clean, 0.)
    current, truth = blade(clean, middle=.5, thickness=20)
    found = det.update(current, 1/16.)
    assert found.active
    assert np.mean(found.mask[truth] > 0) > .95


def test_first_frame_with_a_stationary_dark_strip_has_no_temporal_evidence():
    det = detector()
    blocked, _ = blade(scene())
    assert not det.update(blocked, 0.).active
    assert not det.update(blocked, 1/16.).active


@pytest.mark.parametrize("kind", ["car", "pedestrian", "tree", "soft_shadow", "exposure"])
def test_local_targets_static_tree_and_soft_shadow_are_not_blades(kind):
    det = detector()
    clean = scene()
    if kind == "tree":
        clean[:100, 190:] = 15
    det.update(clean, 0.)
    current = clean.copy()
    if kind == "car":
        cv2.rectangle(current, (100, 85), (220, 150), (8, 8, 8), -1)
    elif kind == "pedestrian":
        cv2.rectangle(current, (145, 30), (173, 160), (8, 8, 8), -1)
    elif kind == "soft_shadow":
        current[90:115] = 80
    elif kind == "exposure":
        current[:] = 20
    found = det.update(current, 1/16.)
    assert not found.active and not np.any(found.mask)


def test_blade_mask_stays_local_and_clears_without_deleting_real_targets():
    det = detector()
    clean = scene()
    cv2.rectangle(clean, (140, 125), (180, 170), (5, 5, 5), -1)
    det.update(clean, 0.)
    current, _ = blade(clean, middle=.35)
    found = det.update(current, 1/16.)
    assert found.active
    assert not np.any(found.mask[125:170, 140:180])


def test_moving_dense_dark_foliage_is_not_a_transient_smooth_blade():
    rng = np.random.default_rng(27)
    forest = rng.integers(2, 52, (H, W, 3), dtype=np.uint8)
    det = detector()
    for k in range(8):
        # Much of the frame is dark, but only a minority of co-located pixels
        # becomes substantially darker; unrelated dark and moving support must
        # never be combined into a fictional strip.
        current = np.roll(forest, 7*k, axis=1)
        assert not det.update(current, k/16.).active


def test_a_top_trim_transition_is_not_a_blade_across_the_visible_road():
    det = detector()
    clean = scene()
    det.update(clean, 0.)
    current = clean.copy()
    current[:3] = 5
    assert not det.update(current, 1/16.).active


def test_shearing_cannot_move_a_clipped_top_trim_into_the_usable_scene():
    det = detector()
    clean = scene()
    det.update(clean, 0.)
    yy, xx = np.indices((H, W))
    current = clean.copy()
    current[yy < 7.+.05*xx] = 7
    assert not det.update(current, 1/16.).active


@pytest.mark.parametrize("thickness", [12, 20, 28])
def test_new_full_width_clipped_bottom_blade_gets_a_local_mask(thickness):
    det = detector()
    clean = scene()
    # A real object above the lower strip must remain outside the mask.
    clean[80:125, 35:75] = 240
    det.update(clean, 0.)
    current = clean.copy()
    current[-thickness:] = 8
    row = det.update(current, 1/16.)
    assert row.active
    assert np.mean(row.mask[-thickness:] > 0) > .95
    assert not np.any(row.mask[:round(.80*H)])
    assert not np.any(row.mask[80:125, 35:75])
    assert row.coverage <= .20
    assert not det.update(clean, 2/16.).active


def test_static_bottom_border_or_local_dark_object_cannot_trigger_the_bottom_exception():
    clean = scene()
    clean[-16:] = 8
    det = detector()
    assert not det.update(clean, 0.).active
    assert not det.update(clean, 1/16.).active
    det.reset()
    clean = scene()
    det.update(clean, 0.)
    local = clean.copy()
    local[-20:, :220] = 8
    assert not det.update(local, 1/16.).active


def test_bottom_blade_needs_substantial_temporal_darkening_on_both_sides():
    det = detector()
    clean = scene()
    # A persistent dark right side is not new right-side blade evidence.
    clean[-24:, -W//4:] = 8
    det.update(clean, 0.)
    current = clean.copy()
    current[-24:] = 8
    assert not det.update(current, 1/16.).active


def test_reset_backward_time_and_long_gap_require_a_fresh_reference():
    det = detector()
    clean = scene()
    blocked, _ = blade(clean)
    det.update(clean, 0.)
    row = det.update(blocked, 1/16.)
    assert row.active
    # Repainting the same instant never mutates temporal evidence again.
    assert det.update(clean, 1/16.) is row
    assert not det.update(blocked, -1.).active
    assert not det.update(blocked, 2.).active
    det.reset()
    assert not det.update(blocked, 3.).active
    assert not det.update(blocked, math.nan).active


def test_disabled_detection_and_dimension_mismatch():
    image = scene()
    assert not detector(enabled=False).update(image, 0.).active
    with pytest.raises(ValueError, match="尺寸"):
        detector().update(image[:100], 0.)
    with pytest.raises(ValueError, match="三通道"):
        detector().update(image[..., 0], 0.)


def test_sparse_local_motion_cannot_need_full_image_shears(monkeypatch):
    before = scene()
    current = before.copy()
    current[64:110, 140:174] = 10
    calls = []
    warp = cv2.warpAffine

    def counted(image, matrix, size, **kwargs):
        calls.append(size)
        return warp(image, matrix, size, **kwargs)

    det = detector()
    det.update(before, 0.)
    monkeypatch.setattr(cv2, 'warpAffine', counted)
    assert not det.update(current, .1).active
    assert not calls, "no projected row can span more than 34 of 320 columns"


@pytest.mark.parametrize("slope", [-.45, -.15, .05, .35, .5])
def test_sparse_diagonal_blade_with_subpixel_shear_keeps_full_mask(slope):
    image = scene()
    moving, _ = blade(image, slope=slope, thickness=6)
    det = detector()
    det.update(image, 0.)
    found = det.update(moving, .1)
    assert found.active
    y = np.rint(H/2 + slope*(np.arange(W)-(W-1)/2)).astype(int)
    assert found.mask[y, np.arange(W)].all()
