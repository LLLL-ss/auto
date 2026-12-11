"""v0.27.1: lost pavement review (larger model restores road the fast model drops), corridor while crawling."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.road_loss import LostPavementReview, ego_ground_homography
from ruralav.planning.road_guidance import CrawlSpeedGate, VisibleRoadGuidance
from test_road_guidance import scene, warm
from test_vehicle_anchored_guidance import anchored, near_pavement

SIZE = (640, 360)
IDENTITY = np.eye(3)


def road_prob(left=200, right=440, top=180):
    prob = np.zeros((SIZE[1], SIZE[0]), np.float32)
    prob[top:, left:right] = .95
    return prob


def review():
    return LostPavementReview(load_config())


def step(stage, prob, t, model=None, transform=IDENTITY, boxes=()):
    """One frame as the pipeline runs it; returns (probability used, larger model asked)."""
    asked = False
    if stage.begin(prob, t, transform, SIZE):
        lost = stage.suspect(prob, SIZE, boxes)
        if lost is not None:
            if stage.wants_model(t) and model is not None:
                stage.observe(model, t)
                asked = True
            prob = stage.apply(prob, lost, t)
    stage.commit(prob, t)
    return prob, asked


def test_dropped_road_is_restored_when_the_larger_model_confirms_it():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    broken = full.copy()
    broken[220:300, 200:300] = .3                      # the fast model drops a block of the lane
    out, asked = step(stage, broken, 1/16., model=full)
    assert asked and np.all(out[224:296, 204:296] >= .5)
    assert stage.last_fraction > 0.


def test_only_previously_seen_road_is_restored_never_new_road():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    broken = full.copy()
    broken[220:300, 200:300] = .3
    wide = road_prob(left=100, right=540)              # the larger model calls a wider area road
    out, _ = step(stage, broken, 1/16., model=wide)
    assert np.all(out[:, :198] < .5) and np.all(out[:, 442:] < .5)
    assert np.all(out[:178] < .5)


def test_a_thin_strip_along_the_verge_is_not_restored():
    """Where the two models only disagree about the edge, the fast model's edge stays."""
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    slim = road_prob(left=212)                         # 12 px strip lost along the whole left edge (2160 px)
    out, asked = step(stage, slim, 1/16., model=full)
    assert not asked and np.array_equal(out, slim)
    both = slim.copy()
    both[220:300, 212:320] = .3                        # the strip and, next to it, a broad block
    out, asked = step(stage, both, 2/16., model=full)
    assert asked and np.all(out[224:296, 230:316] >= .5)
    assert np.all(out[185:205, :211] < .5)             # the strip away from the block stays as the fast model has it


def test_a_real_loss_is_not_restored_and_the_model_is_left_alone_for_a_while():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    narrow = road_prob(left=300)                       # the road really is narrower now; the larger model agrees
    out, asked = step(stage, narrow, 1/16., model=narrow)
    assert asked and np.array_equal(out, narrow)
    _, again = step(stage, narrow, 2/16., model=narrow)
    assert not again


def test_gradual_loss_over_several_frames_is_still_noticed():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    assert not stage.begin(road_prob(left=206), 1/16., IDENTITY, SIZE)     # 6 px per frame: below the trigger
    stage.commit(road_prob(left=206), 1/16.)
    for index in range(2, 7):
        step(stage, road_prob(left=200+6*index), index/16.)
    # The half-second memory still holds the full width.
    assert stage.begin(road_prob(left=242), 7/16., IDENTITY, SIZE)


def test_small_changes_and_objects_do_not_trigger():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    assert not stage.begin(road_prob(left=203), 1/16., IDENTITY, SIZE)     # edge moved by 3 px
    stage.commit(road_prob(left=203), 1/16.)
    covered = full.copy()
    covered[220:300, 200:300] = 0.                     # a vehicle now stands there
    box = (200*3, 220*3, 300*3, 300*3)                 # image pixels (1920x1080 -> 640x360)
    stage.begin(covered, 2/16., IDENTITY, (1920, 1080))
    assert stage.suspect(covered, (1920, 1080), [box]) is None


def test_memory_is_dropped_without_motion_or_after_a_gap():
    stage, full = review(), road_prob()
    step(stage, full, 0.)
    broken = full.copy()
    broken[220:300, 200:300] = .3
    assert not stage.begin(broken, 1/16., None, SIZE)          # ego motion unknown: the memory cannot be placed
    stage.commit(broken, 1/16.)
    assert not stage.begin(broken, 2., IDENTITY, SIZE)          # seek / long gap


def test_ego_homography_is_identity_at_rest_and_shifts_the_ground_towards_the_camera_when_driving():
    _, camera, _ = scene(0.)
    still = ego_ground_homography(camera, 1.4, 0., 0.)
    assert np.allclose(still/still[2, 2], np.eye(3), atol=1e-6)
    moved = ego_ground_homography(camera, 1.4, .5, 0.)
    point = np.array([[[camera.cx, .8*camera.height]]], np.float64)
    after = cv2.perspectiveTransform(point, moved)[0, 0]
    assert after[1] > point[0, 0, 1]                    # ground ahead moves down the image
    assert after[0] == pytest.approx(camera.cx, abs=1.)
    assert ego_ground_homography(camera, float("nan"), .5, 0.) is None


def test_crawl_gate_keeps_guidance_through_a_short_stop_only():
    cfg = load_config()
    gate = CrawlSpeedGate(cfg)
    floor = float(cfg["road_guidance"]["min_speed_mps"])
    assert floor < 2/3.6                                 # 2 km/h on the readout keeps the corridor
    assert gate.update(2/3.6, 0.) == pytest.approx(2/3.6)
    assert gate.update(0., 1.) > floor and gate.held     # short stop: treated as crawling
    assert gate.update(0., 5.) > floor
    assert gate.update(0., 5.5) == 0. and not gate.held  # longer stop: guidance pauses as before
    assert gate.update(0., 6.) == 0.                     # and stays paused until the vehicle moves again
    assert gate.update(1., 7.) == 1.
    assert np.isnan(gate.update(float("nan"), 8.))
    assert gate.update(0., 8.1) == 0.                    # a missing reading is not "recently moving"


def test_never_moved_vehicle_gets_no_corridor():
    gate = CrawlSpeedGate(load_config())
    assert gate.update(0., 0.) == 0. and gate.update(0., 1.) == 0.


def crawl_band(speed):
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    clear = near_pavement(camera, lambda x: 0.*x, 6.)
    mask = clear.copy()
    mask[int(.8*camera.height):, int(camera.cx)+60:] = 0     # kerb and ditch under the right part of the base
    result = anchored(cfg, camera).update(replace(source, speed_mps=speed), None, 3/16., mask, speed)
    reference = anchored(cfg, camera).update(replace(source, speed_mps=speed), None, 3/16., clear, speed)
    return camera, mask, result, reference


def test_crawling_band_is_pulled_in_to_the_pavement_edge():
    camera, mask, result, reference = crawl_band(.6)
    assert result.valid and result.partially_visible
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(raster, [np.rint(np.asarray(result.polygon_px)).astype(np.int32)], 1)
    before = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(before, [np.rint(np.asarray(reference.polygon_px)).astype(np.int32)], 1)
    off = lambda area: np.count_nonzero((area > 0) & (mask == 0))
    assert off(before) > 2000 and off(raster) < .15*off(before)
    # The left side, which is on pavement, is untouched.
    n = len(result.polygon_px)//2
    assert np.allclose(np.asarray(result.polygon_px)[:n], np.asarray(reference.polygon_px)[:n])


def test_band_at_driving_speed_keeps_its_fixed_base():
    _, _, result, reference = crawl_band(8.)
    assert np.allclose(np.asarray(result.polygon_px), np.asarray(reference.polygon_px))
