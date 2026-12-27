"""Closed road covers must remain visible risks on every camera entry."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.road_loss import ego_ground_homography
from ruralav.types import Obstacle, VisualMotion
from test_local_cruise import road_image
from test_marked_lane import CAM
from test_roaming_modes import PROFILES, replay  # noqa: F401 - offline camera fixture


def exposure(distance, shape='round', camera=CAM):
    # Draw a square pavement insert and its lid in road coordinates before
    # projection. Neither exposure is derived by warping the other.
    face = np.full((201, 201, 3), 225, np.uint8)
    if shape == 'box':
        face[40:161, 40:161] = 175
    else:
        cv2.circle(face, (100, 100), 65, (175, 175, 175), -1)
    if shape == 'hole':
        cv2.circle(face, (100, 100), 24, (5, 5, 5), -1)
    if shape == 'colored':
        cv2.circle(face, (100, 100), 24, (80, 189, 185), -1)
    edges = np.float32([[0, 0], [200, 0], [200, 200], [0, 200]])
    x, y = (1.1*(.5-edges/200)).T
    uv = np.column_stack(camera.ground_to_image(x+distance, y)).astype(np.float32)
    pixels = cv2.warpPerspective(face, cv2.getPerspectiveTransform(edges, uv),
                                 (camera.width, camera.height), borderValue=(125,)*3)
    if camera is CAM:
        pixels = np.maximum(pixels, road_image())
    a, b, w, h = cv2.boundingRect(uv)
    # Detector includes a strip of pavement below the plate.
    return pixels, (a, b, a+w, b+h+5)


@pytest.mark.parametrize('case', ['round', 'hole', 'colored', 'box', 'stationary', 'lost_middle'])
def test_short_motion_requires_three_consistent_lids(case):
    from ruralav.perception.hazards import pavement_cover

    image, box = exposure(4.1)
    middle, _ = exposure(4.3, 'hole' if case == 'lost_middle' else 'round')
    old, _ = exposure(4.5, case)
    ob = Obstacle(17, 'object', .4, box)
    warp = ego_ground_homography(CAM, 1., .2, 0.)
    args = image, middle, np.ones((240, 320), np.float32), ob, [ob], CAM, warp
    assert not pavement_cover(*args)
    older = (image if case == 'stationary' else old, warp @ warp)
    assert bool(pavement_cover(*args, older=[older])) == (case == 'round')


@pytest.mark.parametrize('case', ['pitch', 'flat', 'one_side', 'opposite', 'sideways', 'too_far'])
def test_ground_alignment_requires_both_sides_independent_of_the_cover(case):
    from ruralav.perception.hazards import _ground_row_shift

    previous = np.random.default_rng(341).integers(80, 175, (120, 240, 3), dtype=np.uint8)
    if case == 'flat':
        previous[:] = 120
    current = np.roll(previous, 3 if case == 'too_far' else 2, axis=0)
    if case == 'one_side':
        current[:, 150:] = 120
    if case == 'opposite':
        current[:, 150:] = np.roll(previous[:, 150:], -2, axis=0)
    if case == 'sideways':
        current = np.roll(current, 2, axis=1)
    # The lid itself cannot supply evidence for the correction.
    current[40:80, 90:150] = 170
    shift = _ground_row_shift(current, previous, np.eye(3), 90, 40, 60, 40)
    assert shift == (2 if case == 'pitch' else 0)


@pytest.mark.parametrize('left,right,expected', [
    ((3, -3), (-2, -2), -2), ((-2, 2), (2, 2), 2),
    ((0, 0), (0, 0), 0), ((1, -1), (1, -1), 0),
    ((2, -2), (-2, 2), 0), ((3, -3), (-3, -3), 0),
    ((3, -3), (-1, -1), 0), ((1, -1), None, 0),
])
def test_radial_correction_needs_two_textured_edges_at_the_same_depth(left, right, expected):
    from ruralav.perception.hazards import _radial_row_shift

    previous = np.random.default_rng(742).integers(85, 175, (120, 240, 3), dtype=np.uint8)
    current = np.full_like(previous, 115)
    for x, motion in ((30, left), (150, right)):
        if motion is not None:
            dx, dy = motion
            current[40:80, x:x+60] = previous[40-dy:80-dy, x-dx:x+60-dx]
    assert _radial_row_shift(current, previous, np.eye(3), 90, 40, 60, 40) == expected


@pytest.mark.parametrize('shape', ['round', 'hole', 'colored', 'box'])
def test_prior_roi_covers_the_entire_projected_distant_lid(shape):
    from ruralav.perception.hazards import pavement_cover

    image, (l, t, r, b) = exposure(5.8)
    ob = Obstacle(17, 'object', .4, (l, t-3, r, b+4))
    warp = ego_ground_homography(CAM, 1., .4, 0.)
    valid = pavement_cover(image, exposure(6.2, shape)[0], np.ones((240, 320), np.float32),
                           ob, [ob], CAM, warp)
    assert bool(valid) == (shape == 'round')


@pytest.mark.parametrize('prior_shape', ['round', 'box', 'hole', 'colored'])
def test_reproject_measured_plate_without_enlarging_the_trailing_asphalt(prior_shape):
    from ruralav.perception.hazards import pavement_cover

    image, (l, t, r, b) = exposure(4.1)
    ob = Obstacle(17, 'object', .4, (l-9, t-4, r+9, b+6))
    warp = ego_ground_homography(CAM, 1., .5, 0.)
    valid = pavement_cover(image, exposure(4.6, prior_shape)[0], np.ones((240, 320), np.float32),
                           ob, [ob], CAM, warp)
    assert bool(valid) == (prior_shape == 'round')


@pytest.mark.parametrize('width', [104, 105])
def test_closed_lid_measured_to_the_nearest_pixel(width):
    from ruralav.carla_road_cover import vision_cover

    image, (_, top, _, bottom) = exposure(4.1)
    ob = Obstacle(17, 'object', .4, (268, top, 268+width, bottom))
    assert bool(vision_cover(image, ob, CAM)) == (width == 104)


@pytest.mark.parametrize('mirror', [True, False])
@pytest.mark.parametrize('case', ['clear', 'colored', 'shadow', 'bright', 'dark', 'wide',
                                  'hole', 'other', 'stationary', 'no_road', 'strong'])
def test_off_center_cover_needs_empty_side_strips_and_ground_motion(mirror, case):
    from ruralav.perception.cover_geometry import vision_cover_box
    from ruralav.perception.hazards import pavement_cover

    image, (l, t, r, b) = exposure(4.1)
    previous = exposure(4.6, 'hole' if case == 'hole' else 'round')[0]
    extension = 37 if case == 'wide' else 21
    box = (l-3, t-3, r+extension, b+5) if mirror else (l-extension, t-3, r+3, b+5)
    ob = Obstacle(19, 'object', .57 if case == 'strong' else .31, box)
    x = r+6 if mirror else l-9
    patch = image[t+5:t+8, x:x+3]
    if case in ('bright', 'colored', 'shadow'):
        patch[:] = dict(bright=(192,)*3, colored=(87, 124, 145), shadow=(45,)*3)[case]
    elif case == 'dark':
        patch[0, :2] = 12
    objects = [ob]
    if case == 'other':
        objects.append(Obstacle(20, 'rock', .6, (x, t, x+6, b)))
    road = np.ones((240, 320), np.float32)
    if case == 'no_road':
        road[t//2, x//2] = .3
    warp = ego_ground_homography(CAM, 1., .5, 0.)
    assert not vision_cover_box(image, ob, CAM)
    if case == 'stationary':
        previous = image
    assert bool(pavement_cover(image, previous, road, ob, objects, CAM, warp)) == (case == 'clear')


@pytest.mark.parametrize('pixels', [2, 4])
def test_count_real_pixels_at_the_edge_of_the_cover_review(pixels):
    from ruralav.perception.hazards import pavement_cover

    image, box = exposure(4.1)
    ob = Obstacle(17, 'object', .4, box)
    l, _, r, bottom = box
    y, x = bottom + max(4, round(.1*(r-l))), (l+r)//2
    image[y-2:y-2+pixels//2, x:x+2] = 5
    warp = ego_ground_homography(CAM, 1., .5, 0.)
    assert bool(pavement_cover(image, exposure(4.6)[0], np.ones((240, 320), np.float32),
                               ob, [ob], CAM, warp)) == (pixels == 2)


@pytest.mark.parametrize('step,steps', [(.12, 3), (.09, 4), (.07, 5)])
def test_crawling_cover_needs_parallax_without_skipping_an_intervening_obstruction(step, steps):
    from ruralav.perception.hazards import pavement_cover

    image, box = exposure(4.1)
    ob = Obstacle(17, 'object', .4, box)
    warp = ego_ground_homography(CAM, 1., step, 0.)
    args = image, exposure(4.1+step)[0], np.ones((240, 320), np.float32), ob, [ob], CAM, warp
    older = [(exposure(4.1+i*step)[0], np.linalg.matrix_power(warp, i)) for i in range(2, steps+1)]
    assert not pavement_cover(*args, older=older[:-1])
    assert pavement_cover(*args, older=older)
    for j in range(len(older)):
        obstructed = list(older)
        obstructed[j] = exposure(4.1+(j+2)*step, 'hole')[0], older[j][1]
        assert not pavement_cover(*args, older=obstructed)


@pytest.mark.parametrize('path', PROFILES)
def test_closed_cover_slows_down_without_hiding_a_lead_or_the_lane(replay, monkeypatch, path):
    motion = VisualMotion(valid=True, direction='straight', yaw_rate_deg_s=0., sd_rate_deg_s=.02,
                          n_tracks=150, n_inliers=130, confidence=.9, observation_dt_s=.228)
    monkeypatch.setattr(VisualMotionTracker, 'update', lambda *_a, **_k: replace(motion))
    mask = np.zeros((240, 320), np.float32)
    mask[124:211] = 1.
    frames = []
    for i in range(10):
        image, box = exposure(7.6-i*.456)
        observations = [(17, 'object', .35, box)] if i >= 5 else []
        if i == 9:
            observations.append((11, 'car', .95, (245., 220., 395., 375.)))
        frames.append((image, observations, 'none'))
    trace = replay(path, mask, frames, speed_kmh=7.2)
    for result in trace[6:9]:
        cover, = result.obstacles
        assert cover.cls == 'object' and cover.in_corridor and not cover.carla_road_cover
        assert result.advisory.state == 'SLOW' and cover.clear_kind == 'low'
        assert not cover.pass_side and result.road_guidance.valid and result.steering_wheel_turn.valid
    assert trace[-1].advisory.state == 'STOP'
    assert trace[-1].obstacles[0].clear_kind != 'low'


@pytest.mark.parametrize('case', ['closed', 'missing', 'stale', 'weak_road', 'wiper', 'stationary',
                                  'no_motion', 'wrong_motion', 'lost_lid', 'hole', 'box', 'colored',
                                  'shadow', 'rock', 'debris', 'person', 'other', 'blind', 'strong'])
def test_closed_cover_requires_current_geometry_clear_pavement_and_parallax(case):
    from ruralav.perception.hazards import pavement_cover

    prior, _ = exposure(4.6, 'hole' if case == 'lost_lid' else 'round')
    image, box = exposure(4.1, case)
    ob = Obstacle(17, case if case in ('rock', 'debris', 'person') else 'object',
                  .91 if case == 'strong' else .4, box,
                  observation_age_s=.15 if case == 'stale' else 0., wiper_contact_occluded=case == 'wiper')
    obstacles = [ob]
    if case == 'other':
        obstacles.append(Obstacle(33, 'bicycle', .95, (310., 280., 325., 385.)))
    mask = np.ones((240, 320), np.float32)
    if case == 'weak_road':
        mask[165, 160] = .4
    if case == 'shadow':
        image[box[3]-4:box[3], 304:338] = 28
    if case == 'stationary':
        prior = image.copy()
    if case == 'missing':
        prior = None
    warp = ego_ground_homography(CAM, 1., -.5 if case == 'wrong_motion' else .5, 0.)
    if case == 'no_motion':
        warp = None
    camera = replace(CAM, calibrated=case != 'blind')
    assert bool(pavement_cover(image, prior, mask, ob, obstacles, camera, warp)) == (case == 'closed')


@pytest.mark.parametrize('scale,distance', [(1, 2.7), (2, 4.1), (3, 5.8)])
@pytest.mark.parametrize('case', ['round', 'hole', 'colored', 'box', 'held', 'flow', 'wiper', 'stale'])
def test_near_cover_and_higher_resolution_require_the_same_evidence(scale, distance, case):
    from ruralav.perception.hazards import pavement_cover

    camera = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale, fy=CAM.fy*scale,
                     cx=320.*scale, cy=240.*scale)
    previous, _ = exposure(distance+.4, case, camera)
    image, box = exposure(distance, case, camera)
    ob = Obstacle(17, 'object', .44, box, original_cls='rock' if case == 'held' else '',
                  detection_source='optical_flow' if case == 'flow' else 'detector',
                  wiper_overlap=.2 if case == 'wiper' else 0., observation_age_s=.2 if case == 'stale' else 0.)
    warp = ego_ground_homography(camera, 1., .4, 0.)
    mask = np.ones((240, 320), np.float32)
    assert bool(pavement_cover(image, previous, mask, ob, [ob], camera, warp)) == (case == 'round')


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('change', ['same', 'hole', 'new_track', 'lost', 'overlap', 'weak_road'])
def test_confirmed_lid_during_braking_still_requires_current_evidence(replay, monkeypatch, path, change):
    from ruralav.speed import SpeedSource
    sample = SpeedSource.sample_at

    def stop(self, t):
        value, origin, key = sample(self, t)
        return (0. if t >= 9*.228 else value), origin, key

    monkeypatch.setattr(SpeedSource, 'sample_at', stop)
    motion = VisualMotion(valid=True, direction='straight', yaw_rate_deg_s=0., sd_rate_deg_s=.02,
                          n_tracks=150, n_inliers=130, confidence=.9, observation_dt_s=.228)
    monkeypatch.setattr(VisualMotionTracker, 'update', lambda *_a, **_k: replace(motion))
    mask = np.zeros((240, 320), np.float32)
    mask[124:211] = 1.

    def frames():
        for i in range(12):
            image, box = exposure(7.6-min(i, 8)*.456, 'hole' if change == 'hole' and i == 10 else 'round')
            track = 19 if change == 'new_track' and i >= 10 else 17
            observations = [(track, 'object', .35, box)] if i >= 5 else []
            if i == 10 and change == 'lost':
                observations = []
            if i == 10 and change == 'overlap':
                observations.append((11, 'car', .95, (245., 220., 395., 375.)))
            if i == 10 and change == 'weak_road':
                mask[158:180, 153:165] = .3
            yield image, observations, 'none'

    trace = replay(path, mask, frames(), speed_kmh=7.2)
    assert trace[8].obstacles[0].clear_kind == 'low'
    assert trace[9].prediction.raw_speed_mps == 0.
    if change == 'same':
        for result in trace[9:]:
            assert result.obstacles[0].clear_kind == 'low'
            assert result.road_guidance.valid and result.advisory.state == 'SLOW'
    else:
        assert not any('井盖' in o.clear_note for result in trace[10:] for o in result.obstacles)
        if change == 'overlap':
            assert trace[10].advisory.state == 'STOP'


@pytest.mark.parametrize('prior,shift,expected', [(0, 3, 0), (1, 3, 0), (2, 3, 3),
                                                   (-2, -3, -3), (-2, 3, 0), (2, 4, 0)])
def test_pitch_change_over_multiple_exposures(prior, shift, expected):
    from ruralav.perception.hazards import _ground_row_shift

    previous = np.random.default_rng(341).integers(80, 175, (120, 240, 3), dtype=np.uint8)
    current = np.roll(previous, shift, axis=0)
    args = current, previous, np.eye(3), 90, 40, 60, 40
    assert _ground_row_shift(*args, preceding_shift=prior) == expected
    current[:, 150:] = 120
    assert not _ground_row_shift(*args, preceding_shift=prior)


@pytest.mark.parametrize('case', ['ok', 'asphalt', 'lid_only', 'hole', 'box', 'translated'])
def test_stopped_cover_stays_on_the_original_road_patch(case):
    from ruralav.perception.hazards import same_stopped_cover

    image, (x, y, u, v) = exposure(5.5)
    textured = np.random.default_rng(67).integers(99, 135, image.shape, dtype=np.uint8)
    anchor = image.copy()
    for patch in (slice(None, x-4), slice(u+4, None)):
        anchor[:, patch] = textured[:, patch]
    current = np.roll(anchor, 2, axis=0)
    if case == 'asphalt':
        # The projected fixture includes lane markings. Remove them
        # on both sides to leave a truly uniform road texture.
        anchor[:, :x-4] = 125
        anchor[:, u+4:] = 125
        current = np.roll(anchor, 2, axis=0)
    if case == 'lid_only':
        current[:, :x-4] = anchor[:, :x-4]
    if case in ('hole', 'box'):
        current[:, x:u] = np.roll(exposure(5.5, case)[0], 2, axis=0)[:, x:u]
    if case == 'translated':
        current = np.roll(current, 5, axis=1)
    ob = Obstacle(19, 'object', .4, (x, y+1, u, v+3))
    assert bool(same_stopped_cover(current, anchor, (x, y, u, v), ob, CAM)) == (case == 'ok')
