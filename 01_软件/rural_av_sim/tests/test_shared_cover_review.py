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
