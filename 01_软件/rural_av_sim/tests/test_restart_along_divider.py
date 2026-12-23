"""The nearest part of a clipped side-car box extends past the lane fit."""
import cv2
import numpy as np
import pytest

from test_clipped_queue import lane_image
from test_roaming_modes import PROFILES, replay


def _beside(side, defect=''):
    # The line beside the parked car is solid. The opposite lane marker
    # has a gap. The car's lower corner projects to 2.10 m, inside the
    # first 2.25 m station but still visible in front of the bonnet.
    image = lane_image(side)
    opposite = slice(0, 320) if side > 0 else slice(320, 640)
    image[269:304, opposite] = 122
    body = np.array([[439, 245], [639, 227], [639, 413], [600, 380], [439, 304]])
    if side < 0:
        body[:, 0] = 640 - body[:, 0]
    road = np.ones((480, 640), np.float32)
    road[:246] = road[420:] = 0.
    cv2.fillConvexPoly(image, body, (20, 27, 24))
    cv2.fillConvexPoly(road, body, 0.)
    cols = 320 + side * np.arange(126, 140)
    left, right = (439, 639) if side > 0 else (1, 201)
    obs = [(5, 'car', .93, (left, 227, right, 413))]
    if defect == 'missing':
        road[404:410, cols] = 0.
    if defect == 'tyre':
        image[404:410, cols] = 18
    if defect in ('person', 'bicycle', 'car'):
        obs.append((9, defect, .97, (min(cols), 331, max(cols), 414)))
    if defect == 'divider':
        image[393:412, 320 + side * np.arange(198, 257)] = 122
    return image, road[::2, ::2].copy(), obs


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_green_after_a_stop_rechecks_pavement_below_last_paint_station(replay, path, side):
    image, road, objects = _beside(side)
    frames = [(image, objects, 'red')]*6 + [(image, objects, 'green')]*12
    trace = replay(path, road, frames, speed_kmh=0.)
    assert all(r.advisory.state == 'WAIT' for r in trace[3:6])
    for r in trace[-3:]:
        assert r.road_guidance.valid and r.road_guidance.source == 'painted_lane'
        assert r.road_guidance.restart_path_verified and not r.road_guidance.restart_path_blocked
        assert r.steering_wheel_turn.valid and r.advisory.state in ('SLOW', 'CRUISE')


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('defect', ['missing', 'tyre', 'person', 'bicycle', 'car', 'divider'])
def test_clear_light_cannot_fill_an_unverified_near_corner(replay, side, defect):
    image, road, objects = _beside(side, defect)
    trace = replay(PROFILES[1], road, [(image, objects, 'green')]*9, speed_kmh=0.)
    for r in trace[-3:]:
        assert not r.road_guidance.restart_path_verified
        assert r.advisory.state in ('WAIT', 'STOP')
