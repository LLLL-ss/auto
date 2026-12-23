"""A masked vehicle rectangle can straddle an intact lane divider at a stop."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, TrafficLamp, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import lane_image
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH
from test_roaming_modes import replay  # noqa: F401


def _scene(side, defect='', scale=1):
    # Rounded bounds of a car seen alongside a stopped queue. The divider and
    # outer tyre are both in its rectangle, beyond the near edge of our lane.
    image = lane_image(side)
    road = np.zeros((480, 640), np.uint8)
    road[247:420] = 1
    body = np.array([[403, 235], [535, 230], [639, 230], [639, 332], [470, 332], [403, 291]])
    if side < 0:
        body[:, 0] = 640 - body[:, 0]
    cv2.fillConvexPoly(image, body, (18, 34, 60))
    cv2.fillConvexPoly(road, body, 0)
    corner = 320 + side * np.arange(79, 88)
    if defect == 'tyre':
        image[327:333, corner] = 20
    elif defect == 'missing':
        road[327:333, corner] = 0
    elif defect == 'divider':
        image[307:317, 320 + side * np.arange(86, 118)] = 122
    shape = (640 * scale, 480 * scale)
    a, b = (403, 639) if side > 0 else (1, 237)
    box = tuple(v * scale for v in (a, 232, b, 332))
    return (cv2.resize(image, shape), cv2.resize(road, shape, interpolation=cv2.INTER_NEAREST),
            Obstacle(1, 'car', .92, box))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('path', PROFILES)
def test_side_car_across_observed_divider_does_not_prevent_restarting(replay, side, path):
    image, road, car = _scene(side)
    mask = cv2.resize(road.astype(np.float32), (320, 240), interpolation=cv2.INTER_NEAREST)
    flank = [(car.track_id, car.cls, car.score, car.box)]
    lead = [(7, 'car', .98, (271, 222, 370, 368))]
    frames = [(image, flank + lead, 'none')] * 6 + [(image, flank, 'none')] * 16
    trace = replay(path, mask, frames, speed_kmh=0.)
    assert trace[5].advisory.state in ('STOP', 'WAIT')
    assert not trace[5].road_guidance.restart_path_verified
    for r in trace[-4:]:
        assert r.road_guidance.restart_path_verified and r.steering_wheel_turn.valid
        assert r.advisory.state in ('CRUISE', 'SLOW'), (r.advisory.reason, r.steering_wheel_turn.note)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [1, 2])
@pytest.mark.parametrize('defect', ['', 'tyre', 'missing', 'divider', 'untracked', 'stale', 'wiper', 'weak', 'other'])
def test_reacquired_corner_requires_clear_asphalt_and_current_divider(side, scale, defect):
    cfg = profile(None)
    cfg['road']['roi_bottom_ratio'] = .875
    cam = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale, fy=CAM.fy*scale,
                  cx=CAM.cx*scale, cy=CAM.cy*scale)
    lane = MarkedLane(cfg, cam, VEH)
    anchor = VehicleAnchoredGuidance(cfg, [cam], vehicle=VEH)
    steering = CorridorSteeringEstimator(cfg, vehicle=VEH)
    image, road, car = _scene(side, defect, scale)
    if defect == 'untracked':
        car.track_id = None
    elif defect == 'stale':
        car.observation_age_s = .12
    elif defect == 'wiper':
        car.wiper_contact_occluded = True
    elif defect == 'weak':
        car.score = .25
    a, b, c, d = car.box
    masked = road.copy()
    masked[b-3:d+4, max(0, a-3):c+4] = 0
    for t in (0., .15, .30, .45, .60):
        mark = lane.update(image, masked, t, 0., False, road_pixels=road, obstacles=[car])
    obstacles = [car]
    if defect == 'other':
        # A second box reported for the same exposure must still mask the corner.
        bounds = (390, 275, 414, 340) if side > 0 else (226, 275, 250, 340)
        obstacles.append(Obstacle(12, 'person', .9, tuple(v*scale for v in bounds)))
    contacts, checked = lane.verified_corners(image, road, obstacles)
    assert contacts.get(id(car), (a, c)) == (a, c)
    if defect:
        assert checked is None
        return
    assert mark.valid and checked is not None
    assert np.all(road[checked])
    masked[checked] = road[checked]
    guide = anchor.update(mark, None, t, masked, 0.)
    assert guide.restart_path_verified and steering.update(None, t, guide).valid


@pytest.mark.parametrize('scale', [1, 2])
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'wheel', 'missing', 'person', 'stale', 'red'])
def test_side_box_during_confirmed_green_crossing_scales_with_camera(scale, side, case):
    cam = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale, fy=CAM.fy*scale,
                  cx=CAM.cx*scale, cy=CAM.cy*scale)
    lane = MarkedLane(profile(None), cam, VEH)
    lights = [TrafficLamp(tuple(v*scale for v in (u, 180, u+6, 198)), .9, color='green', relevant=True)
              for u in (300, 342)]
    green = TrafficSignal(state='green', raw_state='green', lamps=lights)
    # Enter on green with continuous pavement and a confirmed straight approach.
    for i, sides in enumerate([(-1, 1)]*4 + [(-1,)]*2):
        image = cv2.resize(road_image(sides=sides), (cam.width, cam.height))
        marked = lane.update(image, np.ones(image.shape[:2]), .15*i, 2., False, crossing_signal=green)
    assert marked.valid and lane.crossing
    image = np.full((cam.height, cam.width, 3), 120, np.uint8)
    road = np.ones(image.shape[:2], np.uint8)
    body = np.array([[442, 237], [639, 221], [639, 404], [570, 404], [442, 291]])
    if side < 0:
        body[:, 0] = 640 - body[:, 0]
    cv2.fillConvexPoly(image, body*scale, (12, 48, 79))
    cv2.fillConvexPoly(road, body*scale, 0)
    a, b = (442, 639) if side > 0 else (1, 198)
    box = tuple(v*scale for v in (a, 221, b, 404))
    ob = Obstacle(6, 'person' if case == 'person' else 'car', .91, box,
                  observation_age_s=.2 if case == 'stale' else 0.)
    x = (320 + side*129)*scale
    if case == 'wheel':
        image[391*scale:391*scale+5, x-2:x+3] = 15
    if case == 'missing':
        road[395*scale, x] = 0
    masked = road.copy()
    masked[221*scale-3:404*scale+4, max(0, a*scale-3):b*scale+4] = 0
    signal = TrafficSignal(state='red', raw_state='red') if case == 'red' else green
    current = lane.update(image, masked, .9, 2., False, road_pixels=road, obstacles=[ob], crossing_signal=signal)
    assert current.valid == (case == 'clear')
    assert lane.contact_span(ob, image, road) == (box[0], box[2])
