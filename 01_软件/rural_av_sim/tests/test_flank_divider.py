"""An outside car can project over the visible white divider while passing."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.obstacles import assign_zones
from ruralav.pipeline import _anchor_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.marked_lane import MarkedLane
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import Obstacle, RoadGeometry, VisualMotion
from test_camera_stop_stability import PROFILES, profile
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH


# Projections of a 4.6 m car on the outside of a bend. Its inner tyres
# stay 2.45 m from lane centre while the rear advances from 2.3 to 2.6 m.
PASS = (
    [(806, 398), (596, 398), (386, 293), (386, 234), (596, 222), (806, 222)],
    [(766, 385), (572, 385), (382, 291), (382, 234), (572, 224), (766, 224)],
    [(748, 379), (562, 379), (380, 290), (380, 234), (562, 225), (748, 225)],
)


def observe(path, side, scale, case):
    cfg = profile(path)
    cam = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale,
                  fy=CAM.fy*scale, cx=CAM.cx*scale, cy=CAM.cy*scale)
    lane = MarkedLane(cfg, cam, VEH)
    anchor = VehicleAnchoredGuidance(cfg, [cam], vehicle=VEH)
    fsm = AdvisoryFSM(cfg)
    yaw = -side*{'turn': 18., 'graze': 8.}.get(case, 0.)
    motion = VisualMotion(True, yaw_rate_deg_s=yaw, confidence=.95)
    prediction, corridor = MotionPredictor(cfg, cam, vehicle=VEH).predict(motion, 2.)
    clear = road_image(-side*.016)
    clear[clear[:, :, 0] == 45] = 122
    clear = cv2.resize(clear, (cam.width, cam.height))
    for t in (0., .15, .30):
        result = lane.update(clear, np.ones(clear.shape[:2]), t, 2., False)
    assert result.valid

    for i, outline in enumerate(PASS if case == 'clear' else PASS[1:2], start=3):
        t = .15*i
        image = clear.copy()
        road = np.ones(image.shape[:2], np.float32)
        poly = np.array(outline, np.int32)
        if case == 'cut_in':
            poly[1] = (407, 385)
        if side < 0:
            poly[:, 0] = 640-poly[:, 0]
        cv2.fillConvexPoly(image, poly*scale, (17, 42, 84))
        cv2.fillConvexPoly(road, poly*scale, 0.)
        y, x = np.where(road == 0.)
        a, b, c, d = box = (x.min(), y.min(), x.max(), y.max())
        if case == 'tyre':
            image[360:372, 320+side*np.arange(111, 127)] = 28
        elif case == 'glare':
            image[360:372, 320+side*np.arange(111, 127)] = 225
        elif case == 'hidden':
            image[332:345] = 122
        elif case == 'unverified':
            road[368, 320+side*110] = 0.
        kind = case if case in ('person', 'bicycle', 'motorcycle') else 'car'
        car = Obstacle(None if case == 'untracked' else 7, kind, .95, box,
                       observation_age_s=.1 if case == 'stale' else 0.,
                       wiper_contact_occluded=case == 'wiper')
        masked = road.copy()
        masked[b-3:d+4, max(0, a-3):c+4] = 0.
        marked = lane.update(image, masked, t, 2., False, road_pixels=road, obstacles=[car])
        assign_zones([car], corridor, cam.cy, cam.height, .2, .55, cam, parametric=True)
        assert car.in_corridor
        planned = marked
        if case == 'replan':
            # The independent planned band just grazes the corrected edge.
            planned = replace(marked, polygon_px=marked.polygon_px+[side*30., 0.])
        if case == 'end_row':
            path = np.array([[220, 385], [268, 310], [400, 310], [469, 385]], float)
            if side < 0:
                path[:, 0] = 640-path[:, 0]
            planned = replace(marked, polygon_px=path)
        boxes = _anchor_obstacles([car], planned, corridor, lane, marked, image, road, set())
        guide = anchor.update(marked, prediction, t, masked, 2., boxes=boxes)
        advice = fsm.update(RoadGeometry(status='ok'), [car], t, True, speed_mps=2.,
                            corridor_available=guide.valid)
        assert car.box == box
        yield guide, car, advice


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [1, 2])
def test_visible_divider_inside_car_box_does_not_trigger_braking(path, side, scale):
    for guide, car, advice in observe(path, side, scale, 'clear'):
        assert advice.state == 'CRUISE' and not car.in_corridor
        assert guide.valid and guide.source == 'painted_lane' and guide.vehicle_anchored


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['turn', 'graze', 'replan', 'end_row', 'cut_in', 'tyre', 'glare',
                                  'hidden', 'unverified', 'person',
                                  'bicycle', 'motorcycle', 'untracked', 'stale', 'wiper'])
def test_divider_never_hides_a_risk_or_ambiguous_contact(side, case):
    for _, car, advice in observe(None, side, 1, case):
        # The wiper invalidates the metric contact and keeps a near-zone warning.
        assert car.in_corridor and advice.state == ('SLOW' if case == 'wiper' else 'STOP')
