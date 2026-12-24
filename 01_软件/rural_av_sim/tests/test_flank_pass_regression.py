"""A passing car alongside a dashed divider must not latch a queue during lane refit."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, PredictionOutput, RoadGeometry, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import lane_image
from test_marked_lane import CAM, VEH


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('change', ['clear', 'inside', 'person', 'blocked', 'missing', 'tyre', 'stale', 'near'])
def test_refit_needs_current_separation_and_clear_pavement(side, change):
    model = MarkedLane(profile(None), CAM, VEH)
    road = np.ones((240, 320), np.float32)
    image = lane_image(side, -.1)
    for t in (0., .15, .30, .45, .60):
        guide = model.update(image, road, t, 1.4, False)
    assert guide.valid
    model.lane = replace(model.lane, residual_m=.03)
    model.times = [1., 1.3]
    inner = 449. if change != 'near' else 430.
    a, b = (inner, 640.) if side > 0 else (0., 640.-inner)
    car = Obstacle(4, 'person' if change == 'person' else 'car', .91, (a, 224., b, 377.),
                   in_corridor=change == 'inside', observation_age_s=.1 if change == 'stale' else 0.,
                   distance_m=1.3, distance_forward_m=.64, distance_lateral_m=-side*1.13,
                   distance_source='metric3d', distance_status='partial', distance_target='visible_surface',
                   distance_confidence=.16, distance_depth_m=2.)
    model.separated = set() if change == 'missing' else {id(car)}
    model.separated_band = road > 0.
    if change == 'blocked':
        road[173, 160] = 0.
    if change == 'tyre':
        image[350:366, 320+side*np.arange(86, 122)] = 20
    result = model.departing_flanks(image, road, [car], 1.3, 1.4, PredictionOutput())
    assert (id(car) in result) == (change == 'clear')
    assert model.times == [1., 1.3]


def recheck(cfg, side, case='', scale=1):
    cam = replace(CAM, width=640*scale, height=480*scale, cx=320*scale, cy=240*scale,
                  fx=CAM.fx*scale, fy=CAM.fy*scale)
    model = MarkedLane(cfg, cam, VEH)
    pattern = lane_image(side, -.10)
    half = slice(320, None) if side > 0 else slice(None, 320)
    # One visible dash ahead of a clear strip of asphalt. The opposite line is solid.
    pattern[:282, half] = pattern[299:, half] = 122
    road = np.ones((240*scale, 320*scale), np.float32)
    for t in (0., .15, .30, .45, .60):
        guide = model.update(cv2.resize(pattern, (cam.width, cam.height)), road, t, 1.4, False)
    assert guide.valid
    motion = PredictionOutput(valid=True, motion_observation_status='observed', yaw_rate_deg_s=0.)
    # Rounded camera boxes from two exposures after a gap. The visible front
    # grows wider while the nearest body surface stays outside our path.
    for t, edge, top, bottom in ((1.14, 125, 263, 382), (1.42, 154, 235, 381)):
        second = t > 1.2
        if second and case == 'cut_in':
            edge = 192
        frame = pattern.copy()
        a, b = (640-edge, 640) if side > 0 else (0, edge)
        frame[top:bottom, a:b] = 24
        box = tuple(v*scale for v in (a, top, b, bottom))
        car = Obstacle(2, 'car', .93 if second else .61, box, detector_box=box,
                       distance_m=1.23 if second else 1.17, distance_forward_m=.60 if second else .54,
                       distance_lateral_m=-side*(1.07 if second else 1.03), distance_source='metric3d',
                       distance_status='partial' if second else 'low', distance_confidence=.13,
                       distance_target='visible_surface', distance_depth_m=2.28 if second else 2.12)
        pavement = road.copy()
        if second:
            fields = {'stale': dict(observation_age_s=.1), 'person': dict(cls='person'),
                      'bike': dict(cls='bicycle'), 'flow': dict(detection_source='optical_flow'),
                      'another': dict(track_id=3), 'closing': dict(ttc_s=.3), 'path': dict(in_corridor=True, x_m=2.),
                      'borrowed': dict(distance_borrowed=True), 'conflict': dict(distance_conflict=True),
                      'wiper': dict(wiper_contact_occluded=True), 'closer': dict(distance_depth_m=1.9),
                      'near_body': dict(distance_lateral_m=-side*.8), 'weak': dict(score=.42)}
            car = replace(car, **fields.get(case, {}))
            if case == 'turn':
                motion.yaw_rate_deg_s = 6.
            elif case == 'old_motion':
                motion.motion_observation_age_s = .1
            elif case == 'tyre':
                frame[350:365, 320+side*np.arange(86, 123)] = 16
            elif case == 'gap':
                pavement[178, 160+side*52] = 0.
        image = cv2.resize(frame, (cam.width, cam.height))
        masked = pavement.copy()
        masked[top*scale//2:bottom*scale//2+1, a*scale//2:b*scale//2+1] = 0.
        guide = model.update(image, masked, t, 1.4, False, road_pixels=pavement, obstacles=[car])
        car.edge_flank = id(car) in model.departing_flanks(image, pavement, [car], t, 1.4, motion)
        assert not guide.valid and guide.polygon_px is None  # Steering still needs a third observation.
        if not second:
            assert not car.edge_flank
    return car


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [1, 2])
@pytest.mark.parametrize('path', PROFILES)
def test_dashed_lane_recheck_does_not_hold_a_cleared_road(path, side, scale):
    cfg = profile(path)
    car = recheck(cfg, side, scale=scale)
    fsm = AdvisoryFSM(cfg)
    road = RoadGeometry(status='ok')
    waiting = fsm.update(road, [car], 1.42, True, speed_mps=1.4, corridor_available=False)
    assert waiting.blocker_index is None and car.edge_flank
    clear = fsm.update(road, [], 1.60, True, speed_mps=1.4, corridor_available=True, corridor_verified=True)
    assert clear.state == 'CRUISE'


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['cut_in', 'stale', 'person', 'bike', 'flow', 'another', 'closing', 'path',
                                  'borrowed', 'conflict', 'wiper', 'closer', 'near_body', 'weak', 'turn',
                                  'old_motion', 'tyre', 'gap', 'lead', 'pedestrian', 'red'])
def test_recheck_cannot_clear_a_real_or_uncertain_obstacle(side, case):
    cfg = profile(None)
    car = recheck(cfg, side, case)
    objects = [car]
    if case in ('lead', 'pedestrian'):
        objects.append(Obstacle(5, 'car' if case == 'lead' else 'person', .96, (290, 220, 358, 402),
                                in_corridor=True, x_m=1.9))
    signal = TrafficSignal(state='red', raw_state='red') if case == 'red' else None
    result = AdvisoryFSM(cfg).update(RoadGeometry(status='ok'), objects, 1.42, True, speed_mps=1.4,
                                     signal=signal, corridor_available=False)
    assert result.state in ('WAIT', 'STOP')
    if case in ('lead', 'pedestrian'):
        assert result.state == 'STOP' and result.blocker_index == 1
    elif case != 'red':
        assert not car.edge_flank and result.blocker_index == 0
