"""Keep measured flank clearance separate from steering and obstacle clearance."""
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
from test_roaming_modes import replay


def _passing(side):
    # Recorded box corners at frames 30 and 31. Both miss the paint band,
    # but cover a small triangle at the vehicle-anchored near edge.
    for end, top, bottom in ((192, 226, 396), (215, 230, 362)):
        a, b = (0, end) if side < 0 else (640-end, 640)
        yield 6, 'car', .93, (a, top, b, bottom)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_passing_box_just_outside_paint_rechecks_the_anchored_edge(replay, path, side):
    image = lane_image(side, -.10)
    road = np.zeros((240, 320), np.float32)
    road[124:210] = 1.
    clear = (image, (), 'none')
    frames = [clear]*6 + [(image, (box,), 'none') for box in _passing(side)] + [clear]*3
    trace = replay(path, road, frames, speed_kmh=0.)
    for result in trace[6:8]:
        car, = result.obstacles
        assert not car.in_corridor and car.lane_outside
    for result in trace[5:]:
        guide = result.road_guidance
        assert guide.valid and guide.source == 'painted_lane' and guide.vehicle_anchored
        assert guide.restart_path_verified and not guide.restart_path_blocked
        assert result.steering_wheel_turn.valid and result.advisory.state in ('CRUISE', 'SLOW')


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'tyre', 'missing', 'in_path', 'wiper', 'uncertain', 'person', 'car',
                                  'cycle', 'old', 'untracked', 'closing', 'approach'])
def test_overlapping_detections_and_missing_road_stay_excluded(case, side):
    model = MarkedLane(profile(None), CAM, VEH)
    image = lane_image(side, -.10)
    road = np.ones((480, 640), np.float32)
    for t in (0., .15, .30):
        marked = model.update(image, road, t, 0., False)
    assert marked.valid
    car = Obstacle(*next(_passing(side)))
    change = {'in_path': dict(in_corridor=True), 'wiper': dict(wiper_overlap=.3), 'old': dict(observation_age_s=.1),
              'uncertain': dict(score=.3), 'untracked': dict(track_id=None), 'closing': dict(ttc_s=.8)}
    car = replace(car, **change.get(case, {}))
    mask = np.ones_like(road, dtype=np.uint8)
    a, _, b, _ = car.box
    mask[223:400, max(0, a-3):b+4] = 0
    col = 190 if side < 0 else 450
    objects = [car]
    if case in ('person', 'car', 'cycle'):
        label = 'bicycle' if case == 'cycle' else case
        objects.insert(0, Obstacle(8, label, .98, (col-6, 270, col+6, 397)))
    if case == 'missing':
        road[395, col] = 0.
    if case == 'tyre':
        image[390:396, col-4:col+5] = 18
    if case == 'approach':
        model.crossing = True
    before = mask.copy()
    model.anchor_corners(image, road, objects, mask)
    if case == 'clear':
        assert mask[395, col] and not mask[350, col]
    else:
        assert np.array_equal(mask, before)


def _recheck(path, side, scale=1, change=''):
    cfg = profile(path)
    cam = replace(CAM, width=640*scale, height=480*scale, fx=CAM.fx*scale, fy=CAM.fy*scale,
                  cx=CAM.cx*scale, cy=CAM.cy*scale)
    image = cv2.resize(lane_image(side, 0., 470), (cam.width, cam.height))
    road = np.ones((cam.height, cam.width), np.float32)
    model = MarkedLane(cfg, cam, VEH)
    motion = PredictionOutput(valid=True, yaw_rate_deg_s=0., motion_observation_status='observed')
    for t in (0., .15, .30, .45, .60):
        marked = model.update(image, road, t, 1.25, False)
    assert marked.valid
    # Frame 17 follows a capture gap. Frame 18 still cannot steer. A cropped
    # visible surface must not latch an eight-frame lead-vehicle warning.
    for t, edge, top, bottom in ((1.052, 518, 266, 410), (1.355, 552, 273, 441)):
        second = t > 1.1
        if not second and change == 'inward':
            edge = 566
        a, b = (edge, 640) if side > 0 else (0, 640-edge)
        car = Obstacle(2, 'car', .85, tuple(v*scale for v in (a, top, b, bottom)),
                       distance_m=1., distance_forward_m=.39, distance_lateral_m=-side*.92,
                       distance_status='partial', distance_source='metric3d', distance_confidence=.11,
                       distance_target='visible_surface', distance_depth_m=1.71 if second else 1.92,
                       distance_limited=second)
        if second:
            fields = {'person': dict(cls='person'), 'cycle': dict(cls='bicycle'), 'id': dict(track_id=3),
                      'flow': dict(detection_source='optical_flow'), 'conflict': dict(distance_conflict=True),
                      'depth': dict(distance_depth_m=1.37), 'missing_depth': dict(distance_depth_m=np.nan),
                      'borrowed': dict(distance_borrowed=True), 'contact': dict(distance_target='ground_contact'),
                      'stale': dict(observation_age_s=.1), 'wiper': dict(wiper_contact_occluded=True),
                      'closing': dict(ttc_s=.3), 'on_path': dict(in_corridor=True, x_m=1.8)}
            car = replace(car, **fields.get(change, {}))
            if change == 'stripe':
                image[427:431] = 122
            if change == 'gap':
                road[423, 320+side*193] = 0.
            if change == 'turn':
                motion.yaw_rate_deg_s = 8.
            if change == 'motion':
                motion.motion_observation_age_s = .1
        mask = road.copy()
        mask[top*scale:bottom*scale, a*scale:b*scale] = 0.
        marked = model.update(image, mask, t, 1.25, False, road_pixels=road, obstacles=[car])
        assert not marked.valid and marked.polygon_px is None
        car.edge_flank = id(car) in model.departing_flanks(image, road, [car], t, 1.25, motion)
        if not second:
            assert not car.edge_flank
    objects = [car]
    if change in ('lead', 'pedestrian'):
        objects.append(Obstacle(5, 'person' if change == 'pedestrian' else 'car', .98,
                                (290, 220, 362, 405), x_m=1.8, in_corridor=True))
    red = TrafficSignal(state='red', raw_state='red') if change == 'red' else None
    advice = AdvisoryFSM(cfg).update(RoadGeometry(status='ok'), objects, t, True, speed_mps=1.25,
                                     signal=red, corridor_available=False)
    return car, advice


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('scale', [1, 2])
def test_departing_car_during_recheck_does_not_latch_a_queue(path, side, scale):
    car, advice = _recheck(path, side, scale)
    assert advice.blocker_index is None and car.edge_flank


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['inward', 'stripe', 'gap', 'turn', 'motion', 'person', 'cycle', 'id', 'flow',
                                  'conflict', 'depth', 'missing_depth', 'borrowed', 'contact', 'stale', 'wiper',
                                  'closing', 'on_path', 'lead', 'pedestrian', 'red'])
def test_departure_cannot_hide_other_traffic_or_override_signals(side, case):
    car, advice = _recheck(None, side, change=case)
    assert advice.state in ('STOP', 'WAIT')
    if case in ('lead', 'pedestrian'):
        assert advice.blocker_index == 1
    elif case != 'red':
        assert not car.edge_flank and advice.blocker_index == 0
