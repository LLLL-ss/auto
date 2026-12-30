"""Paint beyond the steering horizon affects queue placement only."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav import config
from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, TrafficSignal
from test_marked_lane import CAM, VEH


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'other_lead', 'cut_in', 'uncertain_contact', 'stale', 'turn',
                                 'blocked', 'masked', 'no_paint', 'gap', 'single_pixel', 'occluded',
                                 'duplicate_id', 'near', 'conflict', 'short_fit', 'stale_fit', 'steep'])
def test_placement_requires_continuous_current_paint_to_the_entire_vehicle(side, case):
    cfg = config.load_config()
    lane = MarkedLane(cfg, CAM, VEH)
    lane.lane = LaneEstimate(True, 'tracking', left_rows=31, right_rows=29, extent_m=10.,
                             left_continuous_m=7.5, right_continuous_m=7.5)
    lane.times = [.1, .25, .4]
    lane.straight_entry = lane.locked = True
    lane.band = np.ones((6, 2))
    image = np.full((480, 640, 3), 120, np.uint8)
    road = np.ones((240, 320), np.float32)
    for y in range(252, 341):
        if case == 'no_paint' or (case == 'gap' and y == 282):
            continue
        x = round(320 + side*1.75*(y-240)/1.35)
        radius = 0 if case == 'single_pixel' else 2
        image[y, x-radius:x+radius+1] = (65, 202, 227)
    x = 320 + side*34
    left, right = sorted((x, x+side*34))
    car = Obstacle(33, 'car', .85, (left, 238, right, 260), zone='far', distance_m=9.,
                   distance_forward_m=8., distance_lateral_m=-side*1.1, distance_source='metric3d',
                   distance_status='low', in_corridor=False)
    scene = [car]
    if case == 'other_lead':
        scene.append(replace(car, track_id=44, in_corridor=True, box=(300, 235, 340, 264),
                             distance_forward_m=9., distance_lateral_m=.1))
    if case == 'duplicate_id':
        scene.append(replace(car))
    if case == 'cut_in':
        car.detector_box = (288, 235, 330, 262)
    if case == 'uncertain_contact':
        car.box = (294, 239, 325, 260)
    if case == 'stale':
        car.observation_age_s = .1
    if case == 'turn':
        lane.crossing = True
    if case == 'blocked':
        car.in_corridor = True
    if case == 'masked':
        road[139] = 0.
    if case == 'occluded':
        car.wiper_overlap = .2
    if case == 'near':
        car.distance_forward_m = 3.7
    if case == 'conflict':
        car.distance_conflict = True
    if case == 'short_fit':
        lane.lane = replace(lane.lane, left_continuous_m=1., right_continuous_m=1.)
    if case == 'stale_fit':
        lane.times.pop()
    if case == 'steep':
        lane.lane = replace(lane.lane, slope=.3)
    before = vars(car).copy()
    outside = lane.distant_queue_flanks(image, road, scene, .4)
    assert outside == ({id(car)} if case in ('clear', 'other_lead') else set())
    assert vars(car) == before
    if not outside:
        return
    reader = TrafficLightRecognizer(cfg, 640, 480)
    red = TrafficSignal(state='red', raw_state='red')
    reader.locate_stop(red, image, CAM, [car], .25, ('car',))
    assert red.stop.kind == 'lead_vehicle'
    reader.locate_stop(red, image, CAM, scene, .4, ('car',), outside_lane=outside)
    if case == 'other_lead':
        assert red.stop.kind == 'lead_vehicle' and '#44' in red.stop.note
        assert red.stop.distance_m == pytest.approx(7.)
    else:
        assert red.stop.kind == 'none' and reader.lead_memory is None
    assert vars(car) == before
