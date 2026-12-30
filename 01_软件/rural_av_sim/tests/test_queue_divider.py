"""Paint beyond the steering horizon affects queue placement only."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav import config
from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficSignal
from test_marked_lane import CAM, VEH


@pytest.mark.parametrize('color', ['red', 'yellow'])
@pytest.mark.parametrize('bar, car, kind, gap', [
    (7., 8.5, 'lead_vehicle', 6.5), (7., 9., 'stop_line', 7.), (7., 10., 'stop_line', 7.),
    (7., 6., 'lead_vehicle', 4.), (2.6, 4.5, 'lead_vehicle', 2.5), (0., 1., 'stop_line', 0.)])
def test_queue_compares_standoff_to_the_bumper_stop_and_keeps_both_limits(color, bar, car, kind, gap):
    from ruralav.planning.advisory import can_approach_stop
    from ruralav.vehicle.camera_policy import CameraPolicy
    from ruralav.vehicle.controller import VehicleController

    cfg = config.load_config()
    lights = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    policy = CameraPolicy(cfg, VehicleController(cfg['vehicle']), True)
    image = np.full((CAM.height, CAM.width, 3), 90, np.uint8)
    vehicle = Obstacle(11, 'car', .95, (280., 200., 365., 310.), in_corridor=True,
                       distance_m=car, distance_forward_m=car, distance_lateral_m=.1)
    for t, scene in [(0., [vehicle]), (.25, []), (1.6, [])]:
        marking = StopTarget('stop_line', bar, reached=bar == 0.)
        signal = TrafficSignal(state=color, raw_state=color, stop=marking, stop_measured=True)
        lights.locate_stop(signal, image, CAM, scene, t, ('car',))
        assert signal.stop.kind == (kind if t < 1.5 else 'stop_line')
        assert signal.stop.distance_m == pytest.approx(gap if t < 1.5 else bar)
        if signal.stop.kind == 'lead_vehicle':
            assert signal.stop.stop_bar_m == bar and signal.stop.observation_age_s == t
            assert not signal.stop_measured
        policy._approach_signal = signal
        for speed in (.55, 2.8):
            allowed = can_approach_stop(signal, speed, verified_path=True, **policy._signal_limits)
            assert bool(policy.feedback_veto(speed*3.6)) != allowed
            if bar <= 2.65:
                assert not allowed


def test_two_bar_detectors_cannot_relax_a_queue_limit():
    from ruralav.planning.visual_stop import VisualStop

    lead = StopTarget('lead_vehicle', 2., stop_bar_m=2.2, observation_age_s=0.)
    bar = VisualStop('stop_line', 2.6, row_v=345., segment_px=(223., 345., 421., 345.))
    assert bar.reconcile(lead, CAM).stop_bar_m == 2.2
    assert bar.reconcile(replace(lead, stop_bar_m=3.), CAM).stop_bar_m == 2.6
    conflict = bar.reconcile(replace(lead, distance_m=3.), CAM)
    assert not conflict.approach and conflict.previous_bar_m == 2.2


@pytest.mark.parametrize('case', ['clear', 'missing', 'broken', 'thin', 'wide', 'offset', 'colour',
                                  'weak', 'crosswalk', 'boundary', 'gap', 'repeat', 'side', 'dim'])
def test_grid_gap_requires_resolved_paint_on_distinct_sensor_rows(case):
    lane = MarkedLane(config.load_config(), CAM, VEH)
    lane.straight_entry = lane.locked = True
    lane.boundary_hold = case == 'boundary'
    lane.crosswalk = case == 'crosswalk'
    lane.previous = LaneEstimate(True, 'split_dash' if case == 'repeat' else 'tracking')
    current = LaneEstimate(False, 'one_side', left_rows=32, right_rows=2, extent_m=10.,
                           left_continuous_m=5. if case == 'side' else 7.75)
    image = np.full((CAM.height, CAM.width, 3), 110, np.uint8)
    for row in range(287, 292):
        if case == 'missing' or (case == 'broken' and row == 289):
            continue
        x = round(CAM.cx + 1.75 * (row-CAM.cy) / CAM.height_m)
        if case == 'offset':
            x += 5
        radius = {'wide': 5, 'thin': 0}.get(case, 2)
        colour = {'colour': (105, 205, 225), 'dim': 125}.get(case, 175)
        image[row, x-radius:x+radius+1] = colour
    samples = (np.array([20, 22 if case == 'gap' else 21]), np.full(2, 1.75),
               np.full(2, 18. if case == 'weak' else 35.))
    assert lane._split_dash(image, current, samples=samples) == (case == 'clear')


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
