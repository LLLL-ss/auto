"""Obstacle clearance must use distinct observations on one camera timeline."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.obstacles import assign_zones
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_flank_sequence import CORRIDOR
from test_marked_lane import CAM
from test_obstacle_occlusion import fake_detector
from test_queue_hold_replay import lead


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('cut_in', [False, True])
def test_restarted_stream_rechecks_clear_lane_without_carrying_old_votes(path, cut_in):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    front = lead(3.8, .56, status='estimated')
    side = replace(front, box=(455., 234., 639., 367.), distance_lateral_m=-2., edge_flank=True)

    def observe(t, obstacles):
        return fsm.update(road, obstacles, t, True, speed_mps=0., corridor_verified=True).state

    assert observe(50., [front]) == 'WAIT'
    for i in range(1, 8):
        assert observe(50.+i*.12, [side]) == 'WAIT'
    # A camera restart puts its first exposure back at t=0. Even if a
    # vehicle has the same ID the old clearance history cannot be spent.
    assert observe(0., [side]) == 'WAIT'
    for i in range(1, 8):
        assert observe(i*.12, [side]) == 'WAIT'
    if cut_in:
        cut = replace(side, in_corridor=True, x_m=1.7, zone='near')
        assert observe(.96, [cut]) == 'STOP'
    else:
        assert observe(.96, [side]) == 'CRUISE'


@pytest.mark.parametrize('t', [5., 4.9, 2., 0., math.nan])
def test_out_of_order_frame_cannot_erase_a_continuously_visible_queue(t):
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    front = lead(3.8, .56, status='estimated')
    assert fsm.update(road, [front], 5., True, speed_mps=0.).state == 'WAIT'
    assert fsm.update(road, [], t, True, speed_mps=0.).state == 'WAIT'
    for i in range(1, 12):
        visible = lead(3.82, .33)
        advice = fsm.update(road, [visible], 5.+i*.12, True, speed_mps=0.)
        assert advice.state == 'WAIT' and advice.blocker_index == 0


def test_vehicle_visible_from_new_camera_origin_still_blocks_on_weak_depth():
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    assert fsm.update(road, [], 50., True, speed_mps=0.).state == 'CRUISE'
    assert fsm.update(road, [lead(3.8, .56, status='estimated')], 0., True, speed_mps=0.).state == 'WAIT'
    for i in range(1, 12):
        advice = fsm.update(road, [lead(3.82, .33)], i*.12, True, speed_mps=0.)
        assert advice.state == 'WAIT' and advice.blocker_index == 0


@pytest.mark.parametrize('initial', ['red', 'yellow', 'none'])
def test_replayed_green_cannot_clear_a_newer_signal_wait(initial):
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    stop = TrafficSignal(state=initial, raw_state='red' if initial == 'none' else initial)
    green = TrafficSignal(state='green', raw_state='green')
    assert fsm.update(road, [], 5., True, stop, 0.).state == 'WAIT'
    for t in [5., 4.9, 4.7, 4.8, 4.9, 0., *[i*.12 for i in range(1, 14)]]:
        assert fsm.update(road, [], t, True, green, 0.).state == 'WAIT'
    assert fsm.update(road, [], 5.15, True, green, 0.).state == 'CRUISE'


def test_delayed_batch_is_not_a_camera_restart():
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    child = Obstacle(6, 'person', .9, (307., 224., 362., 479.), zone='truncated', in_corridor=True)
    assert fsm.update(road, [child], 15., True, speed_mps=0.).state == 'STOP'
    for t in [15., 14.95, 14.9, 14.99, *[2.+i*.12 for i in range(16)]]:
        assert fsm.update(road, [], t, True, speed_mps=0.).state == 'STOP'
    for i in range(1, 8):
        assert fsm.update(road, [], 15.+i*.12, True, speed_mps=0.).state == 'STOP'
    assert fsm.update(road, [], 15.96, True, speed_mps=0.).state == 'CRUISE'


@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('kind', [0, 1, 3])  # bus, car, truck
@pytest.mark.parametrize('scenario', ['passing', 'fragment', 'cut_in', 'weak'])
def test_a_parallel_car_cannot_mask_a_new_cut_in(monkeypatch, left, kind, scenario):
    def row(a, b, c, d, score, cls):
        return [640-c, b, 640-a, d, score, cls] if left else [a, b, c, d, score, cls]

    # A new vehicle overlaps 40% by IoU but its centre and much of its
    # contact span are inside the flank's inner edge. The tracker has not
    # assigned it an ID on this first exposure.
    side = row(455, 228, 639, 396, .94, 1)
    cut = row(295, 223, 600, 402, .45 if scenario == 'weak' else .92, kind)
    second = {'passing': [], 'fragment': [row(477, 228, 621, 378, .86, kind)],
              'cut_in': [cut], 'weak': [cut]}[scenario]
    detector = fake_detector(monkeypatch, [[side], [side, *second]])
    image = np.zeros((480, 640, 3), np.uint8)
    fsm = AdvisoryFSM(profile(None))
    for t in (0., .15):
        objects = detector.detect(image, t)
        assign_zones(objects, CORRIDOR, 240., 480, .2, .55, CAM, parametric=True)
        advice = fsm.update(RoadGeometry(status='ok'), objects, t, True, speed_mps=2.2)
        if t > 0. and scenario == 'cut_in':
            assert advice.state == 'STOP' and advice.blocker_index is not None
            assert objects[advice.blocker_index].box == tuple(cut[:4])
        else:
            assert advice.state == 'CRUISE' and len(objects) == 1
