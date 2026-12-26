"""The queue, road grid and lane tracker must publish one consistent stop."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, StopTarget, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_marked_lane import CAM
from test_traffic_light import ok_road


IMAGE = np.full((480, 640, 3), 70, np.uint8)
SIDE = Obstacle(223, 'car', .32, (332., 237., 340., 246.), distance_m=22.2,
                distance_forward_m=22.17, distance_lateral_m=-1.27, distance_status='low')


def red(**kwargs):
    return TrafficSignal(state='red', raw_state='red', light_distance_m=50., **kwargs)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [replace(SIDE, lane_outside=True),
                                 replace(SIDE, box=(300., 237., 308., 246.),
                                         distance_lateral_m=1.27, lane_outside=True)])
def test_distant_side_detection_cannot_create_a_queue_or_poison_the_next_frame(path, side):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    for t, obstacles in [(0., []), (.15, [side]), (.30, [])]:
        signal = red()
        reader.locate_stop(signal, IMAGE, CAM, obstacles, t, ('car',), offset_m=.84)
        assert signal.stop.kind == 'none'
        signal.stop = VisualStop('none', math.nan, approach=True).reconcile(signal.stop, CAM)
        assert fsm.update(ok_road(), obstacles, t, True, signal, 2.7, corridor_verified=True).state == 'SLOW'
    assert not side.in_corridor and side.lane_outside and side.distance_forward_m == 22.17


@pytest.mark.parametrize('change', [
    dict(in_corridor=True), dict(distance_status='measured'), dict(box=(316., 237., 325., 246.)),
    dict(box=(332., 239., 340., 259.)), dict(distance_m=6., distance_forward_m=6.),
    dict(zone='truncated'), dict(wiper_contact_occluded=True), dict(ttc_s=1.),
])
def test_ambiguous_or_close_obstacle_still_blocks_and_survives_a_miss(change):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for t, objects in [(0., [replace(SIDE, **change)]), (.15, [])]:
        signal = red()
        reader.locate_stop(signal, IMAGE, CAM, objects, t, ('car',), offset_m=.84)
        assert signal.stop.kind == 'lead_vehicle' and not signal.stop_measured


@pytest.mark.parametrize('path', PROFILES)
def test_replacing_one_stop_does_not_transfer_its_measurement_flag(path):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    old = StopTarget('stop_line', 12.)
    near = VisualStop('stop_line', 2., previous_bar_m=2.)
    signal = red(stop=old, stop_measured=True)
    reader.locate_stop(signal, IMAGE, CAM, [], .1, visual_stop=near)
    assert signal.stop is near and not signal.stop_measured
    signal = red(stop=old, stop_measured=True)
    reader.locate_stop(signal, IMAGE, CAM, [], .2)
    assert signal.stop is old and signal.stop_measured
    reader.locate_stop(signal, IMAGE, CAM, [], .2)
    assert not signal.stop_measured


def test_current_same_lane_queue_precedes_a_crosswalk_marking():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    lead = replace(SIDE, track_id=287, score=.75, in_corridor=False,
                   lane_outside=False, edge_flank=False,
                   distance_forward_m=18., distance_m=18.,
                   distance_lateral_m=.9, distance_confidence=.25)
    signal = TrafficSignal(state="red", raw_state="red",
                           stop=StopTarget("crosswalk", 14.3))
    reader.locate_stop(signal, IMAGE, CAM, [lead], .0, ("car",), offset_m=.84)
    assert signal.stop.kind == "lead_vehicle"
    assert signal.stop.distance_m == pytest.approx(16., abs=.05)


def test_central_forward_car_is_not_dropped_by_far_ground_projection():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    signal = red()
    reader.locate_stop(signal, IMAGE, CAM, [SIDE], .0, ("car",), offset_m=.84)
    assert signal.stop.kind == "lead_vehicle"
    assert signal.stop.distance_m == pytest.approx(20.2, abs=.1)


def test_queue_position_survives_a_short_detector_miss_with_a_crosswalk_visible():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    lead = replace(SIDE, track_id=288, score=.75, in_corridor=False,
                   lane_outside=False, edge_flank=False,
                   distance_forward_m=18., distance_m=18.,
                   distance_lateral_m=.9, distance_confidence=.25)
    first = TrafficSignal(state="red", raw_state="red",
                          stop=StopTarget("crosswalk", 14.3))
    reader.locate_stop(first, IMAGE, CAM, [lead], .0, ("car",), offset_m=.84)
    assert first.stop.kind == "lead_vehicle"
    second = TrafficSignal(state="red", raw_state="red",
                           stop=StopTarget("crosswalk", 14.3))
    reader.locate_stop(second, IMAGE, CAM, [], .9, ("car",), offset_m=.84)
    assert second.stop.kind == "lead_vehicle"
    assert second.stop.distance_m == pytest.approx(16., abs=.05)


def test_side_vehicle_does_not_replace_a_crosswalk_queue_position():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    signal = TrafficSignal(state="red", raw_state="red",
                           stop=StopTarget("crosswalk", 14.3))
    reader.locate_stop(signal, IMAGE, CAM, [SIDE], .0, ("car",), offset_m=.84)
    assert signal.stop.kind == "crosswalk"


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("marking", [
    StopTarget("stop_line", 7.),
    StopTarget("stop_line", 0., reached=True),
    StopTarget("crosswalk", 0., reached=True),
    StopTarget("crosswalk", 7., row_v=286., segment_px=(267., 286., 373., 286.)),
])
def test_car_beyond_visible_boundary_cannot_move_a_red_stop_forward(path, marking):
    reader = TrafficLightRecognizer(profile(path), CAM.width, CAM.height)
    distance = marking.distance_m + 4.
    car = replace(SIDE, in_corridor=True, distance_m=distance, distance_forward_m=distance,
                  distance_lateral_m=.1)
    for t, objects in [(0., [car]), (.9, [])]:
        signal = red(stop=marking, stop_measured=True)
        reader.locate_stop(signal, IMAGE, CAM, objects, t, ("car",), offset_m=.84)
        assert signal.stop is marking


def test_nearer_queue_remains_the_limit_even_if_the_camera_also_sees_a_stop_bar():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    car = replace(SIDE, in_corridor=True, distance_m=6., distance_forward_m=6.,
                  distance_lateral_m=.1)
    for t, objects in [(0., [car]), (1., []), (1.6, [])]:
        signal = red(stop=StopTarget("stop_line", 9.), stop_measured=True)
        reader.locate_stop(signal, IMAGE, CAM, objects, t, ("car",))
        if t <= 1.:
            assert signal.stop.kind == "lead_vehicle" and signal.stop.distance_m == 4.
            assert not signal.stop_measured
        else:
            assert signal.stop.kind == "stop_line" and signal.stop_measured
