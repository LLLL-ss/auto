"""Regression cases for current camera evidence when stopping or approaching debris."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_hazard_detector import _detector
from test_marked_lane import CAM
from test_traffic_light import ok_road


FRAME = np.full((480, 640, 3), 90, dtype=np.uint8)
LEAD = Obstacle(17, 'car', .9, (305., 220., 335., 264.), in_corridor=True,
                distance_m=14., distance_forward_m=14., distance_lateral_m=.1)


@pytest.mark.parametrize('path', PROFILES)
def test_red_cannot_follow_a_car_across_the_nearer_camera_bar(path):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    for t, cars, gap in [(0., [LEAD], 4.), (.2, [], 3.6), (.4, [LEAD], 3.2)]:
        bar = VisualStop("stop_line", gap, row_v=335., segment_px=(240., 335., 400., 335.),
                         approach=True)
        signal = TrafficSignal(state="red", raw_state="red")
        reader.locate_stop(signal, FRAME, CAM, cars, t, ("car",), visual_stop=bar)
        assert signal.stop.kind == "stop_line"
        assert signal.stop.distance_m == gap
        assert not signal.stop_measured
    assert fsm.update(ok_road(), [LEAD], .4, True, signal, 2., corridor_verified=True).state == "WAIT"


def test_flow_box_cannot_renew_a_queue_range_between_detector_exposures():
    cfg = profile(None)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    car = replace(LEAD, distance_m=6., distance_forward_m=6.)
    for t, cars in [(0., [car]), (.3, [replace(car, detection_source="flow", observation_age_s=.3)]),
                    (.6, [])]:
        signal = TrafficSignal(state="red", raw_state="red")
        reader.locate_stop(signal, FRAME, CAM, cars, t, ("car",))
        assert signal.stop.kind == "lead_vehicle"
        assert signal.stop.observation_age_s == pytest.approx(t)


def test_small_road_object_moving_down_the_image_confirms_from_three_exposures():
    detector = _detector()
    # A low object in the lane grows slowly but travels several rows per frame.
    boxes = [(313., 287., 325., 292.5), (313., 291., 326., 297.),
             (312., 296., 326., 302.5), (312., 302., 327., 309.)]
    results = []
    for i, box in enumerate(boxes):
        detector.model.rows = [[*box, .42, 2]]
        results.append(detector.detect(FRAME, .2*i))
    assert results[:2] == [[], []]
    assert [[o.box for o in group] for group in results[2:]] == [[boxes[2]], [boxes[3]]]
    assert results[2][0].track_id == results[3][0].track_id


@pytest.mark.parametrize("fault", ["sideways", "jump", "stationary_size", "duplicate", "class", "backwards"])
def test_three_unrelated_small_boxes_are_not_a_moving_obstacle(fault):
    detector = _detector()
    for i in range(3):
        x = 313 + (7*i if fault == "sideways" else 0)
        y = 287 + (4*i if fault != "backwards" else -4*i)
        if i == 2 and fault == "jump":
            y += 7
        grow = 0 if fault == "stationary_size" else i
        label = 0 if fault == "class" and i == 1 else 2
        detector.model.rows = [[x, y, x+12+grow, y+5.5+.5*grow, .42, label]]
        assert detector.detect(FRAME, .2*i if fault != "duplicate" else 0.) == []


def test_nearby_high_score_box_does_not_steal_a_visible_debris_track():
    detector = _detector()
    detector.model.rows = [[300, 302, 313, 311, .8, 0]]
    initial, = detector.detect(FRAME, 0.)
    detector.model.rows = [[315, 302, 328, 311, .83, 0], [301, 302, 314, 311, .32, 0]]
    current = detector.detect(FRAME, .15)
    assert len(current) == 2
    assert {ob.track_id: ob.box for ob in current}[initial.track_id] == (301, 302, 314, 311)


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("width,height,score", [(7, 11, .26), (7, 12, .23)])
def test_dark_detector_box_cannot_borrow_a_whole_amber_lamp_from_padding(path, width, height, score):
    from test_traffic_light import light

    cfg = profile(path)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image = FRAME.copy()
    face = image[202:202+height, 318:318+width]
    face[:] = 23
    face[:, :2] = 98
    face[-3:, -2:] = 107
    face[6:8, 0] = [(48, 59, 81), (46, 60, 78)]  # Low-luminance fringe on the outside column
    face[-2, -3] = (63, 89, 103)
    image[201:203+height, 317] = (69, 117, 157)
    box = light((318, 202, 318+width, 202+height), score)
    for i in range(5):
        signal = reader.update(image, [box], .2*i)
        advice = planner.update(ok_road(), [], .2*i, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == "none"
        assert advice.state == "CRUISE"


@pytest.mark.parametrize("core", [(0, 85, 130), (7, 170, 245), (238, 238, 238)])
def test_middle_lens_still_stops_vehicle_beside_amber_padding(core):
    from test_traffic_light import light

    cfg = profile(None)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image = FRAME.copy()
    face = image[202:213, 318:325]
    face[:] = 23
    face[:, :2] = 98
    face[-3:, -2:] = 107
    face[6:8, 0] = [(48, 59, 81), (46, 60, 78)]  # Low-luminance fringe on the outside column
    face[-2, -3] = (63, 89, 103)
    image[201:214, 317] = (69, 117, 157)
    image[206:209, 320:323] = core
    for i in range(5):
        signal = reader.update(image, [light((318, 202, 325, 213), .26)], .2*i)
        advice = planner.update(ok_road(), [], .2*i, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == "yellow"
        assert advice.state == "WAIT"


@pytest.mark.parametrize("delta", [-.01, 0., .01])
def test_queue_gap_close_to_bar_keeps_stricter_braking_limit(delta):
    cfg = profile(None)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    signal = TrafficSignal(state="red", raw_state="red")
    car = replace(LEAD, distance_m=4.5+delta, distance_forward_m=4.5+delta)
    bar = VisualStop("stop_line", 2.5, row_v=349., segment_px=(240., 349., 400., 349.))
    reader.locate_stop(signal, FRAME, CAM, [car], .2, ("car",), visual_stop=bar)
    assert signal.stop.distance_m == pytest.approx(min(2.5, 2.5+delta))
    advice = AdvisoryFSM(cfg).update(ok_road(), [], .2, True, signal, .55, corridor_verified=True)
    assert advice.state == "WAIT"


def test_lost_bar_cannot_be_replaced_by_car_across_junction():
    cfg = profile(None)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    bar = VisualStop("stop_line", 3.2, row_v=330., segment_px=(240., 330., 400., 330.), approach=True)
    lost = VisualStop("none", previous_bar_m=3.2)
    for t, current in [(0., bar), (.2, lost), (.4, bar)]:
        signal = TrafficSignal(state="red", raw_state="red")
        reader.locate_stop(signal, FRAME, CAM, [LEAD], t, ("car",), visual_stop=current)
        advice = fsm.update(ok_road(), [], t, True, signal, 2.0, corridor_verified=True)
        assert advice.state == "WAIT"
        assert signal.stop.kind != "lead_vehicle"


def test_fast_lateral_motion_requires_current_image_support():
    # Camera turn. Adjacent samples are more than a box-width apart.
    import cv2

    boxes = [(593, 410, 620, 427), (563, 410, 591, 431), (529, 424, 559, 447)]
    texture = np.random.default_rng(7).integers(0, 180, (17, 27, 3), dtype=np.uint8)
    for changed in (False, True):
        detector = _detector()
        ids = []
        for i, (x, y, u, v) in enumerate(boxes):
            image = np.full((720, 1280, 3), 125, np.uint8)
            patch = cv2.resize(texture, (u-x, v-y))
            image[y:v, x:u] = 255-patch if changed and i == 1 else patch
            detector.model.rows = [[x, y, u, v, .65, 0]]
            rock, = detector.detect(image, i/8)
            ids.append(rock.track_id)
        assert len(set(ids)) == (3 if changed else 1)
