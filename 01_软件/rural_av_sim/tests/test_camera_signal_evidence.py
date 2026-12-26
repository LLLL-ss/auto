"""Use the same measured road markings and phase transitions on every camera profile."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.lamp_surface import repeated_red_trim, side_casing, unlit_side_candidate
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, front_pair
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficLamp
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM, VEH
from test_red_stop_position import painted_intersection
from test_signal_camera_recovery import shaded_slots
from test_signal_uneven_apertures import three_rows
from test_traffic_light import light, ok_road


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('fault', [None, 'stopped', 'no_bar', 'stale', 'turn', 'lost', 'shift', 'road'])
def test_yellow_to_red_vote_requires_fresh_paint_and_the_same_lamp(path, fault):
    tracker, fsm = VisualApproach(), AdvisoryFSM(profile(path))
    _, lane, signal = _approach_fixture(color='yellow')
    speed = 1.7
    for i in range(3):
        if i == 2:
            signal.raw_state = 'red'
            signal.observation_age_s = 1.2 if fault == 'stale' else .2
            signal.turning = fault == 'turn'
            if fault == 'stopped':
                speed = 0.
            signal.lamps = [replace(l, color='red') for l in signal.lamps]
            if fault == 'lost':
                signal.lamps.clear()
            if fault == 'shift':
                signal.lamps = [replace(signal.lamps[0], box=(317., 185., 323., 201.))]
        image = painted_intersection(11.25, bar=not (fault == 'no_bar' and i == 2))
        tracker.update(image, CAM, lane, signal, i*.2, speed, True, False)
    signal.stop = tracker.current or StopTarget()
    advice = fsm.update(ok_road(), [], .4, True, signal, speed, corridor_verified=fault != 'road')
    if fault is None:
        assert advice.state == 'SLOW'
        assert signal.stop.kind == 'stop_line' and signal.stop.segment_px is not None
        assert signal.stop.distance_m == signal.stop.coast_range_m == pytest.approx(11.25, abs=.3)
    else:
        assert advice.state == 'WAIT'


@pytest.mark.parametrize('color', ['red', 'green'])
@pytest.mark.parametrize('lit', [True, False])
def test_unlit_countdown_cannot_override_red_and_cannot_grant_green(color, lit):
    _, _, signal = _approach_fixture(color=color)
    frame = np.full((480, 640, 3), 50, np.uint8)
    signal.lamps.append(TrafficLamp((310., 176., 319., 196.), .4, 'yellow', 'digits', True, 20.))
    if lit:
        frame[184:188, 312:317] = (0, 172, 255)
    assert bool(front_pair(signal, CAM, color, frame)) == (color == 'red' and not lit)


def matched_pair(green, fault=None):
    image = np.full((480, 640, 3), 51, np.uint8)
    for x, w in ((304, 1), (331, 2)):
        image[202:207:2, x:x+w] = (12, 209, 242)
        image[199, x:x+w] = image[207, x:x+w] = (12, 209, 242)
        image[205:207, x:x+w] = 51
        y = 205 if green else 200
        image[y, x] = image[y+1, x:x+w] = (170, 252, 210) if green else (87, 174, 254)
    if green and fault == 'amber':
        image[203, 304] = (10, 155, 249)
    if green and fault == 'divider':
        image[202, 331:333] = 55
    if green and fault == 'upper':
        image[200, 331] = (87, 174, 254)
    if green and fault == 'mask':
        image[205, 332] = (170, 252, 210)
    return image, [] if green else [light((302, 198, 307, 209), .58)]


def sampled_pair(green, kind):
    if kind == 'matched':
        return matched_pair(green)
    if kind == 'reflection':
        image, anchor = shaded_slots(not green)
        image[214, 321] = 166
        return image, [anchor] if not green else []
    if kind == 'uneven':
        image, boxes = three_rows(green)
        image[206, 330:332] = 54
        image[208, 330:332] = 54
        if green:
            image[207:209, 330:332] = (171, 253, 207)
        return image, boxes
    image = np.full((480, 640, 3), 51, np.uint8)
    for x in (303, 327):
        image[201:208:2, x-1:x+1] = (12, 209, 242)
        image[201:204, x-1:x+1] = 51
        if x == 303:
            image[201, x-1:x+1] = (12, 209, 242)
            image[202, x-1:x+1] = 51 if green else (87, 174, 254)
            if green:
                image[206, x-1:x+1] = (170, 252, 210)
        else:
            image[201:203, x] = 51 if green else (87, 174, 254)
            if green:
                image[206:208, x] = (170, 252, 210)
            else:
                image[207, x] = 51
        image[203, x-1:x+1] = (12, 209, 242)
    return image, [] if green else [light((301, 200, 305, 209), .58)]


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('kind', ['reflection', 'uneven', 'orientation', 'matched'])
@pytest.mark.parametrize('fault', [None, 'conflict', 'shift', 'stale'])
def test_switch_needs_two_stationary_apertures_and_four_fresh_votes(path, kind, fault):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(10):
        green = i >= 5
        image, boxes = sampled_pair(green, kind)
        stamp = .18*i
        if green and fault == 'shift':
            image = np.roll(image, 2, axis=1)
        if green and fault == 'conflict':
            image[202:205, 311:314] = (32, 34, 250)
            boxes.append(light((310, 200, 315, 210), .84))
        if green and fault == 'stale':
            stamp += 3.
        signal = reader.update(image, boxes, stamp)
        if i == 4:
            assert signal.state == 'red'
        assert (signal.state == 'green') == (fault is None and i >= 8)


@pytest.mark.parametrize('fault', [None, 'bright', 'saturated', 'near', 'strong'])
def test_dark_background_cannot_erase_a_visible_signal(fault):
    image = np.full((480, 640, 3), 51, np.uint8)
    x = 333 if fault == 'near' else 372
    lamp = TrafficLamp((x, 189, x+12, 216), .5 if fault == 'strong' else .2,
                       'yellow', 'arrow_left', True, 21.)
    if fault == 'bright':
        image[204, x+4] = 250
    if fault == 'saturated':
        image[203, x+6] = (0, 100, 165)
    assert unlit_side_candidate(image, lamp, [(303, 207), (331, 207)]) == (fault is None)


def test_side_casing_requires_an_outer_strip_and_two_dark_slots():
    image = np.full((480, 640, 3), 51, np.uint8)
    lamp = TrafficLamp((454, 169, 462, 189), .23, 'yellow', 'unknown', True, 0.)
    image[169:189, 459:461] = (12, 211, 246)
    assert side_casing(image, lamp)
    image[175:183, 454:459] = (40, 65, 251)
    assert not side_casing(image, lamp)


@pytest.mark.parametrize('fault', ['upper', 'amber', 'divider', 'mask'])
def test_both_previous_apertures_must_go_dark_without_other_changes(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        image, boxes = matched_pair(i >= 5, fault)
        signal = reader.update(image, boxes, .18*i)
        if i == 4:
            assert signal.state == 'red'
        assert signal.state != 'green'


@pytest.mark.parametrize('fault', [None, 'bright', 'dim', 'single', 'strong', 'no_edge', 'interior'])
def test_repeated_red_trim_must_be_dim_horizontal_and_continue_outside_box(fault):
    image = np.full((64, 44, 3), 48, np.uint8)
    image[14:45:10, 13:25] = (68, 66, 110)
    image[49:51, 13:25] = (129, 144, 207)
    if fault == 'bright':
        image[17, 16] = (57, 116, 252)
    if fault == 'dim':
        image[14:17, 17:19] = (51, 59, 128)
    if fault == 'single':
        image[22:46] = 48
    if fault == 'no_edge':
        image[50] = 48
    if fault == 'interior':
        image[30:33, 16:19] = 246
    assert repeated_red_trim(image, (12, 10, 26, 50), .5 if fault == 'strong' else .24) == (fault is None)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', [None, 'stale', 'missing', 'unverified', 'near', 'invalid',
                                   'occupied', 'different', 'predicted', 'wiper', 'crossing', 'bike'])
def test_adjacent_car_cannot_move_the_stop_when_an_independent_object_blocks_the_band(side, fault):
    lane = MarkedLane(profile(None), CAM, VEH)
    image = np.full((480, 640, 3), 120, np.uint8)
    road = np.ones((480, 640), np.float32)
    for y in range(258, 430):
        depth = CAM.fx*CAM.height_m/(y-CAM.cy)
        for edge in (-1.75, 1.75):
            if edge > 0 and (fault == 'missing' or not 6.25 <= depth <= 8.75):
                continue
            u = round(320 + side*edge*(y-240)/1.35)
            w = max(1, round(.06*(y-240)/1.35))
            image[y, u-w:u+w+1] = 240
    for t in (0., .15, .30):
        lane.update(image, road, t, 1., False, road_pixels=road)
    a, b = (432, 636) if side == 1 else (4, 208)
    car = Obstacle(7, 'car', .92, (a, 230, b, 325), distance_m=2., y_m=-side*3.3)
    pavement = road.copy()
    pavement[312:339, 308:333] = 0.
    guide = lane.update(image, pavement, .45, 1., False, road_pixels=road, obstacles=[car])
    if fault == 'stale':
        car.observation_age_s = .1
    if fault == 'unverified':
        road[307, 320+side*45] = 0.
    if fault == 'near':
        car.box = (355, 230, 636, 325) if side == 1 else (4, 230, 285, 325)
    if fault == 'invalid':
        car.y_m = np.nan
    if fault == 'occupied':
        car.in_corridor = True
    if fault == 'different':
        car.detector_box = (336, 232, 520, 324)
    if fault == 'predicted':
        car.detection_source = 'track'
    if fault == 'wiper':
        car.wiper_overlap = .3
    if fault == 'crossing':
        lane.crossing = True
    if fault == 'bike':
        car.cls = 'bicycle'
    lead = Obstacle(10, 'car', .95, (267, 226, 370, 333), distance_m=2., y_m=0.)
    assert lane.queue_flanks(image, road, [car, lead]) == ({id(car)} if fault is None else set())
    assert not (guide and guide.valid)
    assert car.in_corridor == (fault == 'occupied')
    assert not car.lane_outside and not lead.lane_outside
