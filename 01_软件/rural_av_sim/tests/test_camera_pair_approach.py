"""The current forward pair and road determine red-light approach and stopping."""
import numpy as np
import pytest

from ruralav.perception import traffic_light
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, front_pair
from ruralav.types import TrafficLamp
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import light, ok_road


def exposure(side='', mirror=False):
    image = np.full((480, 640, 3), 115, np.uint8)
    for x in (310, 332):
        image[202:210, x-1:x+1] = 45
        image[203, x-1:x+1] = (88, 172, 254)
        image[[204, 206, 208], x-1:x+1] = (92, 209, 238)
    boxes = [(308, 202, 312, 210)]
    if side:
        x = 277
        image[201:211, x:x+4] = 25
        image[204:208, x+1] = (125, 206, 238)
        image[204:208, x+2] = (3, 211, 242)
        if side == 'shaded':
            image[203:210, x+1] = (125, 206, 238)
            image[204:209, x+2] = (3, 120, 151)
            boxes.append((x, 201, x+4, 211))
        else:
            boxes.append((x, 203, x+4, 210))
    if mirror:
        image = image[:, ::-1].copy()
        boxes = [(640-u, y, 640-x, v) for x, y, u, v in boxes]
    return image, [light(b, .45 if i == 0 else .23) for i, b in enumerate(boxes)]


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [False, True])
def test_current_red_pair_after_a_miss_uses_the_two_forward_lenses(path, mirror, monkeypatch):
    # Padded colour components can span the full height of a side box.
    # Reproduce those classifier outputs while exercising the image checks.
    classify = traffic_light.classify_lamp

    def padded_component(img, box, options, score):
        if score == .23:
            return ('yellow', 'unknown', 11.) if box[1] == 203 else ('red', 'unknown', 9.)
        return classify(img, box, options, score)

    monkeypatch.setattr(traffic_light, 'classify_lamp', padded_component)
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    approach = VisualApproach()
    _, lane, _ = _approach_fixture()

    for i in range(12):
        image, boxes = exposure('bright' if i == 7 else 'shaded' if i == 11 else '', mirror)
        if i == 6:
            image[:240] = 60
            boxes = []
        t = i*.15
        signal = reader.update(image, boxes, t, 0., CAM.fx)
        approach.update(image, CAM, lane, signal, t, 2.3, True, False)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84,
                           visual_stop=approach.current, visual_camera=CAM)
        a = fsm.update(ok_road(), [], t, True, signal, 2.3, corridor_verified=True)
        if i >= 4:
            assert signal.state == 'red'
            assert a.state == 'SLOW', (i, signal, a)
        if i in (7, 11):
            assert front_pair(signal, CAM, 'red', image)
            assert signal.light_distance_m > 40.
            assert signal.stop.approach
    stopped = fsm.update(ok_road(), [], 1.8, True, signal, 0., corridor_verified=True)
    assert stopped.state == 'WAIT'


@pytest.mark.parametrize('fault', ['bright', 'shaded', 'red', 'white', 'amber', 'dim',
                                   'resolved', 'strong', 'between', 'compact', 'broken'])
@pytest.mark.parametrize('mirror', [False, True])
def test_parallel_strips_cannot_clear_an_aperture_or_a_central_conflict(fault, mirror):
    from ruralav.perception.lamp_surface import side_housing_strip

    image, boxes = exposure(fault, mirror)
    x, y, u, v = map(round, boxes[1].box)
    lamp = TrafficLamp((x, y, u, v), .23, 'red' if fault == 'shaded' else 'yellow',
                       'unknown', True, 9. if fault == 'shaded' else 11.)
    pair = ((310., 203.5), (332., 203.5))
    if mirror:
        pair = tuple((640-cx, cy) for cx, cy in pair)
    if fault in ('red', 'white', 'amber', 'dim', 'broken'):
        image[205:207, x+1:x+3] = {'red': (7, 22, 224), 'white': (240,)*3,
                                   'amber': (4, 176, 255), 'dim': (0, 98, 132),
                                   'broken': (35,)*3}[fault]
    elif fault == 'resolved':
        lamp.shape = 'round'
    elif fault == 'strong':
        lamp.score = .6
    elif fault == 'between':
        pair = ((x-9, 203.), (x+13, 203.))
    elif fault == 'compact':
        lamp.size_px = 3.
    assert bool(side_housing_strip(image, lamp, pair)) == (fault in ('bright', 'shaded'))


def _side_digits(mirror=False):
    image, boxes = exposure()
    # Low-saturation background, so the general print filter cannot
    # discard the entire box before the two narrow columns are checked.
    image[197:212, 265:272] = (180, 193, 203)
    image[203:211, 270] = (58, 211, 241)
    image[204:210, 271] = (4, 125, 155)
    image[205, 270:272] = (170, 175, 182)
    boxes.append(light((265, 197, 272, 212), .23))
    if mirror:
        image = image[:, ::-1].copy()
        boxes = [light((640-u, y, 640-x, v), ob.score)
                 for ob in boxes for x, y, u, v in [ob.box]]
    return image, boxes


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [False, True])
def test_oversized_side_digits_do_not_break_a_confirmed_red_approach(path, mirror, monkeypatch):
    classify = traffic_light.classify_lamp

    def padded(img, box, options, score):
        if score == .23:
            return 'yellow', 'digits', 17.
        return classify(img, box, options, score)

    monkeypatch.setattr(traffic_light, 'classify_lamp', padded)
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    approach = VisualApproach()
    _, lane, _ = _approach_fixture()
    for i in range(7):
        image, boxes = _side_digits(mirror) if i == 6 else exposure(mirror=mirror)
        signal = reader.update(image, boxes, i*.15, 0., CAM.fx)
        approach.update(image, CAM, lane, signal, i*.15, 2.3, True, False)
    assert signal.state == signal.raw_state == 'red'
    assert any(l.shape == 'digits' and l.color == 'yellow' and not l.relevant
               for l in signal.lamps)
    assert front_pair(signal, CAM, 'red', image)
    assert approach.current.approach and approach.stop_pair
    assert not front_pair(signal, CAM, 'green', image)


@pytest.mark.parametrize('fault', ['compact', 'bright', 'yellow', 'red', 'green', 'white',
                                   'extra', 'no_paint', 'central', 'unknown', 'near', 'gap'])
@pytest.mark.parametrize('mirror', [False, True])
def test_digits_strip_requires_off_axis_paint_and_no_lens(fault, mirror):
    from ruralav.perception.lamp_surface import side_housing_strip
    image, boxes = _side_digits()
    lamp = TrafficLamp(boxes[-1].box, .23, 'yellow', 'digits', True, 17.)
    pair = ((310., 203.5), (332., 203.5))
    if fault == 'compact':
        lamp.size_px = 3.
    elif fault == 'bright':
        lamp.score = .5
    elif fault == 'central':
        pair = ((258., 203.5), (280., 203.5))
    elif fault == 'near':
        pair = ((325., 203.5), (375., 203.5))
    elif fault == 'unknown':
        lamp.shape = 'unknown'
    elif fault == 'no_paint':
        image[204:210, 271] = 170
    elif fault == 'gap':
        image[206:208, 270:272] = 170
    else:
        image[204:206, 267:269] = dict(red=(38, 80, 237), green=(130, 254, 162),
                                       yellow=(30, 210, 255), extra=(4, 125, 155), white=(251,)*3)[fault]
    if mirror:
        image = image[:, ::-1].copy()
        lamp.box = (368, 197, 375, 212)
        pair = tuple((640-x, y) for x, y in pair)
    assert not side_housing_strip(image, lamp, pair)




def test_red_range_ignores_an_unrelated_off_axis_lamp_diameter(monkeypatch):
    image = np.full((480, 640, 3), 115, np.uint8)

    def classified(_image, box, _options, _score):
        return ("red", "round", 2.) if box[0] < 350 else ("red", "unknown", 4.)

    monkeypatch.setattr(traffic_light, "classify_lamp", classified)
    monkeypatch.setattr(traffic_light, "_simulator_heads",
                        lambda *_args, **_kwargs: ((316., 218.), (342., 218.)))
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    boxes = [light((314., 210., 318., 218.), .8),
             light((340., 210., 344., 218.), .8),
             light((380., 216., 387., 226.), .3)]

    signal = None
    for index in range(5):
        signal = reader.update(image, boxes, index * .15, 0., CAM.fx)

    assert signal.state == "red"
    assert signal.light_distance_m == pytest.approx(reader.lamp_m * CAM.fx / 2., rel=.01)