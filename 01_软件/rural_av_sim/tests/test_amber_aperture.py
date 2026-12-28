"""Distinguish a local dim amber lens from continuous printed pigment."""
import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import check_amber_aperture, is_amber_surface, striped_pair
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import TrafficLamp
from test_camera_stop_stability import PROFILES, profile
from test_carla_lane_lamps import printed_panel
from test_traffic_light import light, ok_road


def _repeated_panels(mirror=False):
    hsv = np.full((480, 640, 3), (20, 25, 80), np.uint8)
    pattern = np.full((31, 10, 3), (22, 175, 205), np.uint8)
    pattern[11:16, :6] = (15, 184, 193)
    pattern[9:12, 1:7] = (19, 45, 169)
    pattern[13:15, 2:4] = (15, 213, 196)
    pattern[4:13, -3:] = (6, 60, 55)
    pattern[22:28, -4:-1] = (6, 60, 55)
    hsv[168:189, 315:325] = pattern[:21]
    hsv[189:191, 315:325] = (22, 150, 160)
    hsv[135:197, 406:426] = cv2.resize(pattern, (20, 62), interpolation=cv2.INTER_NEAREST)
    other = (406, 135, 426, 197)
    if mirror:
        hsv = hsv[:, ::-1]
        other = (214, 135, 234, 197)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), [light((315, 168, 325, 189), .36), light(other, .6)]


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("mirror", [False, True])
def test_cropped_arrow_matching_an_unlit_print_does_not_latch_a_stop(path, mirror):
    image, boxes = _repeated_panels(mirror)
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    lone = TrafficLightRecognizer(cfg, 640, 480).update(image, boxes[:1], 0.)
    assert lone.raw_state == 'yellow'
    for i in range(6):
        t = i*.15
        signal = reader.update(image, boxes, t)
        assert signal.raw_state == signal.state == 'none'
        assert fsm.update(ok_road(), [], t, True, signal, 0., corridor_verified=True).state == 'CRUISE'


@pytest.mark.parametrize('case', ['stale', 'flow', 'occluded', 'pending', 'turned', 'strong',
                                  'different', 'history', 'duplicate'])
def test_repeated_panels_require_independent_current_detections_and_no_stop(case):
    image, boxes = _repeated_panels()
    reader = TrafficLightRecognizer({}, 640, 480)
    if case == 'stale':
        boxes[0].observation_age_s = .1
    elif case == 'flow':
        boxes[1].detection_source = 'optical_flow'
    elif case == 'occluded':
        boxes[1].wiper_contact_occluded = True
    elif case == 'pending':
        reader.stop_heads = [(320., 178.)]
    elif case == 'strong':
        boxes[0].score = .8
    elif case == 'different':
        image[135:197, 406:426] = image[135:197, 406:426][:, ::-1]
    elif case == 'history':
        assert reader.update(image, boxes[:1], .0).raw_state == 'yellow'
    elif case == 'duplicate':
        reader.update(image, [], .15)
    signal = reader.update(image, boxes, .15, 18. if case == 'turned' else 0.)
    assert any(lamp.color == 'yellow' for lamp in signal.lamps)
    assert signal.state != 'green'


@pytest.mark.parametrize('point', [(320, 178), (314, 178), (416, 165), (405, 165)])
@pytest.mark.parametrize('bgr', [(0, 97, 135), (10, 175, 240), (20, 20, 230), (44, 119, 58),
                                 (225, 225, 225)])
def test_lit_point_in_either_print_or_its_margin_vetoes_the_match(point, bgr):
    from ruralav.perception.traffic_light import _repeated_amber_artwork
    image, boxes = _repeated_panels()
    small = TrafficLamp(boxes[0].box, .36, 'yellow', 'arrow_left', True, 23.)
    other = TrafficLamp(boxes[1].box, .6, 'off', 'unknown', True, 0.)
    assert _repeated_amber_artwork(image, small, [small, other])
    image[point[1], point[0]] = bgr
    assert not _repeated_amber_artwork(image, small, [small, other])


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ['match', 'missing', 'cropped', 'hot', 'white', 'green', 'dim', 'strong', 'round'])
def test_print_cropped_at_a_pale_stripe_needs_the_extension_and_a_separate_copy(mirror, case):
    from ruralav.perception.traffic_light import _repeated_amber_artwork
    hsv = np.full((480, 640, 3), (15, 45, 78), np.uint8)
    face = np.full((24, 10, 3), (20, 179, 203), np.uint8)
    face[5, 1:8] = (21, 42, 159)
    face[6:10, 1:7] = (14, 180, 190)
    face[3:9, 7:10] = (14, 140, 65)
    face[14:20, 7:9] = (11, 90, 64)
    hsv[141:165, 275:285] = face
    if case != 'missing':
        hsv[144:168, 335:345] = face
    if case == 'cropped':
        hsv[141:146, 275:285] = 0
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    image[155, 280] = {'hot': (10, 175, 240), 'white': (225, 225, 225), 'green': (44, 119, 58),
                       'dim': (0, 97, 135)}.get(case, image[155, 280])
    box = (275, 146, 285, 165)
    if mirror:
        image, box = image[:, ::-1], (355, 146, 365, 165)
    lamp = TrafficLamp(box, .85 if case == 'strong' else .55, 'yellow',
                       'round' if case == 'round' else 'arrow_up', True, 23.)
    assert _repeated_amber_artwork(image, lamp, [lamp]) == (case == 'match')


@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("radius", [0, 1, 2, 3])
def test_saturated_pixel_is_not_a_lens_but_a_dim_round_aperture_is(scale, radius):
    panel = printed_panel()
    panel[9:17, 4:10] = (36, 82, 116)
    panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = panel.shape[:2]
    cv2.circle(panel, (w//2, h//2), radius*scale, (0, 97, 135), -1)
    assert bool(is_amber_surface(panel, (0, 0, w, h), fallback=True, score=.6)) == (radius == 0)


def bright_graphic(mirror=False):
    """Two broad highlights, dark lettering and a thin diagonal stroke on a warm backing."""
    hsv = np.full((480, 640, 3), (10, 25, 55), np.uint8)
    face = hsv[135:177, 431:449]
    face[:] = (21, 198, 196)
    face[1:7, 1:17] = (22, 160, 229)
    face[15:20, 1:17] = (20, 160, 225)
    face[17, 7] = (20, 160, 250)
    for top in (8, 21, 32):
        face[top:top+5, 13:16] = (15, 80, 69)
    face[[21, 22, 23, 23, 24, 24], [10, 9, 8, 9, 8, 9]] = (21, 220, 195)
    if mirror:
        return cv2.cvtColor(hsv[:, ::-1], cv2.COLOR_HSV2BGR), (191, 135, 209, 177)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (431, 135, 449, 177)


def paired_graphic(mirror=False):
    """A full-height silhouette beside a darker print with a blue cap."""
    hsv = np.full((480, 640, 3), (10, 25, 55), np.uint8)
    face = hsv[145:162, 385:393]
    face[:] = (20, 150, 153)
    face[:, 1:7] = (20, 165, 172)
    face[0] = face[-1] = (20, 150, 145)
    face[1:3, 2:5] = (22, 175, 213)
    face[12:15, 2:5] = (22, 183, 206)
    face[5, 2:7] = (15, 49, 151)
    face[3:7, 5:7] = (17, 126, 95)
    face[8:11, 2:6] = (17, 195, 208)
    hsv[144, 387:390] = (16, 80, 155)
    hsv[147:152, 393:395] = (17, 81, 157)
    hsv[155:159, 383:385] = (19, 90, 165)
    face[7, 3] = (17, 211, 160)
    face[9, 1] = (16, 217, 163)
    face[12:14, 5:7] = (17, 148, 95)
    hsv[145:148, 376:382] = (112, 73, 102)
    hsv[150:158, 377:380] = (17, 149, 141)
    if mirror:
        return cv2.cvtColor(hsv[:, ::-1], cv2.COLOR_HSV2BGR), (247, 145, 255, 162)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (385, 145, 393, 162)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('graphic,score', [(bright_graphic, .51), (paired_graphic, .28)])
@pytest.mark.parametrize('mirror', [False, True])
def test_current_print_has_no_colour_or_stop_vote(path, graphic, score, mirror):
    image, box = graphic(mirror)
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(5):
        signal = reader.update(image, [light(box, score)], i*.15)
        advice = fsm.update(ok_road(), [], i*.15, True, signal, 0., corridor_verified=True)
        assert signal.lamps[0].color == 'off'
        assert signal.raw_state == signal.state == 'none'
        assert advice.state == 'CRUISE'


def review(image, box, paired):
    # Hold the original detector/shape vote fixed to exercise just the
    # additional current-frame review, even if another classifier rejects it.
    lamp = TrafficLamp(box, .28 if paired else .51, 'yellow', 'arrow' if paired else 'unknown',
                       True, 19. if paired else 0.)
    if paired:
        return striped_pair(image, [lamp], 2, isolated=True)
    check_amber_aperture(image, lamp, 2, isolated=True)
    return lamp.color == 'off'


@pytest.mark.parametrize('graphic', [bright_graphic, paired_graphic])
@pytest.mark.parametrize('place', ['centre', 'edge', 'margin'])
@pytest.mark.parametrize('radius,bgr', [
    (0, (0, 97, 135)), (0, (45, 49, 118)), (0, (44, 119, 58)),
    (0, (225, 225, 225)), (0, (8, 190, 248)), (0, (25, 112, 142)),
    (1, (41, 144, 199)), (2, (24, 173, 219)),
])
def test_independent_light_on_or_beside_a_print_vetoes_review(graphic, place, radius, bgr):
    image, box = graphic()
    x, y, u, v = box
    paired = graphic is paired_graphic
    assert review(image, box, paired)
    col = {'centre': (x+u)//2, 'edge': u-1, 'margin': x-1}[place]
    cv2.circle(image, (col, (y+v)//2), radius, bgr, -1)
    assert not review(image, box, paired)


@pytest.mark.parametrize('case', ['no_cap', 'red', 'green', 'dim', 'white', 'compact', 'padding'])
def test_separate_current_print_cannot_be_inferred_through_a_light(case):
    image, box = paired_graphic()
    if case == 'no_cap':
        image[145:148, 376:382] = 55
    elif case == 'compact':
        image[153:156, 387:391] = (45, 136, 208)
    elif case == 'padding':
        image[144, 387:390] = (70, 132, 155)
    else:
        image[154, 378] = dict(red=(45, 49, 118), green=(44, 119, 58), dim=(0, 97, 135),
                               white=(228, 228, 228))[case]
    assert not review(image, box, True)


@pytest.mark.parametrize('graphic,score', [(bright_graphic, .51), (paired_graphic, .28)])
@pytest.mark.parametrize('fault', ['flow', 'age', 'wiper', 'contact', 'duplicate', 'gap',
                                   'second', 'held', 'strong', 'earlier_vote'])
def test_ambiguous_fallback_keeps_its_restrictive_vote(graphic, score, fault):
    image, box = graphic()
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    lamp = light(box, .7 if fault == 'strong' else score)
    objects = [lamp]
    now = .15
    if fault == 'flow':
        lamp.detection_source = 'flow'
    elif fault == 'age':
        lamp.observation_age_s = .02
    elif fault == 'wiper':
        lamp.wiper_overlap = .2
    elif fault == 'contact':
        lamp.wiper_contact_occluded = True
    elif fault in ('duplicate', 'gap'):
        reader.update(image, [], 0.)
        now = 0. if fault == 'duplicate' else .7
    elif fault == 'second':
        objects.append(light(box, .15))
    elif fault == 'held':
        reader.stop_heads = [(box[0]+3., box[1]+5.)]
    elif fault == 'earlier_vote':
        reader.update(image, [light(box, .7)], 0.)
    signal = reader.update(image, objects, now)
    assert signal.lamps[0].color == 'yellow'
    assert signal.state != 'green' and signal.green_pair_frames == 0


@pytest.mark.parametrize('graphic,score', [(bright_graphic, .51), (paired_graphic, .28)])
def test_print_cannot_clear_an_established_stop(graphic, score):
    cfg = profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    red = np.full((480, 640, 3), 45, np.uint8)
    cv2.circle(red, (335, 132), 8, (0, 0, 245), -1)
    for i in range(5):
        signal = reader.update(red, [light((325, 122, 345, 182), .82)], i*.15)
        advice = fsm.update(ok_road(), [], i*.15, True, signal, 0., corridor_verified=True)
    assert signal.state == 'red' and advice.state == 'WAIT'
    image, box = graphic()
    for i in range(5, 13):
        signal = reader.update(image, [light(box, score)], i*.15)
        advice = fsm.update(ok_road(), [], i*.15, True, signal, 0., corridor_verified=True)
        assert signal.lamps[0].color == 'yellow' and signal.state != 'green'
        assert advice.state == 'WAIT'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['matching', 'reverse', 'misaligned', 'stale', 'flow', 'occluded',
                                  'extra', 'dim', 'white', 'red', 'green', 'bottom', 'cap', 'missing'])
def test_low_score_neighbour_must_match_the_complete_second_print(mirror, case):
    image, box = paired_graphic(mirror)
    # One row of subpixel drift distinguishes the detected and predicted
    # footprints. Both must be clear even in their non-overlapping margins.
    x = 258 if mirror else 376
    neighbour = light((x, 146, x+6, 161), .13)
    objects = [light(box, .28), neighbour]
    if case == 'reverse':
        objects.reverse()
    elif case == 'misaligned':
        neighbour.box = (x, 147, x+6, 162)
    elif case == 'stale':
        neighbour.observation_age_s = .2
    elif case == 'flow':
        neighbour.detection_source = 'flow'
    elif case == 'occluded':
        neighbour.wiper_contact_occluded = True
    elif case == 'extra':
        objects.append(light((310, 113, 316, 126), .15))
    elif case == 'missing':
        image[145:161, x:x+6] = 50
    elif case in ('bottom', 'cap'):
        image[160 if case == 'bottom' else 145, x+2] = (0, 97, 135)
    elif case != 'matching':
        image[152, x+2] = dict(red=(45, 49, 118), green=(44, 119, 58),
                               dim=(0, 97, 135), white=(230, 230, 230))[case]
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    signal = reader.update(image, objects, .1)
    assert signal.raw_state == ('none' if case in ('matching', 'reverse') else 'yellow')
    assert signal.state != 'green' and signal.green_pair_frames == 0


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['full', 'no_header', 'short', 'arrow', 'only_one', 'weak_red', 'white',
                                  'green', 'dark', 'neighbour', 'margin', 'extra', 'flow', 'old', 'conflict',
                                  'neighbour_dim', 'neighbour_white', 'neighbour_edge', 'neighbour_margin',
                                  'neighbour_spot', 'pending', 'history', 'digits', 'duplicate'])
def test_only_full_height_colour_on_the_dark_panel_is_reviewed(monkeypatch, mirror, case):
    from ruralav.perception import traffic_light

    image, box = paired_graphic(mirror)
    image[153:156, box[0]+2:box[0]+6] = (55, 135, 186)
    x = 258 if mirror else 376
    side = light((x, 145, x+6, 160), .24)
    big = light(box, .4)
    boxes = [big, side]
    if case == 'no_header':
        image[145:148, x:x+6] = 60
    elif case == 'only_one':
        boxes = [side]
    elif case == 'extra':
        boxes.append(light((310, 98, 316, 115), .12))
    elif case == 'old':
        side.observation_age_s = .1
    elif case == 'flow':
        big.detection_source = 'flow'
    elif case == 'neighbour':
        image[153, box[0]+3] = (20, 245, 76)
    elif case == 'neighbour_dim':
        image[153, box[0]+4] = (0, 70, 108)
    elif case == 'neighbour_white':
        image[147, box[0]+4] = 225
    elif case == 'neighbour_edge':
        image[152, box[0]] = (45, 49, 118)
    elif case == 'neighbour_margin':
        image[153, box[0]-1] = (8, 190, 248)
    elif case == 'neighbour_spot':
        cv2.circle(image, (box[0]+4, 153), 1, (41, 144, 199), -1)
    elif case == 'margin':
        image[152, x-1] = (0, 97, 135)
    elif case in ('weak_red', 'green', 'white', 'dark'):
        image[152, x+2] = dict(weak_red=(45, 49, 118), green=(44, 119, 58),
                               white=(225, 225, 225), dark=(0, 97, 135))[case]

    def classify(image, bounds, *args):
        if bounds == big.box:
            return ('red', 'round', 4.) if case == 'conflict' else ('off', 'unknown', 0.)
        return 'yellow', 'arrow' if case == 'arrow' else 'unknown', 7. if case == 'short' else 19.

    monkeypatch.setattr(traffic_light, 'classify_lamp', classify)
    reader = TrafficLightRecognizer({}, 640, 480)
    if case == 'pending':
        reader.stop_heads = [(x+3., 152.)]
    elif case == 'duplicate':
        reader.update(image, [], .1)
    elif case in ('digits', 'history'):
        with monkeypatch.context() as m:
            m.setattr(traffic_light, 'classify_lamp',
                      lambda *_: ('yellow', 'digits' if case == 'digits' else 'round', 7.))
            earlier = reader.update(np.full_like(image, 50), [light(box, .78)], 0.)
            assert earlier.raw_state == ('unknown' if case == 'digits' else 'yellow')
    signal = reader.update(image, boxes, .1)
    assert signal.lamps[-1].color == ('off' if case in ('full', 'digits') else 'yellow')
    assert signal.state != 'green' and signal.green_pair_frames == 0
