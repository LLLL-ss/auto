"""Shared colour classifier must preserve actual red apertures over trim."""
import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import red_trim_above_box, repeating_facade
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import TrafficLamp
from test_camera_stop_stability import profile
from test_traffic_light import light


def facade(w=14, dim=134, overlap=1):
    x, y = 310, 164
    box = x, y, x + w, y + 3*w
    img = np.full((480, 640, 3), 48, np.uint8)
    for row in range(y+w//3, box[3], w):
        img[row, x-2*w:x+3*w] = (dim-50, dim-44, dim)
    if overlap is not None:
        img[box[3]-overlap:box[3]+4, x:x+w] = (137, 149, 202)
    return img, box


@pytest.mark.parametrize("width", [10, 13, 16, 22])
@pytest.mark.parametrize("overlap", [0, 1, 2])
@pytest.mark.parametrize("dim", [109, 141])
def test_dim_repeated_bands_across_box_and_surroundings(width, overlap, dim):
    img, box = facade(width, dim, overlap)
    assert repeating_facade(img, box, .53)
    assert not repeating_facade(img, box, .88)
    isolated = np.full_like(img, 48)
    x, y, right, bottom = box
    isolated[y:bottom+3, x:right] = img[y:bottom+3, x:right]
    assert not repeating_facade(isolated, box, .28)


@pytest.mark.parametrize("color", [(0, 0, 255), (33, 55, 186), (88, 91, 146), (114, 136, 203)])
@pytest.mark.parametrize("offset", [6, 18, 33])
def test_preserve_real_lenses_over_building(color, offset):
    img, box = facade()
    cv2.circle(img, (317, box[1]+offset), 3, color, -1)
    assert not repeating_facade(img, box, .29)


def test_recognizer_retains_confirmed_red_over_trim():
    img, box = facade()
    cv2.circle(img, (317, box[1]+6), 4, (0, 0, 255), -1)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(6):
        signal = reader.update(img, [light(box, .57)], .1*i)
    assert signal.state == "red"


@pytest.mark.parametrize("case", ["band", "point", "bright", "interior", "off_axis", "dim_red",
                                  "whitened", "resolved", "strong", "lower", "cropped"])
def test_single_dim_trim_must_be_entirely_above_the_original_box(case):
    image = np.full((480, 640, 3), 40, np.uint8)
    image[199, 298:310] = (45, 61, 130)
    lamp = TrafficLamp((300, 200, 308, 220), .25, "red", "unknown", True, 12.)
    if case == "point":
        image[199, 298:301] = 40
    if case == "bright":
        image[199, 304] = (66, 100, 242)
    if case == "interior":
        image[200, 300:308] = image[199, 300:308]
    if case == "off_axis":
        image[204, 298] = (27, 74, 225)
    if case == "dim_red":
        image[201, 304] = (54, 65, 112)
    if case == "whitened":
        image[202, 303] = 225
    if case == "resolved":
        lamp.shape = "round"
    if case == "strong":
        lamp.score = .7
    if case == "lower":
        image[220, 305] = (80, 115, 162)
    if case == "cropped":
        lamp.box = (0, 200, 8, 220)
    assert red_trim_above_box(image, lamp, 2) == (case == "band")


def test_unlit_box_cannot_latch_red_from_trim_or_clear_a_real_red():
    image = np.full((480, 640, 3), 40, np.uint8)
    image[199, 298:310] = (45, 61, 130)
    box = (300, 200, 308, 220)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    signal = reader.update(image, [light(box, .25)], 0.)
    assert signal.raw_state == "none"
    lit = image.copy()
    cv2.circle(lit, (304, 204), 3, (0, 0, 255), -1)
    for i in range(1, 7):
        signal = reader.update(lit, [light(box, .6)], .1*i)
    assert signal.state == 'red'
    assert reader.update(image, [light(box, .25)], .7).state == 'red'


def end_print(mirror=False):
    image = np.full((480, 640, 3), 165, np.uint8)
    image[163:171, 301:308] = (60, 63, 147)
    image[163:171, (301, 307)] = (104, 109, 175)
    image[164:169, 303:306] = (55, 60, 123)
    image[165:168, 304] = (37, 41, 75)
    image[161:176, 320:394] = (70, 72, 170)
    image[164:167, 324:390:5] = 175
    image[162:170, 400:407] = (68, 72, 154)
    if mirror:
        return image[:, ::-1].copy(), (332, 163, 339, 171)
    return image, (301, 163, 308, 171)


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'missing_end', 'no_band', 'bright', 'dim', 'white', 'amber',
                                  'green', 'edge', 'margin', 'blacked', 'strong', 'second', 'overlap',
                                  'flow', 'stale', 'wiper', 'locked', 'holding', 'duplicate', 'conflict'])
def test_red_end_print_needs_the_entire_facade_and_no_other_lamp(mirror, case):
    image, box = end_print(mirror)
    x, y, u, v = box
    lamp = light(box, .6 if case == 'strong' else .22)
    boxes = [lamp]
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    if case == 'missing_end':
        col = 233 if mirror else 400
        image[:, col:col+7] = 165
    elif case == 'no_band':
        col = 246 if mirror else 320
        image[161:176, col:col+74] = 165
    elif case in ('bright', 'dim', 'white', 'green', 'amber'):
        image[y+4, x+3] = dict(bright=(35, 45, 235), dim=(0, 8, 115), white=(220,)*3,
                               green=(20, 154, 38), amber=(0, 97, 135))[case]
    elif case == 'margin':
        image[y+3, u] = (25, 43, 143)
    elif case == 'edge':
        image[y+3, x] = (0, 4, 155)
    elif case == 'blacked':
        image[y:v, x] = 24
    elif case == 'second':
        boxes.append(light((233, 162, 240, 170) if mirror else (400, 162, 407, 170), .15))
    elif case == 'overlap':
        boxes.append(light((x+1, y+1, u-1, v-1), .18))
    elif case == 'conflict':
        image[170:177, 286:294] = (20, 248, 45)
        boxes.append(light((284, 153, 296, 180), .8))
    elif case == 'flow':
        lamp.detection_source = 'flow'
    elif case == 'stale':
        lamp.observation_age_s = .05
    elif case == 'wiper':
        lamp.wiper_overlap = .1
    elif case == 'locked':
        reader.stop_heads = [(x+3., y+2.)]
    elif case == 'holding':
        reader.sim_red_pending = True
    elif case == 'duplicate':
        reader.update(image, [], .2)
    signal = reader.update(image, boxes, .2)
    assert next(l.color for l in signal.lamps if l.box == lamp.box) == ('off' if case == 'print' else 'red')
    assert signal.state != 'green' and signal.green_pair_frames == 0
    if case == 'print':
        assert signal.raw_state == 'none'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'only_copy', 'broken_band', 'dark_lens', 'yellow', 'red', 'green',
                                  'white', 'no_match', 'no_block', 'broken_base', 'overlap', 'strong', 'locked',
                                  'stale', 'flow', 'occluded', 'duplicate', 'gap', 'other_light', 'shifted', 'margin'])
def test_padded_amber_needs_an_independent_continuation_of_both_ink_bands(mirror, case):
    image = np.full((480, 640, 3), 40, np.uint8)
    x, y, u, v = 350, 155, 366, 167
    a = 210
    image[y-2, x-2:u+2] = (120, 153, 170)
    image[y:v-1, x:u:3] = 178
    image[y:y+3, x:u] = 165
    image[y+4:v-2, u-2:u] = (51, 52, 114)
    image[y:v, a:a+16] = image[y:v, x:u]
    if case != 'only_copy':
        image[y+4:v-2, a+16:a+32] = (51, 52, 114)
    if case != 'no_block':
        image[y:y+4, a+24:a+32] = (70, 141, 180)
    if case == 'broken_band':
        image[y+4:v-2, a+18] = 35
    if case == 'broken_base':
        image[v-1, a+18] = 100
    if case == 'shifted':
        image[y+4:v-2, u-2:u] = 88
        image[y:y+5, u-2:u] = (51, 52, 114)
    if case == 'margin':
        image[y+3, u+1] = (81, 111, 82)
    if case == 'no_match':
        image[y:v, a:a+14] = 115
    if case in ('dark_lens', 'yellow', 'red', 'green', 'white'):
        image[y+6, x+6] = dict(dark_lens=(24, 83, 99), yellow=(30, 118, 166), red=(26, 27, 95),
                               green=(32, 133, 31), white=(237,)*3)[case]
    if mirror:
        image = image[:, ::-1].copy()
        x, u, a = 640-u, 640-x, 640-a-32
    box = (x, y, u, v)
    main = light(box, .5 if case == 'strong' else .24)
    other = light((a, y, a+32, v), .25 if case == 'other_light' else .15)
    boxes = [main, other]
    if case == 'overlap':
        boxes.append(light((x+1, y, u, v), .13))
    if case == 'stale':
        main.observation_age_s = .05
    if case == 'flow':
        other.detection_source = 'flow'
    if case == 'occluded':
        other.wiper_overlap = .12
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    if case == 'locked':
        reader.sim_red_pending = True
    if case in ('duplicate', 'gap'):
        reader.update(image, [], .5 if case == 'duplicate' else .05)
    signal = reader.update(image, boxes, .5)
    assert next(l.color for l in signal.lamps if l.box == main.box) == ('off' if case == 'print' else 'yellow')
    assert signal.state != 'green' and signal.green_pair_frames == 0


@pytest.mark.parametrize('color', [(0, 155, 190), (0, 104, 130)])
def test_matching_horizontal_signals_over_a_warm_band_still_stop(color):
    image = np.full((480, 640, 3), 40, np.uint8)
    boxes = []
    for x in (245, 365):
        image[158, x-2:x+18] = (120, 153, 170)
        cv2.circle(image, (x+8, 166), 3, color, -1)
        boxes.append(light((x, 160, x+16, 172), .25))
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(6):
        signal = reader.update(image, boxes, .1*i)
    assert signal.raw_state == signal.state == 'yellow'
