"""Amber pigment and pale street lights must not latch a stationary car."""
import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import profile
from test_traffic_light import light, ok_road


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["arm", "no_support", "horizontal", "gap", "thick", "strong", "round",
                                  "center", "red", "amber", "green", "white", "edge", "second"])
def test_pale_reflector_requires_a_separate_sloping_support(mirror, case):
    from ruralav.perception.lamp_surface import pale_overhead_reflector
    from ruralav.types import TrafficLamp

    image = np.full((480, 640, 3), (140, 122, 110), np.uint8)
    image[40:52, 255:281] = 12
    start = 265 if case == "center" else 261
    image[45:50, start:start+7] = (144, 173, 186)
    image[45, start+3] = (208, 230, 238)
    if case != "no_support":
        for i in range(12):
            if i == 6 and case == "gap":
                continue
            row = 48 if case == "horizontal" else 48+i//3
            image[row:row+(5 if case == "thick" else 1), 281+i] = 26
    if case in ("red", "amber", "green", "white"):
        image[46, 268] = dict(red=(22, 51, 143), amber=(16, 129, 194), green=(50, 178, 94),
                              white=(250, 250, 250))[case]
    elif case == "edge":
        image[43, 254] = (6, 97, 153)
    elif case == "second":
        image[46:48, 275:277] = 185
    if mirror:
        image = image[:, ::-1].copy()
    x = 359 if mirror else 255
    lamp = TrafficLamp((x, 40, x+26, 52), .72 if case == "strong" else .24, "yellow",
                       "round" if case == "round" else "unknown", True, 6.)
    assert pale_overhead_reflector(image, lamp) == (case == "arm")


def fixture(kind):
    image = np.full((480, 640, 3), 104, np.uint8)
    if kind == 'street':
        patch = np.full((13, 31, 3), 18, np.uint8)
        patch[5:11, 7:15] = (144, 173, 186)
        patch[7:11, 8:10] = (136, 175, 183)
        patch[11:, 19:22] = (61, 124, 122)
    elif kind == 'back':
        patch = np.full((9, 4, 3), 90, np.uint8)
        patch[1:8, 1:3] = (1, 125, 157)
        patch[1:8, 3] = (75, 115, 139)
        patch[2, 1:3] = 90
        patch[8] = 40
    elif kind == 'edge':
        patch = np.full((7, 3, 3), 110, np.uint8)
        patch[:4, 0] = (49, 114, 142)
        patch[:4, 1] = (1, 121, 151)
        patch[4:, :2] = 20
    else:
        patch = np.full((7, 3, 3), 20, np.uint8)
        patch[:, 1] = (54, 114, 149)
        patch[[3, 5], 1] = 105
        patch[[4, 6], 0] = (0, 117, 151)
        patch[5, 0] = (180, 252, 216)
    h, w = patch.shape[:2]
    image[180:180+h, 302:302+w] = patch
    return image, light((302, 180, 302+w, 180+h), .31)


@pytest.mark.parametrize('kind', ['street', 'back', 'edge', 'rim'])
@pytest.mark.parametrize('mirror', [False, True])
def test_non_luminous_amber_does_not_create_a_permanent_wait(kind, mirror):
    cfg = profile(None)
    lights, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image, obj = fixture(kind)
    if kind == 'street':
        obj.score = .58
    if mirror:
        image = image[:, ::-1].copy()
        x, y, right, bottom = obj.box
        obj.box = (640-right, y, 640-x, bottom)
    for i in range(7):
        signal = lights.update(image, [obj], .17*i)
        assert signal.state == signal.raw_state == 'none'
        assert fsm.update(ok_road(), [], .17*i, True, signal, 0., corridor_verified=True).state == 'CRUISE'


@pytest.mark.parametrize('kind', ['street', 'back', 'edge', 'rim'])
@pytest.mark.parametrize('bgr', [(10, 180, 225), (0, 97, 135), (225, 225, 225)])
def test_a_middle_lens_on_the_same_housing_still_vetoes_start(kind, bgr):
    image, obj = fixture(kind)
    x, y, right, bottom = map(int, obj.box)
    center = ((x+right)//2, (y+bottom)//2)
    if kind == 'street':
        cv2.circle(image, center, 2, bgr, -1)
    elif bgr == (225, 225, 225):
        # One saturated pixel inside the coloured aperture.
        image[center[1], center[0]] = bgr
    else:
        image[center[1]-1:center[1]+1, center[0]-1:center[0]+1] = bgr
    signal = TrafficLightRecognizer(profile(None), 640, 480).update(image, [obj], 0.)
    assert signal.raw_state == 'yellow'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('bgr', [(0, 97, 135), (7, 115, 150), (5, 139, 170), (10, 180, 225)])
def test_isolated_central_lens_in_a_warm_rim_is_preserved_at_all_brightness_levels(mirror, bgr):
    image = np.full((480, 640, 3), 93, np.uint8)
    chip = image[185:194, 300:304]
    chip[:] = 15
    chip[:, 0] = (10, 106, 127)
    chip[[0, -1], 1:] = (12, 103, 127)
    chip[3:5, 1:3] = bgr
    if mirror:
        chip[:] = chip[:, ::-1].copy()
    cfg = profile(None)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(6):
        signal = reader.update(image, [light((300, 185, 304, 194), .31)], i*.16)
        assert signal.raw_state == 'yellow'
        assert fsm.update(ok_road(), [], i*.16, True, signal, 0., corridor_verified=True).state == 'WAIT'
    assert signal.state == 'yellow'


@pytest.mark.parametrize('height,width', [(8, 4), (9, 4), (12, 5), (13, 6)])
@pytest.mark.parametrize('case', ['dark_edge', 'bright_edge', 'reflector', 'amber_core', 'white_core'])
def test_two_columns_of_continuous_paint_survive_edge_glare_but_not_a_lens(height, width, case):
    image = np.full((480, 640, 3), 96, np.uint8)
    chip = image[185:185+height, 300:300+width]
    center = height//2
    chip[:height-1, 1:3] = (5, 126, 157)
    chip[1] = 90
    chip[0, 1] = (51, 121, 153)
    chip[center, 0] = {'dark_edge': (32, 72, 105), 'bright_edge': (107, 171, 216),
                       'reflector': (229, 239, 246)}.get(case, (67, 116, 145))
    if case == 'amber_core':
        chip[center, 2] = (28, 183, 222)
    if case == 'white_core':
        chip[center, 2] = 225
    obj = light((300, 185, 300+width, 185+height), .57)
    signal = TrafficLightRecognizer(profile(None), 640, 480).update(image, [obj], 0.)
    assert signal.raw_state == ('yellow' if case.endswith('core') else 'none')


def test_dark_background_above_a_continuous_strip_is_not_an_aperture():
    image = np.full((480, 640, 3), 24, np.uint8)
    image[186:192, 301] = (42, 117, 151)
    image[187:192, 302] = (2, 124, 158)
    obj = light((300, 185, 304, 194), .32)
    assert TrafficLightRecognizer(profile(None), 640, 480).update(image, [obj], 0.).raw_state == 'none'
