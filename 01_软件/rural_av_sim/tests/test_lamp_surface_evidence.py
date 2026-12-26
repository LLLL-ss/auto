"""Discard printed colours without suppressing a real stop indication."""
import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light, ok_road


def surface(kind, core):
    img = np.full((480, 640, 3), 70, np.uint8)
    if kind == 'banner':
        face = img[160:202, 310:325]
        face[:, :6] = (88, 116, 200)
        face[:, 6:10] = 178
        face[:, 10:] = (97, 168, 205)
        face[14:16, 6:9] = (188, 210, 223)
        # An isolated saturated sample on a printed stripe, outside the aperture.
        face[18, -2] = (32, 110, 195)
        score = .62
    else:
        face = img[174:193, 210:218]
        face[2:-2, 2:7] = (51, 107, 149)
        face[2:5, 2:7] = (29, 63, 90)
        face[2:8, 5:7] = (65, 70, 109)
        face[:3, :2] = face[-4:, :2] = 220
        score = .23
    h, w = face.shape[:2]
    if core:
        cv2.circle(face, (w//2, h//2), 1, core, -1)
    x, y = (310, 160) if kind == 'banner' else (210, 174)
    return img, light((x, y, x+w, y+h), score)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('kind', ['banner', 'stripe'])
@pytest.mark.parametrize('core', [None, (0, 97, 135), (10, 180, 225), (255, 255, 255)])
def test_amber_surface_and_local_aperture_have_different_start_decisions(path, kind, core):
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    image, box = surface(kind, core)
    for i in range(6):
        signal = reader.update(image, [box], .15*i)
        advice = fsm.update(ok_road(), [], .15*i, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == ('yellow' if core else 'none')
        assert advice.state == ('WAIT' if core else 'CRUISE')
    assert signal.state == ('yellow' if core else 'none')


@pytest.mark.parametrize('mirror', [True, False])
@pytest.mark.parametrize('core', [None, (0, 97, 135), (7, 177, 247), (225, 225, 225)])
@pytest.mark.parametrize('extra_row', [True, False])
def test_tiny_continuous_vertical_paint_must_not_hide_a_middle_lens(mirror, core, extra_row):
    # A thin casing can fill the entire height of a small box. Its upper and
    # lower ends are as bright as the middle. A single new lens must veto it.
    from ruralav.perception.lamp_surface import is_amber_surface
    image = np.full((480, 640, 3), 185, np.uint8)
    face = image[180:193, 280:285]
    face[:, 1:4] = (72, 171, 212)
    face[4:8, 1:4] = (65, 135, 181)
    face[::3, 3] = 42
    face[7, 3] = (88, 163, 218)
    if extra_row:
        face[0] = 45
        face[7, 3] = (88, 163, 220)
    if core:
        face[6, 2] = core
    if mirror:
        face[:] = face[:, ::-1].copy()
    box = (280, 180, 285, 193)
    assert bool(is_amber_surface(image, box, fallback=False, score=.32)) == (core is None)
    if not core:
        reader = TrafficLightRecognizer(profile(None), 640, 480)
        for i in range(6):
            signal = reader.update(image, [light(box, .32)], .15*i)
            assert signal.state == signal.raw_state == 'none'


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('patch, fallback, score, printed', [
    ((20, 74, 176), True, .46, True),    # similar hue and luminance as the surrounding ink
    ((20, 74, 176), False, .46, False),  # independently resolved shape or diameter
    ((20, 74, 176), True, .85, False),
    ((0, 97, 135), True, .46, False),    # amber despite low luminance
    ((0, 0, 178), True, .46, False),     # separate red core
    ((25, 94, 222), True, .46, False),   # local intensity peak
])
def test_saturated_flecks_on_a_mixed_print(mirror, patch, fallback, score, printed):
    from ruralav.perception.lamp_surface import is_amber_surface
    image, box = surface('banner', None)
    face = image[160:202, 310:325]
    face[:, :6] = (88, 118, 186)
    face[20, 4:6] = face[21, 5] = patch
    if mirror:
        face[:] = face[:, ::-1].copy()
    assert bool(is_amber_surface(image, box.box, fallback=fallback, score=score)) == printed


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('core', [None, (0, 97, 135), (12, 185, 235), (255, 255, 255)])
def test_texture_does_not_latch_a_stop_or_mask_a_second_lens(path, core):
    image, box = surface('banner', core)
    face = image[160:202, 310:325]
    face[:, :6] = (88, 118, 186)
    face[20, 4:6] = face[21, 5] = (20, 74, 176)
    cfg = profile(path)
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(6):
        signal = reader.update(image, [box], .15*i)
        advice = fsm.update(ok_road(), [], .15*i, True, signal, 0., corridor_verified=True)
        assert signal.raw_state == ('yellow' if core else 'none')
        assert advice.state == ('WAIT' if core else 'CRUISE')


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("defect", ["clear", "white", "dim", "amber", "red", "strong", "partial"])
def test_padding_around_a_dark_opening_cannot_supply_a_lamp(mirror, defect):
    from ruralav.perception.lamp_surface import is_amber_surface

    image = np.full((240, 320, 3), (24, 140, 210), np.uint8)
    patch = image[70:86, 145:152]
    patch[:] = (12, 14, 18)
    patch[6:9, 2] = (128, 146, 164)
    patch[4:9, 5:] = (91, 103, 120)
    patch[10, 5] = (170, 204, 220)
    patch[-1, 3:] = (118, 130, 155)
    if defect in ("white", "dim", "amber", "red"):
        patch[7, 3] = {"white": (235,)*3, "dim": (0, 97, 135),
                       "amber": (4, 171, 250), "red": (12, 28, 175)}[defect]
    if mirror:
        patch[:] = patch[:, ::-1].copy()
    box = (145, 70, 152, 86) if defect != "partial" else (145, 70, 147, 86)
    answer = is_amber_surface(image, box, fallback=False, score=.64 if defect == 'strong' else .22)
    assert bool(answer) == (defect == "clear")
