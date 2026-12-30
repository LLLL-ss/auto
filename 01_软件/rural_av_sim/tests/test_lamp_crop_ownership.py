"""Keep the detector footprint separate from the HSV margin and nearby lights."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import (adjacent_prints, possible_lens, unlit_capped_print,
                                               weak_facade_neighbour)
from ruralav.types import Obstacle, TrafficLamp


@pytest.mark.parametrize('fault', ['none', 'no_text', 'solid', 'covered', 'red', 'green', 'white',
                                   'amber', 'dim_core', 'small'])
def test_caption_is_not_a_license_to_erase_a_lamp(fault):
    from ruralav.perception.lamp_surface import _printed_caption

    hsv = np.full((48, 22, 3), (20, 167, 166), np.uint8)
    if fault != 'solid':
        hsv[3:10, 5:16] = (0, 0, 71)
    if fault != 'no_text':
        hsv[31:34, 4:18] = (19, 28, 205)
    if fault == 'covered':
        hsv[-15:] = (0, 0, 75)
    if fault == 'small':
        hsv = hsv[::2, ::2]
    colours = dict(red=(0, 212, 214), green=(60, 140, 188), white=(0, 0, 246),
                   amber=(20, 225, 250), dim_core=(21, 220, 202))
    if fault in colours:
        hsv[19, 10] = colours[fault]
    assert _printed_caption(*cv2.split(hsv)) == (fault == 'none')


def capped_pair():
    hsv = np.full((240, 320, 3), (0, 0, 96), np.uint8)
    hsv[95:98, 120:125] = (125, 62, 83)
    hsv[99:107, 121:124] = (22, 122, 144)
    hsv[95:107, 125:129] = (22, 120, 185)
    lamp = TrafficLamp((120, 95, 125, 107), .25, 'yellow', 'unknown', True, 13.)
    other = Obstacle(None, 'traffic light', .16, (125., 95., 129., 107.))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, other


@pytest.mark.parametrize('pixel', [(0, 32, 244), (105, 228, 250), (20, 255, 54), (246,)*3,
                                   (0, 115, 157)])
@pytest.mark.parametrize('x', [122, 125, 127])
def test_amber_neighbour_cannot_hide_a_competing_lens(x, pixel):
    image, lamp, other = capped_pair()
    assert adjacent_prints(image, lamp, 2, [lamp, other])
    image[101, x] = pixel
    assert not adjacent_prints(image, lamp, 2, [lamp, other])


def test_colour_in_the_margin_needs_a_single_matching_current_neighbour():
    image, lamp, other = capped_pair()
    assert not adjacent_prints(image, lamp, 2, [lamp])
    assert not adjacent_prints(image, lamp, 2, [lamp, other, other])
    assert not adjacent_prints(image, replace(lamp, size_px=3.), 2, [other])
    assert not adjacent_prints(image, lamp, 2, [replace(other, score=.8)])
    image[95:98, 120:125] = 90
    assert not adjacent_prints(image, lamp, 2, [other])


@pytest.mark.parametrize('pixel', [(45, 67, 230), (20, 90, 187), (2, 142, 200), (40, 176, 54), (229,)*3])
def test_preserve_an_independent_bright_pixel_even_in_low_score_box(pixel):
    image, lamp, other = capped_pair()
    image[:, 125:] = 90
    assert unlit_capped_print(image, lamp, 2)
    assert not possible_lens(image, other.box, 2)
    image[101, 126] = pixel
    assert possible_lens(image, other.box, 2)
    image[101, 122] = pixel
    assert not unlit_capped_print(image, lamp, 2)


def test_weak_red_print_must_have_both_ends_and_no_light_even_in_margin():
    image = np.full((240, 320, 3), 90, np.uint8)
    box = (100, 90, 105, 98)
    ink = (52, 53, 147)
    image[90:98, 100:105] = image[90:98, 190:195] = ink
    image[88:102, 112:181] = ink
    assert weak_facade_neighbour(image, box, 2, [])
    assert not weak_facade_neighbour(image, box, 2, [TrafficLamp((190, 90, 195, 98), .11)])
    for pos in [(92, 104), (95, 105), (91, 190)]:
        changed = image.copy()
        changed[pos] = (4, 15, 234)
        assert not weak_facade_neighbour(changed, box, 2, [])
    image[:, 190:] = 90
    assert not weak_facade_neighbour(image, box, 2, [])


def test_dark_bordered_print_requires_an_uninterrupted_stroke_and_no_local_source():
    hsv = np.full((80, 80, 3), (0, 0, 85), np.uint8)
    hsv[26:28, 34:39] = (128, 70, 85)
    hsv[30:38, 35:38] = (22, 155, 138)
    lamp = TrafficLamp((34, 26, 39, 39), .23, 'yellow', 'unknown', True, 10.)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert unlit_capped_print(image, lamp, 2)
    for y, x, pixel in [(32, 36, (5, 171, 190)), (31, 33, (33, 60, 210)),
                        (31, 39, (192, 192, 192)), (34, 36, (30, 30, 30))]:
        changed = image.copy()
        changed[y, x] = pixel
        assert not unlit_capped_print(changed, lamp, 2)


def test_dim_outline_requires_darker_edges_on_the_same_scanline():
    hsv = np.full((80, 80, 3), (0, 0, 85), np.uint8)
    hsv[26:28, 34:39] = (128, 70, 85)
    hsv[30:38, 35:38] = (22, 155, 140)
    hsv[34:36, 34] = (20, 115, 102)
    lamp = TrafficLamp((34, 26, 39, 39), .23, 'yellow', 'unknown', True, 10.)
    assert unlit_capped_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2)
    for pixel in [(23, 110, 122), (3, 120, 104), (10, 30, 107)]:
        hsv[35, 34] = pixel
        assert not unlit_capped_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2)


@pytest.mark.parametrize('issue', ['none', 'missing', 'extra', 'shift', 'red', 'white', 'core', 'blank'])
def test_fixed_template_requires_current_detection_and_new_full_surface_pixels(issue):
    from ruralav.perception.lamp_surface import AmberPanel
    hsv = np.full((80, 80, 3), (0, 0, 90), np.uint8)
    hsv[26:47, 34:44] = (20, 136, 184)
    hsv[26:47, 35] = (20, 136, 60)
    hsv[27:32, 37:39] = (20, 136, 160)
    lamp = TrafficLamp((34, 26, 44, 47), .25, 'yellow', 'arrow', True, 25.)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    panel = AmberPanel.capture(image, lamp, .5, 2)
    assert panel is not None
    image[:] = 0
    now = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    detected = [replace(lamp, score=.14)]
    if issue == 'missing':
        detected.clear()
    if issue == 'extra':
        detected *= 2
    if issue == 'shift':
        now = np.roll(now, 2, axis=1)
    if issue == 'red':
        now[34, 38] = (0, 45, 220)
    if issue == 'white':
        now[34, 44] = 255
    if issue == 'core':
        now[34:37, 38:41] = (0, 159, 195)
    if issue == 'blank':
        now[:] = 135
    assert bool(panel.check(now, [], detected, 2)) == (issue == 'none')


@pytest.mark.parametrize('fault', ['none', 'green', 'red', 'yellow', 'white', 'dim_peak',
                                   'duplicate', 'not_verified', 'lit_peer', 'outside', 'strong'])
def test_both_vertical_prints_must_be_current_and_unlit(fault):
    from ruralav.perception.lamp_surface import paired_surface_vote
    hsv = np.full((74, 90, 3), (0, 0, 95), np.uint8)
    hsv[18:36, 21:25] = (8, 118, 178)
    hsv[18:36, 25:29] = (20, 123, 181)
    hsv[18:36, 32:40] = (20, 123, 160)
    first = TrafficLamp((21, 18, 29, 36), .28, 'red', 'digits', True, 21.)
    other = TrafficLamp((32, 18, 40, 36), .25, 'off', 'unknown', True, 0., surface_verified=True)
    if fault == 'not_verified':
        other = replace(other, surface_verified=False)
    if fault == 'lit_peer':
        other = replace(other, color='green')
    if fault == 'strong':
        first = replace(first, score=.8)
    if fault == 'outside':
        other = replace(other, box=(46, 18, 54, 36))
    pixels = dict(green=(65, 177, 155), red=(0, 222, 192), yellow=(22, 160, 240),
                  white=(0, 0, 252), dim_peak=(21, 125, 208))
    if fault in pixels:
        hsv[27, 34] = pixels[fault]
    lamps = [first, other] + ([other] if fault == 'duplicate' else [])
    assert bool(paired_surface_vote(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), first, lamps, 2)) == (fault == 'none')


@pytest.mark.parametrize('fault', ['none', 'green', 'red', 'yellow', 'white', 'core', 'shadow',
                                   'unverified', 'duplicate', 'lit_peer', 'strong'])
def test_margin_must_be_a_continuous_strip_without_lens(fault):
    from ruralav.perception.lamp_surface import margin_amber_strip
    image, lamp, _ = capped_pair()
    image[98, 121:124] = image[99, 121:124]
    peer = TrafficLamp((125, 95, 129, 107), .19, 'off', 'unknown', True, 0., surface_verified=True)
    if fault == 'unverified':
        peer = replace(peer, surface_verified=False)
    if fault == 'lit_peer':
        peer = replace(peer, color='red')
    if fault == 'strong':
        lamp = replace(lamp, score=.43)
    pixels = dict(green=(60, 196, 57), red=(7, 11, 204), yellow=(2, 203, 234), white=(226,)*3,
                  core=(0, 115, 160), shadow=(10,)*3)
    if fault in pixels:
        image[101, 125] = pixels[fault]
    lamps = [lamp, peer] + ([peer] if fault == 'duplicate' else [])
    assert bool(margin_amber_strip(image, lamp, lamps, 2)) == (fault == 'none')
