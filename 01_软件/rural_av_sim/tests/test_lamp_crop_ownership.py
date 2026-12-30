"""Keep the detector footprint separate from the HSV margin and nearby lights."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import (adjacent_prints, possible_lens, unlit_capped_print,
                                               weak_facade_neighbour)
from ruralav.types import Obstacle, TrafficLamp


@pytest.mark.parametrize('fault', ['none', 'reverse', 'same_level', 'missing', 'clipped', 'extra', 'strong',
                                   'lit', 'red', 'green', 'white', 'corner', 'edge', 'dim', 'saturated',
                                   'round', 'partial', 'uniform', 'texture', 'peer_lens'])
def test_repeated_caption_needs_independent_unlit_pixels_on_both_faces(fault):
    from ruralav.perception.lamp_surface import paired_caption

    hsv = np.full((80, 180, 3), (0, 0, 90), np.uint8)
    face = hsv[24:42, 38:49]
    face[:] = (20, 125, 156)
    face[4:6, 3:8] = face[10:12, 3:8] = (15, 110, 70)
    face[7:9, 2:9] = (15, 15, 150)
    peer = hsv[24:54, 20:32]
    peer[:] = (11, 160, 148)
    start = 3 if fault == 'same_level' else 14
    peer[start:start+9, 2:11] = face[3:12, 1:10]
    # An extended wall ends in a single pixel in the padded colour crop.
    hsv[21:23, 50:53] = (0, 0, 222)
    if fault == 'corner':
        hsv[21, 50:53] = hsv[22, 51:53] = (0, 0, 95)
    if fault == 'edge':
        hsv[29, 36] = (0, 0, 224)
    if fault == 'peer_lens':
        peer[7, 6] = (28, 230, 208)
    if fault == 'texture':
        peer[:, :, 1] = 145
    if fault == 'uniform':
        peer[:] = (18, 115, 159)
    pixel = dict(red=(0, 155, 175), green=(53, 155, 153), white=(0, 0, 248),
                 dim=(22, 160, 182), saturated=(29, 242, 143))
    if fault in pixel:
        face[13, 5] = pixel[fault]
    signal = TrafficLamp((38, 24, 49, 42), .4 if fault == 'strong' else .23, 'yellow',
                         'round' if fault == 'round' else 'arrow', True, 18. if fault == 'partial' else 22.)
    other = TrafficLamp((20, 24, 32, 54), .43, 'green' if fault == 'lit' else 'off', 'unknown', True, 0.)
    lamps = [signal, other]
    if fault == 'reverse':
        lamps.reverse()
    if fault == 'extra':
        lamps.append(other)
    if fault == 'missing':
        lamps.pop()
    if fault == 'clipped':
        hsv = hsv[:, :51]
    assert paired_caption(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), signal, lamps, 2) == (fault in ('none', 'reverse'))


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


def _edge_print():
    hsv = np.full((96, 160, 3), (0, 0, 90), np.uint8)
    hsv[26:47, 98:108] = (20, 136, 184)
    hsv[26:47, 99] = (20, 136, 60)
    hsv[28:37, 98] = (18, 245, 130)
    lamp = TrafficLamp((98, 26, 108, 47), .25, 'yellow', 'arrow', True, 25.)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp


@pytest.mark.parametrize('fault', ['none', 'green', 'red', 'amber', 'white', 'dim', 'margin', 'missing',
                                   'duplicate', 'occluded', 'shifted', 'strong', 'new_colour'])
def test_fixed_edge_pigment_never_masks_new_light_or_missing_crop(fault):
    from ruralav.perception.lamp_surface import AmberPanel
    frame, lamp = _edge_print()
    panel = AmberPanel.capture(frame, lamp, 1., 2)
    assert panel is not None
    off = replace(lamp, color='off', surface_verified=True, shape='unknown', size_px=0.)
    assert panel.check(frame, [off], [off], 2)
    pixels = {'green': (30, 235, 50), 'red': (30, 30, 220), 'amber': (5, 150, 219),
              'white': (230, 230, 230), 'dim': (7, 97, 126), 'occluded': (45, 45, 45)}
    if fault in pixels:
        frame[37, 103] = pixels[fault]
    if fault == 'margin':
        frame[34, 109] = (10, 15, 220)
    if fault == 'strong':
        off = replace(off, score=.76)
    if fault == 'shifted':
        off = replace(off, box=(99, 26, 109, 47))
    if fault == 'new_colour':
        off = replace(off, color='red')
    detections = [off] * {'missing': 0, 'duplicate': 2}.get(fault, 1)
    assert bool(panel.check(frame, [off], detections, 2)) == (fault == 'none')


def test_weak_unlit_match_cannot_renew_reference_or_suppress_another_colour():
    from ruralav.perception.lamp_surface import PrintReference
    frame, lamp = _edge_print()
    off = replace(lamp, color='off', surface_verified=True)
    ref = PrintReference.refresh_unlit(frame, off, .5, 2, None)
    assert ref is not None and ref.verified
    assert PrintReference.refresh_unlit(frame, replace(off, surface_verified=False), 1., 2, ref) is ref
    assert ref.matches(frame, lamp, 1.1, 2, None)
    assert not ref.matches(frame, lamp, 1.3, 2, None)
    for colour in ('red', 'green'):
        assert not ref.matches(frame, replace(lamp, color=colour), 1.1, 2, None)
    frame[34, 106] = (0, 130, 230)
    assert not ref.matches(frame, lamp, 1.1, 2, None)


@pytest.mark.parametrize('fault', ['none', 'green', 'red', 'yellow', 'white', 'dim_peak',
                                   'duplicate', 'not_verified', 'lit_peer', 'outside', 'strong'])
@pytest.mark.parametrize('shape', ['digits', 'unknown'])
def test_both_vertical_prints_must_be_current_and_unlit(fault, shape):
    from ruralav.perception.lamp_surface import paired_surface_vote
    hsv = np.full((74, 90, 3), (0, 0, 95), np.uint8)
    hsv[18:36, 21:25] = (8, 118, 178)
    hsv[18:36, 25:29] = (20, 123, 181)
    hsv[18:36, 32:40] = (20, 123, 160)
    first = TrafficLamp((21, 18, 29, 36), .28, 'red', 'digits', True, 21.)
    if shape == 'unknown':
        first = replace(first, box=(21, 16, 29, 36), score=.22, shape=shape, size_px=24.)
        hsv[16:18, 21:29] = hsv[18:20, 21:29]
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
    # A full-height but unresolved red silhouette must survive even if
    # the other detector sees an unlit print and its pixels are stable.
    verified = paired_surface_vote(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), first, lamps, 2)
    assert bool(verified) == (fault == 'none' and shape == 'digits')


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
