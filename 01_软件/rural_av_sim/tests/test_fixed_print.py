"""A change in detector rounding cannot itself confirm an amber surface."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import FixedPrint
from ruralav.types import Obstacle, TrafficLamp


@pytest.mark.parametrize('fault', ['clear', 'one', 'blank', 'stale', 'wrong', 'shift', 'red', 'green',
                                   'white', 'yellow', 'dim', 'border', 'extra', 'late', 'bright', 'new'])
def test_print_requires_repeated_fixed_measurements_and_no_new_aperture(fault):
    hsv = np.full((96, 160, 3), (0, 0, 90), np.uint8)
    hsv[26:47, 98:108] = (20, 136, 184)
    hsv[26:47, 99] = (20, 136, 60)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    detection = Obstacle(None, 'traffic light', .15, (98, 26, 108, 47))
    ref = FixedPrint.observe(image, [detection], .1, 2, None)
    assert ref is not None
    ref = FixedPrint.observe(image, [] if fault == 'one' else [detection], .3, 2, ref)
    assert ref is not None
    middle = image.copy()
    if fault == 'blank':
        middle[:] = 0
    others = [detection] * 3 if fault == 'extra' else []
    ref = FixedPrint.observe(middle, others, .5, 2, ref)
    if fault in ('blank', 'extra'):
        assert ref is None
        return
    assert ref.stamp <= .3
    lamp = TrafficLamp((98, 26, 109, 48), .25, 'yellow', 'arrow', True, 26.)
    if fault == 'wrong':
        lamp = replace(lamp, color='red')
    if fault == 'shift':
        lamp = replace(lamp, box=(99, 26, 109, 48))
    if fault == 'bright':
        lamp = replace(lamp, score=.8)
    if fault == 'border':
        image[34, 110] = (60, 60, 220)
    if fault == 'new':
        image[33, 108] = (0, 35, 130)
    colors = {'red': (0, 0, 210), 'green': (20, 225, 25), 'white': (245, 245, 245),
              'yellow': (15, 205, 225), 'dim': (5, 100, 130)}
    if fault in colors:
        image[37, 103] = colors[fault]
    now = {'late': 2.5, 'stale': .3}.get(fault, .7)
    assert bool(ref.matches(image, lamp, now, 2)) == (fault == 'clear')


@pytest.mark.parametrize('fault', ['clear', 'shift', 'lens', 'white', 'green', 'dim', 'edge',
                                   'weak', 'strong', 'third', 'anchor', 'blank', 'missing', 'late',
                                   'anchor_red', 'anchor_green', 'anchor_white', 'anchor_dim',
                                   'unknown', 'motion', 'repeat', 'first', 'no_history', 'partial'])
def test_paired_review_remeasures_the_original_vote_and_both_faces(fault):
    from ruralav.perception.lamp_surface import PairedPrintReview

    hsv = np.full((96, 160, 3), (0, 0, 90), np.uint8)
    hsv[26:47, 98:108] = (20, 136, 184)
    hsv[26:47, 99] = (20, 136, 60)
    hsv[26:44, 86:94] = (20, 124, 128)
    hsv[26:28, 86:94] = (123, 76, 106)
    hsv[29:31, 87:92] = (19, 114, 69)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lamp = TrafficLamp((86, 26, 94, 44), .23, 'yellow', 'unknown', True, 15.)
    anchor = TrafficLamp((98, 26, 108, 47), .25, 'off', 'unknown', True, 0., surface_verified=True)
    previous = replace(anchor, surface_verified=fault != 'unknown')
    if fault == 'motion':
        previous.box = (95, 26, 105, 47)
    if fault == 'partial':
        lamp.size_px = 5.
    prior = [] if fault == 'no_history' else [previous]
    panel = PairedPrintReview.capture_pair(image, [anchor, lamp], prior, .5, 2)
    if fault in ('no_history', 'unknown', 'motion', 'partial'):
        assert panel is None
        return
    assert panel is not None
    detection = Obstacle(None, 'traffic light', .13, lamp.box)
    if fault == 'first':
        assert panel.check(image, [], [], 2) is None
        return
    assert panel.check(image, [], [detection], 2)
    if fault == 'shift':
        detection.box = (89, 26, 97, 44)
    if fault in ('weak', 'strong'):
        detection.score = .03 if fault == 'weak' else .42
    if fault == 'anchor':
        image[26:47, 98:108] = 100
    spots = {'anchor_red': (0, 0, 122), 'anchor_green': (10, 141, 0),
             'anchor_white': (235,)*3, 'anchor_dim': (0, 88, 142)}
    if fault in spots:
        image[35, 102] = spots[fault]
        assert PairedPrintReview.capture_pair(image, [anchor, lamp], prior, .5, 2) is None
    if fault == 'blank':
        image[:] = 0
    if fault == 'edge':
        image[36, 95] = (5, 55, 220)
    colors = {'lens': (0, 0, 220), 'green': (0, 230, 10), 'dim': (5, 115, 130), 'white': (245,)*3}
    if fault in colors:
        image[35, 91] = colors[fault]
    if fault == 'missing':
        image[26:44, 86:94] = 100
    assert panel.check(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), [], [], 2)
    assert panel.check(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), [], [], 2)
    boxes = [] if fault == 'late' else [detection] * (2 if fault == 'third' else 1)
    result = panel.check(image, [lamp] if fault == 'repeat' else [], boxes, 2)
    assert bool(result) == (fault == 'clear')
