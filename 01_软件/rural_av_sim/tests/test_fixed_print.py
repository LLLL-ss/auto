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
