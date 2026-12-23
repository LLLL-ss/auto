"""Confirm one physical amber head, and keep paint from becoming a range measurement."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle
from test_clipped_queue import dim_pair


def _box(x, y, w, h, score=.3):
    return Obstacle(None, 'traffic light', score, (x, y, x+w, y+h))


def _amber_frame(reader, frame, positions):
    image = np.full((480, 640, 3), 30, np.uint8)
    boxes = []
    for x, y in positions:
        image[y+4:y+7, x+1:x+4] = (10, 180, 245)
        boxes.append(_box(x, y, 5, 11))
    return reader.update(image, boxes, frame*.19, fx=268.)


@pytest.mark.parametrize('positions', [
    [[(298, 215)], [(287, 220), (201, 210)], [(198, 210)], [(177, 212)]],
    [[(295, 212)], [(296, 212)], [(264, 219)], [(183, 206), (293, 210), (196, 209)]],
    [[(302, 190)], [(302, 190)], [(302, 218)], [(302, 218)]],
])
def test_amber_votes_cannot_be_pooled_across_unrelated_heads(positions):
    reader = TrafficLightRecognizer({}, 640, 480)
    signals = [_amber_frame(reader, i, heads) for i, heads in enumerate(positions)]
    assert all(s.raw_state == 'yellow' for s in signals)
    assert all(s.state == 'none' for s in signals)


def test_one_moving_amber_head_still_confirms_amid_other_votes():
    reader = TrafficLightRecognizer({}, 640, 480)
    signals = [_amber_frame(reader, i, [(298-i, 210-i), (180+20*i, 217)]) for i in range(4)]
    assert [s.state for s in signals] == ['none']*3 + ['yellow']
    assert all(s.raw_state == 'yellow' for s in signals)


@pytest.mark.parametrize('width, height, start', [(3, 6, 0), (3, 7, 0), (4, 7, 1)])
@pytest.mark.parametrize('mirror', [True, False])
@pytest.mark.parametrize('lens', [None, (0, 97, 135), (10, 181, 225), (225,)*3])
def test_short_reflected_rim_below_a_pair_must_not_replace_its_range(width, height, start, mirror, lens):
    reader = TrafficLightRecognizer({}, 640, 480)
    anchor = _box(286, 207, 4, 10, .84)
    side = _box(276, 218, width, height, .23)
    for i in range(9):
        image = dim_pair('red' if i < 5 else 'green')
        edge = image[218:218+height, 276:276+width]
        image[216:218, 276:276+width] = (129, 185, 220)
        edge[start:start+3, 0] = (129, 185, 220)
        edge[start:start+3, 1] = (3, 120, 165)
        edge[start+1, 1] = (90, 116, 133)
        edge[start+3:, 0] = 120
        if lens is not None:
            edge[start+3, 1] = lens
        if mirror:
            edge[:] = edge[:, ::-1].copy()
        signal = reader.update(image, [anchor, side], .17*i, fx=268.)
        if i == 4:
            assert signal.state == 'red'
            assert signal.light_distance_m > 30. if lens is None else signal.light_distance_m < 20.
        if i >= 5:
            assert (signal.state == 'green') == (lens is None and i == 8)
