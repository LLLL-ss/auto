"""End-to-end votes for an independently detected pair against a bright casing."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle


def exposure(phase, offset=0):
    frame = np.full((480, 640, 3), 90, np.uint8)
    paint = (25, 170, 202)
    boxes = []
    for x in (294+offset, 324+offset):
        frame[185:194, x-1:x+2] = paint
        frame[[186, 188, 189, 191, 192], x] = 30
        if phase == 'red':
            frame[186, x] = (95, 120, 251)
        elif phase == 'green':
            frame[191, x] = (153, 255, 190)
        else:
            frame[188, x] = (122, 240, 255)
        boxes.append(Obstacle(None, 'traffic light', .63, (x-2., 185., x+2., 194.)))
    frame[183:196, 404:406] = paint
    boxes.append(Obstacle(None, 'traffic light', .31, (403., 185., 407., 194.)))
    return frame, boxes


def stopped_reader(offset=0):
    reader = TrafficLightRecognizer({}, 640, 480)
    for i in range(4):
        signal = reader.update(*exposure('red', offset), i*.22)
        assert (reader._signal_reference is not None) == (i == 3)
    assert signal.state == 'red'
    return reader


@pytest.mark.parametrize('offset', [-11, 0, 8])
def test_current_pair_votes_and_restrictive_change(offset):
    reader = stopped_reader(offset)
    for i in range(4, 11):
        signal = reader.update(*exposure('green', offset), i*.22)
        assert (signal.state == 'green') == (i >= 7)
        assert signal.green_pair_frames == (4 if i >= 7 else 0)
    signal = reader.update(*exposure('yellow', offset), 11*.22)
    assert signal.raw_state == 'yellow' and signal.green_pair_frames == 0
    assert reader._signal_reference is None


@pytest.mark.parametrize('case', ['missing', 'blank', 'occluded', 'stale', 'propagated', 'red', 'middle',
                                  'unlit', 'other_red', 'other_amber', 'duplicate', 'turn'])
def test_spatial_search_cannot_replace_current_evidence(case):
    reader = stopped_reader()
    for i in range(4, 19):
        image, boxes = exposure('green')
        if case == 'missing':
            boxes.pop(0)
        elif case == 'blank':
            boxes.clear()
        elif case == 'occluded':
            boxes[0].wiper_overlap = .1
        elif case == 'stale':
            boxes[1].observation_age_s = .15
        elif case == 'propagated':
            boxes[1].detection_source = 'flow'
        elif case == 'red':
            image[186, 294] = (10, 33, 245)
        elif case == 'middle':
            image[188, 324] = (154, 245, 251)
        elif case == 'unlit':
            image[191, 324] = 30
        elif case == 'other_red':
            image[187, 404] = (30, 75, 254)
        elif case == 'other_amber':
            image[187, 406] = (128, 232, 246)
        t = .66 if case == 'duplicate' else i*.22
        signal = reader.update(image, boxes, t, 18. if case == 'turn' else 0.)
        assert signal.state != 'green' and not signal.green_pair_frames


def test_interrupted_vote_starts_over_and_reset_discards_reference():
    reader = stopped_reader()
    for i in range(4, 7):
        reader.update(*exposure('green'), i*.15+.2)
    image, boxes = exposure('green')
    bad = reader.update(image, boxes[:1], 1.25)
    assert not bad.green_pair_frames
    for i in range(4):
        signal = reader.update(image.copy(), boxes, 1.4+.15*i)
        assert (signal.state == 'green') == (i == 3)
    reader.reset()
    assert reader._signal_reference is None
