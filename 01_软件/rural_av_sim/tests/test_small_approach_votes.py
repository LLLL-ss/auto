"""Small low-confidence detections must grow and match on distinct RGB frames."""
import cv2
import numpy as np
import pytest

from ruralav.types import Obstacle
from test_hazard_detector import _detector


BOXES = [(276, 303, 289, 309), (279, 311, 294, 317), (282, 320, 300, 328),
         (287, 333, 309, 343), (296, 358, 324, 373), (307, 388, 341, 413)]
PATCH = np.full((6, 13), 95, np.uint8)
PATCH[1:4, 4:10] = 225
PATCH[2:5, 7:12] = 222


def observe(detector, i, fault=None):
    stamp = (0., .19, .39, .57, .83, 1.04)[i]
    image = np.full((480, 640, 3), 95, np.uint8)
    x, y, u, v = BOXES[0 if fault == 'stationary' else i]
    if fault == 'high':
        y, v = y-192, v-192
    patch = PATCH
    others, mask = [], None
    if i == 1:
        if fault == 'duplicate':
            stamp = 0.
        if fault == 'miss':
            detector.model.rows = []
            return detector.detect(image, stamp)
        if fault == 'masked':
            mask = np.ones((480, 640), np.uint8)
        if fault == 'inside':
            others = [Obstacle(4, 'car', .8, (200., 172., 402., 354.))]
        if fault == 'change':
            patch = 255-PATCH
        if fault == 'flat':
            patch = np.full_like(PATCH, 95)
    if i == 2:
        if fault == 'expired':
            stamp = .59
        if fault == 'jump':
            x, u = x+15, u+15
        if fault == 'reverse':
            y, v = y-18, v-18
    score = (.21, .13, .18, .39, .71, .40)[i]
    kind = 2 if i >= 3 else int(i == 2 and fault == 'class')
    image[y:v, x:u] = cv2.resize(patch, (u-x, v-y))[:, :, None]
    detector.model.rows = [[x, y, u, v, score, kind]]
    if fault == 'ambiguous' and i == 1:
        image[y-6:y, x:u] = cv2.resize(patch, (u-x, 6))[:, :, None]
        detector.model.rows.append([x, y-6, u, y, .14, kind])
    return detector.detect(image, stamp, others, mask)


def test_downward_growth_confirms_the_current_box_and_keeps_the_measured_score():
    detector = _detector()
    assert not observe(detector, 0)
    assert not observe(detector, 1)
    measured = [observe(detector, i)[0] for i in range(2, len(BOXES))]
    assert measured[0].cls == 'rock' and measured[0].score == pytest.approx(.18)
    assert measured[1].cls == 'object'
    assert len({item.track_id for item in measured}) == 1
    assert [item.box for item in measured] == BOXES[2:]
    assert all(item.observation_age_s == 0. for item in measured)


@pytest.mark.parametrize('fault', ['stationary', 'high', 'duplicate', 'miss', 'masked', 'inside',
                                   'change', 'flat', 'expired', 'jump', 'reverse', 'class', 'ambiguous'])
def test_evidence_cannot_bridge_misses_or_unrelated_boxes(fault):
    detector = _detector()
    for i in range(3):
        assert not observe(detector, i, fault)
