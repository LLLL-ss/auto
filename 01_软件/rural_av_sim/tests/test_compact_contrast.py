"""Use three current RGB measurements before publishing an unlabelled object."""
import numpy as np
import pytest

from ruralav.types import Obstacle
from test_hazard_detector import _detector


@pytest.mark.parametrize("colour", [(25, 40, 235), (230, 140, 36), (70, 201, 73)])
@pytest.mark.parametrize("case", ["clear", "paint", "grey", "no_growth", "stationary", "reverse",
                                  "duplicate", "drop", "reset", "masked", "vehicle", "below",
                                  "above", "gap", "model", "excluded"])
def test_compact_contrast_needs_current_views(colour, case):
    detector = _detector()
    if case == "excluded":
        detector.class_ids = [0, 1]
    results = []
    for i, (w, h) in enumerate([(12, 6), (15, 8), (18, 10)]):
        if case == "no_growth":
            w, h = 14, 7
        y = {"stationary": 312, "reverse": 318-8*i, "below": 435+7*i,
             "above": 150+8*i}.get(case, 300+9*i)
        img = np.full((480, 640, 3), 107, np.uint8)
        x = 305+2*i
        box = (x, y, x+w, y+h)
        if not (i == 1 and case == "drop"):
            img[y:y+h, x:x+w] = 230
            img[y:y+h//2, x:x+w] = {"paint": (250, 250, 250), "grey": (70, 70, 70)}.get(case, colour)
        t = i*.15
        others, mask = [], None
        if i == 2:
            if case == "reset":
                detector.reset()
            elif case == "duplicate":
                t = .15
            elif case == "gap":
                t = .62
            elif case == "masked":
                mask = np.ones(img.shape[:2], np.uint8)
            elif case == "vehicle":
                others = [Obstacle(1, "car", .87, (270, 250, 355, 380))]
            elif case == "model":
                detector.model.rows = [[*box, .87, 1]]
        results.append(detector.detect(img, t, others, mask))
    assert results[:2] == [[], []]
    if case in ("clear", "model"):
        obj, = results[2]
        assert obj.box == box
        assert obj.observation_age_s == 0.
        if case == "model":
            assert obj.classification_source == "detector" and obj.cls == "debris"
        else:
            assert obj.classification_source == "contrast" and obj.cls == "object"
            assert obj.score == 0.
            assert not detector.detect(np.zeros_like(img), .45)
    else:
        assert not results[2]
