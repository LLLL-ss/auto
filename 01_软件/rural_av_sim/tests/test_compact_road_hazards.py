"""A sub-threshold side must not erase repeated small road detections."""
import numpy as np
import pytest

from ruralav.types import Obstacle
from test_hazard_detector import _detector


FRAME = np.full((480, 640, 3), 98, dtype=np.uint8)


def detect(detector, t, height=6, *, x=300, confidence=.63, others=(), mask=None):
    detector.model.rows = [[x, 293, x + 13, 293 + height, confidence, 0]]
    return detector.detect(FRAME, t, others, occlusion_mask=mask)


def test_repeated_compact_rock_reaches_the_shared_obstacle_list():
    detector = _detector()
    sequence = [detect(detector, i * .16, x=300+i) for i in range(3)]
    assert sequence[:2] == [[], []]
    assert len(sequence[2]) == 1
    rock, = sequence[2]
    assert rock.cls == "rock" and rock.box == (302., 293., 315., 299.)
    grown, = detect(detector, .48, height=9, x=303)
    assert grown.track_id == rock.track_id


def test_size_jitter_does_not_erase_a_confirmed_object():
    detector = _detector()
    original, = detect(detector, 0., height=9)
    again, = detect(detector, .12, height=7, confidence=.33)
    assert again.track_id == original.track_id
    detector.model.rows = []
    assert detector.detect(FRAME, .24) == []


@pytest.mark.parametrize("case", ["tiny", "jump", "masked", "inside", "expired", "weak", "duplicate"])
def test_unreliable_small_candidates_cannot_confirm(case):
    detector = _detector()
    truck = Obstacle(1, "truck", .9, (260., 175., 420., 360.))
    for i in range(4):
        t = .45*i if case == "expired" else 0. if case == "duplicate" else .12*i
        assert not detect(detector, t, height=4 if case == "tiny" else 6,
                          x=300+11*i if case == "jump" else 300,
                          confidence=.15 if case == "weak" else .65,
                          others=[truck] if case == "inside" else (),
                          mask=np.ones(FRAME.shape[:2], np.uint8) if case == "masked" else None)
