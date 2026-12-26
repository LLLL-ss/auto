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


def test_approaching_hazard_survives_accelerating_image_motion():
    detector = _detector()
    found = []
    for i, box in enumerate(((324, 335, 345, 344), (330, 353, 355, 365), (338, 376, 371, 394))):
        detector.model.rows = [[*box, .72, 2]]
        ob, = detector.detect(FRAME, .22*i)
        assert ob.box == box
        found.append(ob.track_id)
    assert found[0] == found[1] == found[2]


@pytest.mark.parametrize("fault", ["side", "farther", "miss", "class", "tiny"])
def test_a_different_object_does_not_inherit_an_approaching_track(fault):
    detector = _detector()
    for i, box in enumerate(((324, 335, 345, 344), (330, 353, 355, 365))):
        detector.model.rows = [[*box, .72, 2]]
        previous, = detector.detect(FRAME, .22*i)
    if fault == "miss":
        detector.model.rows = []
        assert detector.detect(FRAME, .3) == []
    box = {"side": (365, 376, 398, 394), "farther": (338, 315, 371, 333),
           "tiny": (338, 383, 349, 391)}.get(fault, (338, 376, 371, 394))
    detector.model.rows = [[*box, .72, 0 if fault == 'class' else 2]]
    new, = detector.detect(FRAME, .44)
    assert new.track_id != previous.track_id


def test_initial_rock_vote_does_not_reset_the_geometry_of_a_current_object():
    detector = _detector()
    # The first two exposures are still below the confirmation count.
    # The model settles on object as the surface comes into view.
    observations = (
        (0., (317.75, 323.5, 336.25, 330.), .27, 0),
        (.24, (323.5, 335.5, 344.5, 344.5), .27, 0),
        (.46, (330., 352.75, 355., 364.75), .51, 2),
        (.69, (338., 376., 371., 394.), .83, 2),
    )
    frames = []
    for stamp, box, score, kind in observations:
        detector.model.rows = [[*box, score, kind]]
        frames.append(detector.detect(FRAME, stamp))
    assert frames[:2] == [[], []]
    first, = frames[2]
    last, = frames[3]
    assert first.cls == last.cls == 'object'
    assert last.box == (338., 376., 371., 394.)
    assert last.track_id == first.track_id
