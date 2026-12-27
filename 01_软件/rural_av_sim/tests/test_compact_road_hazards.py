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


@pytest.mark.parametrize("source,age,fault", [
    ("optical_flow", .12, None), ("detector", .15, None), ("detector", 0., "vehicle"),
    ("optical_flow", .12, "masked"), ("optical_flow", .12, "lost"),
    ("optical_flow", .12, "changed"), ("optical_flow", .12, "reset"),
])
def test_contrast_evidence_after_a_vehicle_leaves_the_road(source, age, fault):
    detector = _detector()
    other = Obstacle(7, "car", .8, (280, 240, 355, 359), detection_source=source, observation_age_s=age)
    for i, (w, h) in enumerate(((12, 6), (15, 8), (18, 10), (21, 12), (25, 14))):
        img = np.full_like(FRAME, 107)
        x, y = 305 + 2*i, 300 + 9*i
        mask = None
        if i != 3 or fault != "lost":
            img[y:y+h, x:x+w] = 230
            start = y+h//2 if i == 3 and fault == "changed" else y
            img[start:start+h//2, x:x+w] = (25, 40, 235)
        if i == 3 and fault == "masked":
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[y, x:x+w] = 1
        if i == 3 and fault == "reset":
            detector.reset()
        result = detector.detect(img, .15*i, [other] if i == 3 else [], mask)
        if i < 2 or (i > 2 and fault):
            assert not result
        else:
            current, = result
            if i == 2:
                initial_id = current.track_id
            assert current.track_id == initial_id
            assert current.classification_source == "contrast" and current.score == 0.
            assert current.box == (x, y, x+w, y+h)
            assert current.observation_age_s == 0.


@pytest.mark.parametrize("left_score", [.64, .81])
@pytest.mark.parametrize("remaining_score", [.15, .41, .72])
@pytest.mark.parametrize("height", [7, 9])
def test_masked_neighbour_cannot_take_the_visible_stones_vote(left_score, remaining_score, height):
    detector = _detector()
    left = (300, 292, 313, 301)
    right = (315, 292, 328, 301)
    detector.model.rows = [[*left, left_score, 0], [*right, .75, 0]]
    ids = {ob.box: ob.track_id for ob in detector.detect(FRAME, 0.)}
    assert len(ids) == 2
    mask = np.zeros(FRAME.shape[:2], np.uint8)
    mask[292:301, 300:313] = 1
    observed = (314, 292, 327, 292+height)
    detector.model.rows = [[*left, .91, 0], [*observed, remaining_score, 0]]
    stone, = detector.detect(FRAME, .125, occlusion_mask=mask)
    assert stone.track_id == ids[right]
    assert stone.box == observed and stone.score == pytest.approx(remaining_score)
    assert stone.observation_age_s == 0.
    detector.model.rows = [[*left, .61, 0], [*right, .69, 0]]
    assert {ob.box: ob.track_id for ob in detector.detect(FRAME, .25)} == ids
