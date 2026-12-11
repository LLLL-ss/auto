"""v0.34.0 track class hold: a one-frame sibling label does not change a track's class.

On Virtual KITTI 2 most class changes of one car were single frames (car-truck-car), and the class feeds the height
prior of the ranger. obstacles.classification.hold_frames = 0 is the v0.33.0 behaviour.
"""
import copy

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.classification import ClassConsensus
from ruralav.perception.obstacles import provisional_obstacles
from ruralav.types import Obstacle


def ob(name="car", score=.8, box=(20., 20., 100., 90.), tid=1, source="detector"):
    o = Obstacle(tid, name, score, box)
    o.detection_source = source
    return o


def consensus(**options):
    cfg = copy.deepcopy(load_config())
    cfg["obstacles"]["classification"].update(options)
    return ClassConsensus(cfg)


def run(review, names, scores=None, t0=0., dt=1 / 16, **kw):
    out = []
    for k, name in enumerate(names):
        score = .9 if scores is None else scores[k]
        out.append(review.update([ob(name, score, **kw)], t0 + k * dt)[0])
    return out


def test_a_single_decisive_sibling_frame_keeps_the_track_class():
    shown = run(consensus(hold_frames=3), ["car"] * 5 + ["truck"] + ["car"] * 3)
    assert [o.cls for o in shown] == ["car"] * 9
    held = shown[5]
    assert held.classification_source == "track_hold" and held.original_cls == "truck"
    assert held.score == .9 and held.box == (20., 20., 100., 90.)
    assert "连续 3 次" in held.classification_note


def test_the_change_is_shown_on_the_nth_frame_in_a_row():
    shown = run(consensus(hold_frames=3), ["car"] * 4 + ["truck"] * 4)
    assert [o.cls for o in shown] == ["car"] * 6 + ["truck"] * 2
    assert shown[6].classification_source == "detector"
    # an interruption restarts the count
    shown = run(consensus(hold_frames=3), ["car"] * 4 + ["truck", "truck", "car", "truck", "truck"])
    assert [o.cls for o in shown] == ["car"] * 9


def test_hold_zero_is_the_v0330_behaviour():
    names = ["car"] * 5 + ["truck"] + ["car"] * 3
    shown = run(consensus(hold_frames=0), names)
    assert [o.cls for o in shown] == names
    old = consensus()
    old.hold_frames = 0
    assert [o.cls for o in run(old, names)] == names


def test_another_family_is_shown_at_once():
    shown = run(consensus(hold_frames=3), ["car"] * 5 + ["person", "person"])
    assert [o.cls for o in shown][-2:] == ["person", "person"]
    assert shown[-2].classification_source == "detector"


@pytest.mark.parametrize("kind", ["gap", "jump"])
def test_a_gap_or_a_box_elsewhere_starts_the_track_afresh(kind):
    review = consensus(hold_frames=3)
    run(review, ["car"] * 5)
    if kind == "gap":
        later = review.update([ob("truck")], 5 / 16 + .6)[0]          # longer than hold_gap_s (0.5 s)
    else:
        later = review.update([ob("truck", box=(400., 20., 480., 90.))], 5 / 16)[0]
    assert later.cls == "truck" and later.classification_source == "detector"


def test_a_gap_shorter_than_hold_gap_keeps_the_class_although_the_votes_are_cleared():
    review = consensus(hold_frames=3)
    run(review, ["car"] * 5)
    later = review.update([ob("truck")], 4 / 16 + .45)[0]              # > window_s 0.4, < hold_gap_s 0.5
    assert later.cls == "car" and later.classification_source == "track_hold"


def test_continuations_and_untracked_boxes_are_not_held():
    review = consensus(hold_frames=3)
    run(review, ["car"] * 5)
    flow = review.update([ob("truck", source="optical_flow")], 5 / 16)[0]
    free = review.update([ob("truck", tid=None)], 6 / 16)[0]
    assert flow.cls == "truck" and free.cls == "truck"


def test_tracks_are_held_independently():
    review = consensus(hold_frames=3)
    for k in range(5):
        review.update([ob("car", tid=1), ob("truck", tid=2, box=(300., 20., 380., 90.))], k / 16)
    a, b = review.update([ob("truck", tid=1), ob("car", tid=2, box=(300., 20., 380., 90.))], 5 / 16)
    assert (a.cls, b.cls) == ("car", "truck")


def test_the_shipped_configuration_holds_and_validates():
    options = load_config()["obstacles"]["classification"]
    assert options["hold_frames"] >= 2 and options["hold_gap_s"] == .5


NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "horse", "cow"]


def raw_detections(*found):
    return np.array([[*box, score, NAMES.index(name)] for name, score, box in found], dtype=np.float32)


def test_a_held_track_still_stands_for_its_detection_so_no_second_near_box_appears():
    # 云E29729_2 frame 7068: track 98 was held as cow while the detector said horse. The horse detection came back as
    # an untracked near box, and that second box covered the ground contact of the held target (no distance shown).
    near = (700., 360., 820., 700.)
    animal = run(consensus(hold_frames=3), ["cow"] * 4 + ["horse"], box=near)[-1]
    assert (animal.cls, animal.classification_source, animal.original_cls) == ("cow", "track_hold", "horse")
    assert provisional_obstacles(raw_detections(("horse", .9, near)), NAMES, [animal], 1280, 720, {}) == []
    cycle = run(consensus(hold_frames=3), ["bicycle"] * 4 + ["motorcycle"], box=near)[-1]
    assert (cycle.cls, cycle.original_cls) == ("bicycle", "motorcycle")
    assert provisional_obstacles(raw_detections(("motorcycle", .9, near)), NAMES, [cycle], 1280, 720, {}) == []


def test_a_rider_on_a_held_cycle_is_still_shown_at_once():
    near = (700., 400., 820., 700.)
    cycle = run(consensus(hold_frames=3), ["motorcycle"] * 4 + ["bicycle"], box=near)[-1]
    assert cycle.classification_source == "track_hold"
    found = raw_detections(("bicycle", .9, near), ("person", .85, (705., 300., 815., 650.)))
    assert [o.cls for o in provisional_obstacles(found, NAMES, [cycle], 1280, 720, {})] == ["person"]
