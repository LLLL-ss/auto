"""Properties for class evidence and duplicate suppression fixes."""
from itertools import permutations, product

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.classification import ClassConsensus, distinct_detections
from ruralav.types import Obstacle

NAMES = {0: 'car', 1: 'truck', 2: 'bus', 3: 'person', 4: 'bicycle', 5: 'motorcycle', 6: 'cow', 7: 'horse'}


def test_competing_sibling_labels_keep_only_the_highest_scored_box_in_any_input_order():
    """detection_accuracy_optimization v0.6.0. De-duplication cannot depend on detector row order."""
    rows = np.array([[10, 10, 100, 100, .83, 0], [12, 12, 98, 98, .57, 1],
                     [200, 20, 260, 90, .74, 6], [202, 22, 258, 88, .51, 7]], np.float32)
    expected = {(10., 10., 100., 100., 0.), (200., 20., 260., 90., 6.)}
    for order in permutations(range(len(rows))):
        got = distinct_detections(rows[list(order)], NAMES)
        assert {(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[5])) for r in got} == expected


@pytest.mark.parametrize('left,right', [('person', 'bicycle'), ('person', 'motorcycle')])
def test_rider_and_cycle_are_distinct_even_when_the_boxes_are_identical(left, right):
    """v0.6.0 retained rider plus cycle as separate physical objects."""
    names = {0: left, 1: right}
    rows = np.array([[20, 20, 100, 120, .8, 0], [20, 20, 100, 120, .7, 1]], np.float32)
    assert len(distinct_detections(rows, names)) == 2


def test_nonfinite_or_inverted_boxes_are_inert_for_duplicate_resolution():
    """classification audit. Bad detector rows must not poison valid detections."""
    rows = np.array([[10, 10, 100, 100, .8, 0], [10, 10, np.nan, 100, .99, 0],
                     [80, 80, 40, 120, .95, 1], [np.inf, 0, 1, 2, .9, 1]], np.float32)
    got = distinct_detections(rows, NAMES)
    assert len(got) == 1 and tuple(got[0, :4]) == (10., 10., 100., 100.)


def test_class_consensus_is_bounded_to_one_family_and_does_not_propagate_missing_boxes():
    """detection_accuracy_optimization v0.6.0. Votes revise sibling labels only."""
    for old, new in product(('car', 'truck', 'bus'), ('car', 'truck', 'bus')):
        review = ClassConsensus(load_config())
        baseline = Obstacle(4, old, .7, (30, 20, 110, 100))
        for i in range(3):
            assert review.update([baseline], i / 16)[0].cls == old
        # A high-confidence different-family observation is immediate.
        other = Obstacle(4, 'person', .9, baseline.box)
        assert review.update([other], 3 / 16)[0].cls == 'person'
        # A gap contributes no vote and never creates output.
        assert review.update([], 4 / 16) == []


def test_single_weak_sibling_flip_cannot_change_a_supported_class():
    """The original class flicker bug changed the height prior for one frame."""
    review = ClassConsensus(load_config())
    for i in range(4):
        assert review.update([Obstacle(8, 'car', .8, (20, 20, 100, 100))], i / 16)[0].cls == 'car'
    changed = review.update([Obstacle(8, 'truck', .2, (22, 20, 102, 100))], 4 / 16)[0]
    assert changed.cls == 'car' and changed.original_cls == 'truck'
