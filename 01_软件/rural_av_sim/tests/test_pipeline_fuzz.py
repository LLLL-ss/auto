"""Everything behind the neural networks on synthetic scenes the recordings do not contain.

tools/fuzz_pipeline.py replaces the networks by stand-ins and drives the real Pipeline.process(), the export
rows, the drawing and the vehicle target with empty, full, noisy, flickering and forked road maps, degenerate
and out-of-image boxes, missing depth and jumps in the frame number. A scene fails on any exception and on a
result that breaks an invariant (see fuzz_pipeline.check). The campaign of 160 scenes is run with the tool;
these few seeds keep the path covered in the test suite.
"""
import math

import pytest

from ruralav.pipeline import _placeable
from ruralav.types import Obstacle
from tools import fuzz_pipeline


@pytest.mark.parametrize("seed", range(6))
def test_synthetic_scenes_are_processed_without_errors(seed, tmp_path):
    assert fuzz_pipeline.run_scene(seed, 24, tmp_path) == []


@pytest.mark.parametrize("seed", range(3))
def test_a_box_with_a_non_finite_corner_does_not_stop_the_frame(seed, tmp_path):
    """One such box among the objects used to end Pipeline.process() with 'cannot convert float NaN to integer'."""
    assert fuzz_pipeline.run_scene(seed, 16, tmp_path, extreme=True) == []


def test_objects_without_a_finite_box_are_left_out_and_the_others_kept():
    car = Obstacle(1, "car", .9, (10., 20., 30., 40.))
    lamp = Obstacle(None, "traffic light", .6, (600., 60., 630., 130.))
    usual = [car, lamp]
    assert _placeable(usual) is usual                      # nothing to remove: the same list, no copy per frame
    broken = [Obstacle(2, "car", .9, (math.nan, 0., 1., 1.)), Obstacle(3, "truck", .9, (0., 0., math.inf, 1.)),
              Obstacle(None, "traffic light", .5, (1., 2., 3., -math.inf))]
    assert _placeable([broken[0], car, broken[1], lamp, broken[2]]) == [car, lamp]
    assert _placeable(broken) == [] and _placeable([]) == []
