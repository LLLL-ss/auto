"""Starting the larger road model early changes when its pass runs, never what a frame reads from it."""
import numpy as np
import pytest

from ruralav.pipeline import Pipeline


class Model:
    """Stands in for the larger road model: a pass is a handle, its result depends on the image only."""

    def __init__(self):
        self.submitted, self.collected, self.fail = [], [], False

    def submit(self, img):
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        self.submitted.append(img)
        return len(self.submitted), img

    def collect(self, handle):
        self.collected.append(handle[0])
        return np.full((2, 3), float(handle[1].sum())), np.full((2, 3), float(handle[1].max()))


def pipeline(lookahead):
    pipe = Pipeline.__new__(Pipeline)
    pipe.refiner = Model()
    pipe._refined_frame = None
    pipe._refiner_pending = pipe._refiner_idle = None
    pipe._refiner_lookahead = lookahead
    return pipe


def image(k):
    return np.full((4, 4, 3), k, np.uint8)


def frame(pipe, img, reads):
    """One frame the way process() runs it: the early start, then the reads the frame turns out to need."""
    pipe._refined_frame = None
    pipe._start_refiner(img)
    return [(pipe._refiner_predict(img), pipe._refiner_surface()) for _ in range(reads)]


def test_nothing_is_started_before_the_model_was_read_once():
    pipe = pipeline(4)
    for k in range(5):
        assert frame(pipe, image(k), 0) == []
    assert pipe.refiner.submitted == []


def test_after_a_read_the_next_frame_starts_early_and_reads_that_same_pass_back():
    pipe = pipeline(1)
    frame(pipe, image(1), 1)
    assert len(pipe.refiner.submitted) == 1          # on demand
    pipe._refined_frame = None
    pipe._start_refiner(image(2))
    assert len(pipe.refiner.submitted) == 2          # started before anything asked for it
    first, second = pipe._refiner_predict(image(2)), pipe._refiner_predict(image(2))
    assert len(pipe.refiner.submitted) == 2 and pipe.refiner.collected == [1, 2]
    np.testing.assert_array_equal(first, np.full((2, 3), float(image(2).sum())))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("lookahead", [1, 2, 4, 16])
def test_every_frame_reads_the_same_values_with_and_without_the_early_start(lookahead):
    reads = [0, 1, 1, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 3, 1]
    on_demand, early = pipeline(0), pipeline(lookahead)
    for k, count in enumerate(reads):
        expected, got = frame(on_demand, image(k+1), count), frame(early, image(k+1), count)
        assert len(expected) == len(got) == count
        for (road_a, surface_a), (road_b, surface_b) in zip(expected, got):
            np.testing.assert_array_equal(road_a, road_b)
            np.testing.assert_array_equal(surface_a, surface_b)
    assert len(on_demand.refiner.submitted) == sum(count > 0 for count in reads)
    assert len(on_demand.refiner.collected) == len(early.refiner.collected) == sum(count > 0 for count in reads)
    assert len(early.refiner.submitted) >= len(on_demand.refiner.submitted)


def test_an_unread_pass_is_dropped_and_the_early_start_ends_after_the_window():
    pipe = pipeline(2)
    frame(pipe, image(1), 1)                         # 1 pass, on demand
    frame(pipe, image(2), 0)                         # started early, not needed
    frame(pipe, image(3), 0)                         # started early, not needed
    assert len(pipe.refiner.submitted) == 3
    frame(pipe, image(4), 0)                         # two frames without a read: no longer started
    frame(pipe, image(5), 0)
    assert len(pipe.refiner.submitted) == 3 and pipe.refiner.collected == [1]
    (road, _), = frame(pipe, image(6), 1)            # needed again: on demand, for this frame's image
    np.testing.assert_array_equal(road, np.full((2, 3), float(image(6).sum())))
    assert len(pipe.refiner.submitted) == 4


def test_a_dropped_pass_is_never_read_for_a_later_frame():
    pipe = pipeline(4)
    frame(pipe, image(1), 1)
    frame(pipe, image(2), 0)                         # pass for image 2 started and dropped
    (road, surface), = frame(pipe, image(3), 1)
    np.testing.assert_array_equal(road, np.full((2, 3), float(image(3).sum())))
    np.testing.assert_array_equal(surface, np.full((2, 3), 3.))


def test_with_the_window_at_zero_the_model_runs_only_on_demand():
    pipe = pipeline(0)
    for k, count in enumerate([1, 1, 0, 1]):
        frame(pipe, image(k), count)
    assert len(pipe.refiner.submitted) == 3 and pipe.refiner.collected == [1, 2, 3]


def test_a_failed_early_start_leaves_the_pass_to_be_made_on_demand():
    pipe = pipeline(1)
    frame(pipe, image(1), 1)
    pipe.refiner.fail = True
    pipe._refined_frame = None
    pipe._start_refiner(image(2))
    assert pipe._refiner_pending is None
    pipe.refiner.fail = False
    np.testing.assert_array_equal(pipe._refiner_predict(image(2)), np.full((2, 3), float(image(2).sum())))


def test_a_read_returns_a_copy():
    pipe = pipeline(1)
    (road, surface), = frame(pipe, image(1), 1)
    road[:] = -1.
    surface[:] = -1.
    np.testing.assert_array_equal(pipe._refiner_predict(image(1)), np.full((2, 3), float(image(1).sum())))
    np.testing.assert_array_equal(pipe._refiner_surface(), np.full((2, 3), 1.))


def test_without_the_larger_model_nothing_is_started():
    pipe = pipeline(4)
    pipe.refiner = None
    pipe._refiner_idle = 0
    pipe._start_refiner(image(1))
    assert pipe._refiner_pending is None
