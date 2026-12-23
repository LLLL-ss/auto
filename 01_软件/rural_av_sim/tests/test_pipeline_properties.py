"""Generated boundary contracts for stateful pipeline ordering and frame-local geometry."""
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav.pipeline import Pipeline, _frame_ground_transform, _placeable
from ruralav.types import Obstacle


class Remote:
    def __init__(self):
        self.submitted = []

    def submit(self, image, timestamp):
        job = SimpleNamespace(image=image, timestamp=timestamp)
        self.submitted.append(job)
        return job


@pytest.mark.parametrize("first", [0, 1, 37, 8192])
def test_prefetch_accepts_only_the_next_single_image_stage(first):
    """An early frame must keep detector and tracker order across playback indices."""
    remote = Remote()
    pipe = Pipeline.__new__(Pipeline)
    pipe._remote = remote
    pipe._front_next = first
    pipe._front_jobs = {}

    image = np.full((3, 5, 3), first % 251, np.uint8)
    assert pipe.prefetch(first, first / 16, image)
    assert pipe._front_jobs == {first: remote.submitted[0]}
    assert pipe._front_next == first + 1
    assert len(remote.submitted) == 1

    # Neither replaying a frame nor skipping one may advance history while this job is pending.
    for wrong in (first, first + 2, max(0, first - 1)):
        assert not pipe.prefetch(wrong, wrong / 16, image)
    assert len(remote.submitted) == 1
    assert pipe._front_jobs == {first: remote.submitted[0]}

    pipe._front_jobs.clear()  # The ordered consumer has taken the prior job.
    next_image = np.full((3, 5, 3), (first + 1) % 251, np.uint8)
    assert pipe.prefetch(first + 1, (first + 1) / 16, next_image)
    assert pipe._front_jobs == {first + 1: remote.submitted[1]}
    assert len(remote.submitted) == 2


@pytest.mark.parametrize("delta", [0.001, 0.0625, 0.2, 0.35])
@pytest.mark.parametrize("scale", [-4.0, -0.25, 1.0, 13.0])
def test_ground_transform_is_forwarded_only_for_its_exact_recent_frame(delta, scale):
    """A stale frame's road geometry cannot be transported using another frame's motion."""
    transform = np.asarray([[scale, 0., 1.], [0., scale, -2.], [0., 0., scale]])
    t0, t1 = 6.25, 6.25 + delta
    assert _frame_ground_transform(transform, delta, t0, t1) is transform

    # A mismatch above the 10 ms tolerance cannot revive that transform.
    mismatch = delta + 0.01001 if delta <= 0.2 else delta - 0.01001
    assert _frame_ground_transform(transform, mismatch, t0, t1) is None
    assert _frame_ground_transform(transform, delta, t1, t0) is None
    assert _frame_ground_transform(None, delta, t0, t1) is None


@pytest.mark.parametrize("bad_time", [float("nan"), float("inf"), -0.01, 0.0, 0.351, 3.0])
def test_ground_transform_rejects_noncausal_or_discontinuous_measurement_intervals(bad_time):
    transform = np.eye(3)
    assert _frame_ground_transform(transform, bad_time, 2.0, 2.1) is None


@pytest.mark.parametrize("bad_times", [
    (None, 2.0),
    (float("nan"), 2.1),
    (2.0, float("inf")),
    (2.1, 2.0),
    (2.0, 2.351),
])
def test_ground_transform_rejects_missing_reversed_or_old_frame_timestamps(bad_times):
    previous, current = bad_times
    assert _frame_ground_transform(np.eye(3), 0.1, previous, current) is None


@pytest.mark.parametrize("corner", range(4))
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_track_boxes_never_discard_valid_objects(corner, bad):
    """The v0.32.3 malformed tracked-box fix protects drawing and geometry after detection."""
    invalid_box = [1.0, 2.0, 30.0, 40.0]
    invalid_box[corner] = bad
    objects = [
        Obstacle(1, "car", 0.9, (4.0, 5.0, 25.0, 35.0)),
        Obstacle(2, "truck", 0.8, tuple(invalid_box)),
        Obstacle(3, "person", 0.7, (9.0, 12.0, 18.0, 33.0)),
    ]
    retained = _placeable(objects)
    assert retained == [objects[0], objects[2]]
    assert [ob.track_id for ob in retained] == [1, 3]


def test_pipeline_reset_drains_started_ahead_work_and_clears_seek_history():
    """A seek must not feed old lookahead frames or temporal road state into the new segment."""
    reset_calls = []
    names = (
        "extractor tracker steer road_preview steering_wheel corridor_steering road_guidance crawl_gate "
        "road_guidance_primary guidance_selector guidance_source_selector guidance_range "
        "pavement_motion_guidance anchored_guidance predictor wiper wiper_support fsm ranger person_review "
        "center_display turn_path path_filter turn_guard visible_verge motion_tracker turn_wording "
        "corridor_display driving_tip shadow_review loss_review mask_display"
    ).split()
    pipe = Pipeline.__new__(Pipeline)
    for name in names:
        setattr(pipe, name, SimpleNamespace(reset=lambda name=name: reset_calls.append(name)))
    for name in ("detector", "hazards", "lights", "bypass", "hazard_passing", "_remote"):
        setattr(pipe, name, None)

    completed = []
    pipe._front_jobs = {74: SimpleNamespace(result=lambda: completed.append(74))}
    pipe._front_next = 75
    pipe.last_idx, pipe.last_t = 73, 4.5625
    pipe.previous_road_prob = np.ones((2, 3), np.float32)
    pipe.road_failures = 4
    pipe.prev_straight = True
    pipe.v0 = 120.0
    horizon = []
    pipe._set_horizon = horizon.append

    pipe.reset()

    assert completed == [74]
    assert pipe._front_jobs == {} and pipe._front_next is None
    assert pipe.last_idx is None and pipe.last_t is None
    assert pipe.previous_road_prob is None and pipe.road_failures == 0 and not pipe.prev_straight
    assert sorted(reset_calls) == sorted(names)
    assert horizon == [120.0]
