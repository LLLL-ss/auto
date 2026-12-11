"""Independent boundary cases for low-latency processing and turn release."""
import math

import cv2
import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.road_extract import fill_holes
from ruralav.types import VisualMotion
from test_visual_motion import camera


def observation(tracker, rate, dt, sd=.05, confidence=.9, n=150):
    return tracker._accept(VisualMotion(valid=True, yaw_rate_deg_s=rate,
        turn_angle_deg=rate*dt, sd_rate_deg_s=sd, confidence=confidence, n_inliers=n), dt)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1, 1])
def test_two_duplicate_intervals_cannot_end_a_turn_at_any_frame_rate(fps, sign):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(fps):
        observation(tracker, sign*25., 1/fps)
    for _ in range(2):
        assert observation(tracker, 0., 1/fps).direction == ("left" if sign > 0 else "right")


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("peak", [3., 5., 7.])
@pytest.mark.parametrize("sign", [-1, 1])
def test_small_turn_releases_promptly_when_current_motion_is_reliably_near_zero(fps, peak, sign):
    tracker = VisualMotionTracker(load_config(), camera())
    dt = 1/fps
    for _ in range(fps):
        result = observation(tracker, sign*peak, dt)
    assert result.direction == ("left" if sign > 0 else "right")
    elapsed = 0.
    samples = 0
    while result.direction != "straight" and elapsed < .5:
        # Small alternating corrections must satisfy an absolute-rate bound;
        # cancellation of opposite signs is not evidence of straight driving.
        result = observation(tracker, (.2 if samples % 2 else -.2), dt)
        samples += 1
        elapsed += dt
    assert result.direction == "straight" and result.turn_angle_deg == 0.
    assert samples >= 3 and elapsed + 1e-9 >= .18
    assert elapsed <= max(.18, 3*dt) + dt + 1e-9


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("quality", [{"confidence": .2}, {"sd": .45}, {"n": 40}])
def test_near_zero_fast_release_requires_reliable_observations(sign, quality):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, sign*5., 1/16)
    # Three uncertain intervals cover the fast window, but must not trigger it.
    for _ in range(3):
        result = observation(tracker, 0., 1/16, **quality)
        assert result.direction == ("left" if sign > 0 else "right")


@pytest.mark.parametrize("quality", [{"confidence": .2}, {"n": 40}])
def test_unreliable_interval_restarts_near_zero_confirmation(quality):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, 5., 1/16)
    for _ in range(2):
        assert observation(tracker, 0., 1/16).direction == "left"
    assert observation(tracker, 0., 1/16, **quality).direction == "left"
    for _ in range(2):
        assert observation(tracker, 0., 1/16).direction == "left"
    result = observation(tracker, 0., 1/16)
    assert result.direction == "straight" and result.turn_angle_deg == 0.


@pytest.mark.parametrize("sign", [-1, 1])
def test_large_turn_tail_allows_brief_corrections_below_turn_entry_threshold(sign):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, sign*14., 1/16)
    for rate in (.93, 1.32):
        assert observation(tracker, sign*rate, 1/16, sd=.03).direction != "straight"
    result = observation(tracker, sign*.39, 1/16, sd=.03)
    assert result.direction == "straight" and result.turn_angle_deg == 0.


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("rate,sd", [(2.01, .01), (1.95, .03), (.1, 1.0)])
def test_fast_tail_average_cannot_hide_a_high_rate_or_uncertain_interval(sign, rate, sd):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, sign*14., 1/16)
    # The three-interval mean is low enough to pass, so this checks the
    # independent absolute cap and uncertainty guard, not just the average.
    assert observation(tracker, sign*rate, 1/16, sd=sd).direction != "straight"
    for _ in range(2):
        assert observation(tracker, 0., 1/16).direction != "straight"


def test_fast_tail_average_uses_only_the_fraction_of_oldest_interval_inside_window():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, 14., 1/16)
    # Over 0.18 s the 0.1-s oldest interval contributes only 0.08 s.
    # Correct mean upper bound: (0.08*1.85 + 0.05*.55 + 0.05*.55)/.18
    # = 1.1278 > 1.12. An unweighted sample mean would incorrectly end it.
    assert observation(tracker, 1.75, .1).direction == "left"
    assert observation(tracker, .45, .05).direction == "left"
    assert observation(tracker, .45, .05).direction == "left"
    # A genuinely lower latest window can then confirm the tail.
    assert observation(tracker, .45, .05).direction == "straight"


def test_oldest_interval_cannot_extend_the_requested_fast_tail_window():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, 14., 1/16)
    assert observation(tracker, 1.75, .1).direction == "left"
    assert observation(tracker, .41, .05).direction == "left"
    # 0.08*1.85 + 0.10*.51 over 0.18 s = 1.1056 < 1.12.
    # Giving the oldest interval its full 0.1 s would delay this confirmation.
    assert observation(tracker, .41, .05).direction == "straight"


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1, 1])
def test_sustained_mild_bend_after_larger_turn_cannot_pass_fast_average(fps, sign):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(fps):
        observation(tracker, sign*14., 1/fps)
    for _ in range(2*fps):
        assert observation(tracker, sign*1.2, 1/fps).direction == ("left" if sign > 0 else "right")


def test_third_interval_outside_fast_time_window_must_still_pass_absolute_cap():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(10):
        observation(tracker, 14., .1)
    assert observation(tracker, 2.1, .1).direction == "left"
    assert observation(tracker, 0., .1).direction == "left"
    # The last 0.18 s are both zero, but the third independent interval is
    # still turning. It must prevent two duplicate intervals ending the turn.
    assert observation(tracker, 0., .1).direction == "left"
    assert observation(tracker, 0., .1).direction == "straight"


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
@pytest.mark.parametrize("sign", [-1, 1])
def test_two_duplicate_intervals_do_not_end_a_small_turn(fps, sign):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(fps):
        observation(tracker, sign*5., 1/fps)
    for _ in range(2):
        result = observation(tracker, 0., 1/fps)
        assert result.direction == ("left" if sign > 0 else "right")
    # The ongoing turn resumes after the duplicated images; preserve its event.
    angle = result.turn_angle_deg
    result = observation(tracker, sign*5., 1/fps)
    assert result.direction == ("left" if sign > 0 else "right")
    assert abs(result.turn_angle_deg-angle-sign*5./fps) < 1e-9


@pytest.mark.parametrize("tail,sd", [(1.8,.3), (2.2,.05), (-2.2,.05)])
def test_uncertain_or_still_turning_evidence_cannot_take_fast_release(tail, sd):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observation(tracker, 25., 1/16)
    for _ in range(4):
        result = observation(tracker, tail, 1/16, sd=sd)
        assert result.direction != "straight"


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_small_sustained_bend_is_not_released_by_large_turn_tail_rule(fps):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(fps):
        observation(tracker, 3., 1/fps)
    for _ in range(2*fps):
        result = observation(tracker, 1.2, 1/fps)
        assert result.direction == "left"


def test_raw_yaw_measurement_is_preserved_independently_of_display_lowpass():
    tracker = VisualMotionTracker(load_config(), camera())
    observation(tracker, 0., 1/16)
    result = observation(tracker, 20., 1/16)
    assert result.raw_yaw_rate_deg_s == 20.
    assert 0. < result.yaw_rate_deg_s < 20.
    assert result.direction == "left"


@pytest.mark.parametrize("seed", [11, 37, 103])
def test_flood_fill_matches_independent_component_definition(seed):
    rng = np.random.default_rng(seed)
    mask = (rng.random((63, 91)) > .35).astype(np.uint8)
    count, components = cv2.connectedComponents(1-mask, connectivity=4)
    exterior = set(np.concatenate([components[0], components[-1], components[:,0], components[:,-1]]))
    expected = mask.copy()
    for component in range(1, count):
        if component not in exterior:
            expected[components == component] = 1
    before = mask.copy()
    assert np.array_equal(fill_holes(mask), expected)
    assert np.array_equal(mask, before)


def test_exterior_diagonal_does_not_open_a_four_connected_hole():
    mask = np.ones((7, 7), np.uint8)
    mask[0,0] = mask[1,1] = mask[2,2] = mask[3,3] = 0
    filled = fill_holes(mask)
    assert filled[0,0] == 0 and filled[1,1] == filled[3,3] == 1


@pytest.mark.parametrize("key,value", [("turn_release_fast_s", math.nan),
    ("turn_release_fast_s", -.1), ("turn_release_fast_min_peak_deg_s", 0.),
    ("turn_release_fast_peak_fraction", 2.)])
def test_invalid_release_parameters_cannot_silently_change_state_logic(key, value):
    with pytest.raises(ConfigError):
        load_config(overrides={"motion_tracking": {key: value}})


def test_parallel_processing_requires_an_actual_boolean():
    with pytest.raises(ConfigError):
        load_config(overrides={"parallel_motion": "false"})
