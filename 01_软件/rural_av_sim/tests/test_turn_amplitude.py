"""Short-time heading change must be independent of turn duration and frame rate."""
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.perception.motion import VisualMotionTracker
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VisualMotion
from test_visual_motion import camera


def observe(tracker, rate, dt):
    return tracker._accept(VisualMotion(
        valid=True, yaw_rate_deg_s=rate, turn_angle_deg=rate*dt,
        sd_rate_deg_s=.05, confidence=.9, n_inliers=150), dt)


@pytest.mark.parametrize('fps', [10, 16, 30, 60])
@pytest.mark.parametrize('rate', [-3., 3., -18., 18.])
def test_long_bend_main_angle_stays_local_without_changing_cumulative_yaw(fps, rate):
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(12*fps):
        motion = observe(tracker, rate, 1/fps)
    assert motion.turn_angle_deg == pytest.approx(rate*12)
    assert motion.local_turn_angle_deg == pytest.approx(rate)
    assert motion.local_turn_window_s == pytest.approx(1.)
    result = FrameResult(12*fps, 12., RoadGeometry(), SteeringOutput(), motion=motion)
    assert result.vehicle_turn.angle_deg == pytest.approx(rate)


def test_window_uses_real_time_and_fraction_of_oldest_interval():
    tracker = VisualMotionTracker(load_config(), camera())
    # Last one second consists of 0.1s at10deg/s and0.9s at4deg/s.
    for dt, rate in [(0.2,10.), (0.23,10.), (0.17,4.), (0.19,4.), (0.21,4.), (0.18,4.), (0.15,4.)]:
        motion = observe(tracker, rate, dt)
    assert motion.local_turn_angle_deg == pytest.approx(4.6)
    assert motion.local_turn_window_s == pytest.approx(1.)
    assert motion.turn_angle_deg == pytest.approx(7.9)


def test_turn_easing_changes_main_angle_while_cumulative_keeps_growing():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(32):
        high = observe(tracker, -16., 1/16)
    for _ in range(16):
        low = observe(tracker, -3., 1/16)
    assert high.local_turn_angle_deg == pytest.approx(-16.)
    assert low.local_turn_angle_deg == pytest.approx(-3.)
    assert low.turn_angle_deg < high.turn_angle_deg
    assert low.direction == 'right'


def test_confirmed_reversal_does_not_mix_old_bend_into_new_local_angle():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(32):
        observe(tracker, -10., 1/16)
    motion = observe(tracker, 8., 1/16)
    assert motion.direction == 'left'
    assert motion.local_turn_angle_deg == pytest.approx(.5)
    assert motion.local_turn_window_s == pytest.approx(1/16)
    assert motion.turn_angle_deg == pytest.approx(.5)


def test_pending_onset_is_included_but_unobserved_startup_time_is_not_invented():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observe(tracker, 0., 1/16)
    observe(tracker, -3., 1/16)
    motion = observe(tracker, -3., 1/16)
    assert motion.direction == 'right'
    assert motion.local_turn_window_s == pytest.approx(2/16)
    assert motion.local_turn_angle_deg == pytest.approx(-3*2/16)


def test_reset_clears_window_and_main_angle_does_not_fall_back_to_event_yaw():
    tracker = VisualMotionTracker(load_config(), camera())
    for _ in range(16):
        observe(tracker, -8., 1/16)
    tracker.reset()
    motion = observe(tracker, 8., 1/16)
    assert motion.local_turn_window_s == pytest.approx(1/16)
    assert motion.local_turn_angle_deg == pytest.approx(.5)
    absent = VisualMotion(valid=True, direction='right', turn_angle_deg=-80.)
    result = FrameResult(1, .1, RoadGeometry(), SteeringOutput(), motion=absent)
    assert not result.vehicle_turn.valid
    assert math.isnan(result.vehicle_turn.angle_deg)


@pytest.mark.parametrize('horizon', [.25, .75, 1.3, 2.])
def test_configured_horizon_is_an_actual_measured_integral(horizon):
    tracker = VisualMotionTracker(load_config(overrides={
        'motion_tracking': {'local_turn_horizon_s': horizon}}), camera())
    for _ in range(80):
        motion = observe(tracker, -9., 1/16)
    assert motion.local_turn_angle_deg == pytest.approx(-9*horizon)
    assert motion.local_turn_horizon_s == horizon


@pytest.mark.parametrize('value', [0., -.1, .01, 6., math.nan, math.inf, None, 'bad'])
def test_invalid_horizon_is_rejected(value):
    with pytest.raises(ConfigError):
        load_config(overrides={'motion_tracking': {'local_turn_horizon_s': value}})


def test_missing_frames_keep_configured_horizon_metadata():
    tracker = VisualMotionTracker(load_config(overrides={
        'motion_tracking': {'local_turn_horizon_s': 2.}}), camera())
    blank = np.zeros((720,1280,3), np.uint8)
    for timestamp in [0., 1/16, 1.]:
        missing = tracker.update(blank,timestamp)
        assert not missing.valid
        assert missing.local_turn_horizon_s == 2.
        assert math.isnan(missing.local_turn_angle_deg)


def test_missing_interval_without_anchor_recovery_discards_stale_window(monkeypatch):
    tracker = VisualMotionTracker(load_config(), camera())
    blank = np.zeros((720,1280,3), np.uint8)
    tracker.update(blank, 0.)

    def measured(*args, **kwargs):
        dt = args[2]
        return VisualMotion(valid=True, yaw_rate_deg_s=-8., turn_angle_deg=-8*dt,
                            sd_rate_deg_s=.05, confidence=.9, n_inliers=150)

    monkeypatch.setattr(tracker, '_measure', measured)
    for k in range(1,17):
        tracker.update(blank, k/16)
    good = tracker._measure
    monkeypatch.setattr(tracker, '_measure', lambda *a, **kw: VisualMotion())
    assert not tracker.update(blank,17/16).valid

    def adjacent_only(previous, gray, dt, *args, **kwargs):
        return good(previous,gray,dt,*args,**kwargs) if dt < .1 else VisualMotion()

    monkeypatch.setattr(tracker, '_measure', adjacent_only)
    motion = tracker.update(blank,18/16)
    assert motion.valid
    assert motion.local_turn_window_s == pytest.approx(1/16)
    assert motion.local_turn_angle_deg == pytest.approx(-.5)


def test_anchor_recovery_measures_gap_once_and_keeps_supported_window(monkeypatch):
    tracker = VisualMotionTracker(load_config(), camera())
    blank = np.zeros((720,1280,3), np.uint8)
    tracker.update(blank,0.)

    def measured(previous, gray, dt, *args, **kwargs):
        return VisualMotion(valid=True, yaw_rate_deg_s=-8., turn_angle_deg=-8*dt,
                            sd_rate_deg_s=.05, confidence=.9, n_inliers=150)

    monkeypatch.setattr(tracker, '_measure', measured)
    for k in range(1,17):
        tracker.update(blank,k/16)
    monkeypatch.setattr(tracker, '_measure', lambda *a, **kw: VisualMotion())
    assert not tracker.update(blank,17/16).valid
    monkeypatch.setattr(tracker, '_measure', measured)
    motion = tracker.update(blank,18/16)
    assert motion.valid
    assert motion.observation_dt_s == pytest.approx(2/16)
    assert motion.local_turn_window_s == pytest.approx(1.)
    assert motion.local_turn_angle_deg == pytest.approx(-8.)
    assert motion.turn_angle_deg == pytest.approx(-9.)
