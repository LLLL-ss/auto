"""Current-yaw corridor response, return to centre and causal reset behaviour."""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import VisualMotion


def predictor():
    cam = CameraModel(1280, 720, 2314.65, 2314.65, 640., 360., .008, -.012)
    return MotionPredictor(load_config(), cam, {"cam_height_m": 1.5})


def observation(raw, filtered=None, fps=16, valid=True, noise=.05):
    return VisualMotion(valid=valid, confidence=.95, raw_yaw_rate_deg_s=raw,
                        yaw_rate_deg_s=raw if filtered is None else filtered,
                        sd_rate_deg_s=noise, observation_dt_s=1/fps)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_current_zero_yaw_releases_old_filtered_turn_within_point_two_seconds(fps):
    pred = predictor()
    for k in range(fps):
        pred.predict(observation(12., fps=fps), 6., "sensor", t_s=k/fps)
    rows = [pred.predict(observation(0., filtered=12., fps=fps), 6., "sensor", t_s=1.+k/fps)[0]
            for k in range(fps)]
    zero_time = next(k/fps for k, row in enumerate(rows) if abs(row.yaw_rate_deg_s) <= .25)
    assert zero_time <= .2
    assert rows[-1].yaw_rate_deg_s == 0.
    assert rows[-1].displacement_left_m == 0.
    assert all(row.valid for row in rows)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_persistent_current_turn_enters_without_waiting_for_old_filtered_yaw(fps):
    pred = predictor()
    for k in range(fps):
        pred.predict(observation(0., fps=fps), 6., "sensor", t_s=k/fps)
    rows = [pred.predict(observation(12., filtered=0., fps=fps), 6., "sensor", t_s=1.+k/fps)[0]
            for k in range(fps)]
    reached = next(k/fps for k, row in enumerate(rows) if row.yaw_rate_deg_s >= 10.8)
    assert reached <= .3
    assert rows[-1].yaw_rate_deg_s == pytest.approx(12., abs=.01)


@pytest.mark.parametrize("raw", [-.5, .5, -1., 1.])
def test_sustained_small_turn_above_zero_band_is_retained(raw):
    pred = predictor()
    rows = [pred.predict(observation(raw), 6., "sensor", t_s=k/16)[0] for k in range(32)]
    assert all(row.valid for row in rows)
    assert rows[-1].yaw_rate_deg_s == pytest.approx(raw)
    assert np.sign(rows[-1].displacement_left_m) == np.sign(raw)


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_one_large_raw_yaw_spike_cannot_bend_a_straight_corridor(fps):
    pred = predictor()
    for k in range(fps):
        pred.predict(observation(0., fps=fps), 6., "sensor", t_s=k/fps)
    spike, _ = pred.predict(observation(40., filtered=0., fps=fps), 6., "sensor", t_s=1.)
    assert spike.valid and spike.yaw_rate_deg_s == 0.
    assert "突变待确认" in spike.reason
    recovered, _ = pred.predict(observation(0., fps=fps), 6., "sensor", t_s=1.+1/fps)
    assert recovered.yaw_rate_deg_s == 0.


def test_alternating_current_measurements_keep_their_mean_instead_of_locking_one_mode():
    pred = predictor()
    rows = [pred.predict(observation(7. if k % 2 else 17.), 6., "sensor", t_s=k/16)[0]
            for k in range(64)]
    assert np.mean([row.yaw_rate_deg_s for row in rows[-16:]]) == pytest.approx(12., abs=.2)


@pytest.mark.parametrize("loss", ["motion", "speed", "time"])
def test_input_loss_clears_history_and_never_returns_an_old_corridor(loss):
    pred = predictor()
    pred.predict(observation(12.), 6., "sensor", t_s=1.)
    motion = observation(0., valid=loss != "motion")
    speed = math.nan if loss == "speed" else 6.
    timestamp = math.nan if loss == "time" else 1.0625
    invalid, polygon = pred.predict(motion, speed, "sensor", t_s=timestamp)
    assert not invalid.valid and polygon is None
    fresh, _ = pred.predict(observation(0.), 6., "sensor", t_s=1.125)
    assert fresh.valid and fresh.yaw_rate_deg_s == 0.


def test_duplicate_backward_and_long_gap_frames_do_not_accumulate_old_yaw():
    pred = predictor()
    pred.predict(observation(12.), 6., "sensor", t_s=1.)
    duplicate, _ = pred.predict(observation(0.), 6., "sensor", t_s=1.)
    assert duplicate.yaw_rate_deg_s == 12.
    backwards, _ = pred.predict(observation(0.), 6., "sensor", t_s=.5)
    assert backwards.yaw_rate_deg_s == 0.
    pred.predict(observation(12.), 6., "sensor", t_s=.5625)
    resumed, _ = pred.predict(observation(0.), 6., "sensor", t_s=2.)
    assert resumed.yaw_rate_deg_s == 0.


def test_missing_timestamp_retains_stateless_analytic_prediction_contract():
    pred = predictor()
    row, _ = pred.predict(observation(raw=0., filtered=12.), 6., "sensor")
    assert row.yaw_rate_deg_s == 12.
    assert row.heading_change_deg == pytest.approx(36.)
