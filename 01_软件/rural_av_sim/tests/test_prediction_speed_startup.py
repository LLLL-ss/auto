"""A first OCR mistake must not become the prediction's lasting speed anchor."""
import math

import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import VisualMotion


def predictor():
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., .05, 0., 1.5, True)
    return MotionPredictor(load_config(), cam)


def sample(pred, speed, timestamp, key):
    motion = VisualMotion(valid=True, confidence=.95, raw_yaw_rate_deg_s=12.,
                          yaw_rate_deg_s=12., sd_rate_deg_s=.05,
                          observation_dt_s=1/16.)
    row, _ = pred.predict(motion, speed, "osd_csv_causal", t_s=timestamp,
                          speed_observation_key=key)
    assert row.valid and math.isfinite(row.speed_mps)
    assert row.raw_speed_mps == speed
    return row


@pytest.mark.parametrize("first_speed", [2.5, 25.])
def test_an_erroneous_first_row_cannot_lock_the_next_osd_row_for_a_second(first_speed):
    pred = predictor()
    first = sample(pred, first_speed, 0., 0)
    assert first.speed_mps == first_speed  # Startup is causal, not a truth oracle.
    rows = [sample(pred, 10., k/16., 1) for k in range(1, 17)]
    assert all(row.speed_mps == pytest.approx(10.) for row in rows[3:])
    assert rows[-1].speed_mps == pytest.approx(10.)


def test_a_steady_state_ocr_jump_cannot_confirm_itself_by_repainting_one_row():
    pred = predictor()
    for k in range(17):
        sample(pred, 10., k/16., k//8)
    rows = [sample(pred, 2.5, 1.+k/16., 100) for k in range(1, 17)]
    assert all(row.speed_mps == pytest.approx(10.) for row in rows)
    assert all(row.speed_conditioned for row in rows)


@pytest.mark.parametrize("restart", ["reset", "backwards"])
def test_restarting_builds_a_new_speed_anchor_from_the_new_sequence(restart):
    pred = predictor()
    for k in range(17):
        sample(pred, 20., k/16., k//8)
    if restart == "reset":
        pred.reset()
        started = 1.0625
    else:
        started = .25
    sample(pred, 2.5, started, 100)
    rows = [sample(pred, 10., started+k/16., 101) for k in range(1, 9)]
    assert rows[-1].speed_mps == pytest.approx(10.)
    assert rows[-1].raw_speed_mps == 10.


def test_independent_sustained_speed_change_is_accepted_after_startup():
    pred = predictor()
    for k in range(17):
        sample(pred, 10., k/16., k//8)
    rows = [sample(pred, 5., 1.+k/16., 100+k) for k in range(1, 65)]
    assert rows[0].speed_mps == pytest.approx(10.)
    assert rows[-1].speed_mps == pytest.approx(5., abs=.01)
    assert all(5. <= row.speed_mps <= 10. for row in rows)
