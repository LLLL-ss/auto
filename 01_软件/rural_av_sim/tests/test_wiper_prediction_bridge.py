"""Brief occlusion prediction stays distinct from current motion measurement."""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.prediction import MotionPredictor
from ruralav.types import VisualMotion


def predictor(**options):
    cfg = load_config(overrides={"prediction": options})
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., .05, 0., 1.5, True)
    return MotionPredictor(cfg, cam)


def observation(confidence=.95):
    return VisualMotion(valid=True, confidence=confidence, raw_yaw_rate_deg_s=8.,
                        yaw_rate_deg_s=8., sd_rate_deg_s=.05, observation_dt_s=1/16)


def test_detected_wiper_may_predict_one_frame_without_creating_a_motion_observation():
    pred = predictor()
    previous, _ = pred.predict(observation(), 10., "sensor", t_s=1.)
    lost = VisualMotion(valid=False, note="雨刷遮挡，静态光流不足")
    bridged, pixels = pred.predict(lost, 10., "sensor", t_s=1.0625, wiper_active=True)
    assert bridged.valid and pixels is not None
    assert bridged.source == "wiper_short_motion_prediction"
    assert bridged.motion_observation_age_s == .0625
    assert bridged.yaw_rate_deg_s == previous.yaw_rate_deg_s
    assert bridged.confidence < previous.confidence
    assert not lost.valid and math.isnan(lost.yaw_rate_deg_s)
    assert pred.last_observation_t == 1.
    assert "非当帧光流观测" in bridged.reason


def test_prediction_cannot_renew_itself_during_a_persistent_occlusion():
    pred = predictor(wiper_bridge_max_age_s=.12)
    pred.predict(observation(), 10., "sensor", t_s=1.)
    assert pred.predict(VisualMotion(), 10., "sensor", t_s=1.05, wiper_active=True)[0].valid
    assert pred.predict(VisualMotion(), 10., "sensor", t_s=1.10, wiper_active=True)[0].valid
    expired, pixels = pred.predict(VisualMotion(), 10., "sensor", t_s=1.15, wiper_active=True)
    assert not expired.valid and pixels is None
    assert not pred.predict(VisualMotion(), 10., "sensor", t_s=1.20, wiper_active=True)[0].valid


@pytest.mark.parametrize("kind", ["no_wiper", "no_history", "weak_history", "missing_speed", "disabled"])
def test_no_general_hold_is_created_by_the_occlusion_bridge(kind):
    pred = predictor(wiper_bridge_max_age_s=0. if kind == "disabled" else .12)
    if kind != "no_history":
        pred.predict(observation(.5 if kind == "weak_history" else .95), 10., "sensor", t_s=1.)
    result, pixels = pred.predict(VisualMotion(), math.nan if kind == "missing_speed" else 10.,
                                 "sensor", t_s=1.0625, wiper_active=kind != "no_wiper")
    assert not result.valid and pixels is None


def test_actual_measurement_recovers_after_the_bridge_and_reset_clears_it():
    pred = predictor()
    pred.predict(observation(), 10., "sensor", t_s=1.)
    pred.predict(VisualMotion(), 10., "sensor", t_s=1.0625, wiper_active=True)
    measured, _ = pred.predict(observation(), 10., "sensor", t_s=1.125)
    assert measured.valid and measured.source == "constant_speed_yaw"
    assert measured.motion_observation_age_s == 0.
    pred.reset()
    assert pred.last_observation_t is None
    assert not pred.predict(VisualMotion(), 10., "sensor", t_s=1.1875, wiper_active=True)[0].valid
