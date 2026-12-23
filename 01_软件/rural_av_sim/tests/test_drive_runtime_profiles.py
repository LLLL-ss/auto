"""Exercise current camera observations and playback gaps with no transport or hardware."""
from dataclasses import replace
from pathlib import Path

import pytest

from ruralav import config
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.types import (Advisory, FrameResult, PredictionOutput, RoadGeometry, RoadGuidanceOutput,
                           SteeringOutput, VehicleTurn)
from ruralav.vehicle.link import MAX_CAMERA_AGE_S, VehicleLink
from ruralav.vehicle.transport import DryRunTransport


CARLA = Path(__file__).resolve().parents[3] / "CARLA"
CAMERAS = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_vision.yaml",
           CARLA / "client_lane.yaml", CARLA / "client_carla.yaml")
REPLAYS = (None, "configs/carla_cuda.yaml", "configs/cloud_ascend.yaml", "configs/vehicle_ascend.yaml")


def _refresh_feedback(link, frame):
    if config.carla_live_vehicle(link.options):
        link._consume_reply("STA G=D Y=180 X=0 T=M V=7.2 SER=SIM UPPER=1 CTRL=NET "
                            f"CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME={frame} VTL=14", visible=False)


def _rolling_link(path, clock):
    # The GUI creates the link before the worker marks its own config live.
    cfg = config.load_config(path, overrides={"vehicle": {"transport": {"dry_run": True}}})
    link = VehicleLink(cfg, DryRunTransport(), clock=clock)
    link.connection = "dry_run"
    _refresh_feedback(link, 10)
    link.set_auto(True)
    link.controller.motion, link.controller.gear, link.controller.throttle = "rolling", "D", 180
    return link


def _sample(link, idx, t, captured, state):
    source = "carla_telemetry" if config.carla_live_vehicle(link.options) else "live_operator"
    if captured is None:
        source = "osd_csv_causal"
    return FrameResult(idx, t, RoadGeometry(status="ok"), SteeringOutput(), advisory=Advisory(state),
                       lane_capture_time=captured, road_guidance=RoadGuidanceOutput(valid=True, restart_path_verified=True),
                       prediction=PredictionOutput(raw_speed_mps=2., speed_source=source),
                       steering_wheel_turn=VehicleTurn(valid=True, measurement_kind="suggested",
                                                      source=CorridorSteeringEstimator.SOURCE,
                                                      angle_deg=0., steering_ratio=15.))


@pytest.mark.parametrize("path", CAMERAS, ids=("viewer", "live", "vision", "lane", "route"))
@pytest.mark.parametrize("immediate", [True, False], ids=("at_gap", "during_hold"))
def test_fresh_camera_stop_has_priority_over_a_forward_time_gap(path, immediate, monkeypatch):
    monkeypatch.setenv("RURALAV_DEVICE", "npu:1")  # Deployment selection requires no accelerator here.
    now = 10.
    link = _rolling_link(path, lambda: now)
    link.update(_sample(link, 0, 0., now - .05, "CRUISE"))
    assert link.target.mode == "cruise"
    t = link.video_gap + .01
    now += t
    _refresh_feedback(link, 11)  # Stale telemetry must not be the reason a subsequent cruise is blocked.
    if not immediate:
        link.update(_sample(link, 1, t, now - .05, "CRUISE"))
        assert link.target.mode == "hold"
        now += .1
        t += .1
    stop = _sample(link, 1 if immediate else 2, t, now - .05, "STOP")
    link.update(stop)
    assert link.target.mode == "estop"
    assert link.controller.poll(now).text == "AT+B1"
    link.controller.sent(now)
    now += .1
    # A stop must not cancel the interval in which a fresh cruise is still vetoed.
    link.update(_sample(link, stop.frame_idx + 1, t + .1, now - .05, "CRUISE"))
    assert link.target.mode == "hold"


@pytest.mark.parametrize("path", REPLAYS, ids=("recording", "cuda", "cloud", "board"))
def test_seeking_a_recording_cannot_trigger_an_emergency_command(path):
    link = _rolling_link(path, lambda: 10.)
    link.update(_sample(link, 0, 0., None, "WAIT"))
    link.update(_sample(link, 24, link.video_gap + .1, None, "STOP"))
    assert link.target.mode == "hold"
    assert link.controller.poll(10.).text == "AT+Y254"


@pytest.mark.parametrize("case", ["stale", "future", "unknown", "nan", "paused", "backward"])
def test_only_a_current_playing_exposure_can_override_the_gap_hold(case):
    link = _rolling_link(config.LIVE_VEHICLE_CONFIG, lambda: 10.)
    link.update(_sample(link, 1, 1., 9.8, "CRUISE"))
    stop = _sample(link, 2, 1.1 + link.video_gap, 9.95, "STOP")
    if case == "backward":
        stop = replace(stop, t_s=.9)
    invalid = {"stale": 9.99 - MAX_CAMERA_AGE_S, "future": 10.01, "unknown": None, "nan": float("nan")}
    if case in invalid:
        stop = replace(stop, lane_capture_time=invalid[case])
    link.update(stop, live=case != "paused")
    assert link.target.mode == "hold"
    assert link.controller.poll(10.).text == "AT+Y254"
