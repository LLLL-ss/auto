"""Check the observations and actuator gates at the boundaries of camera planning."""
import math
from pathlib import Path

import pytest

from ruralav import config, live
from ruralav import pipeline  # noqa: F401  Load PyTorch DLLs before Qt on Windows.
from ruralav.gui.vehicle_panel import VehicleWindow, _fresh_carla_status, carla_display_result, carla_route_text
from ruralav.gui.worker import update_carla_speed
from ruralav.speed import SpeedSource
from ruralav.types import Advisory, FrameResult, RoadGeometry, SteeringOutput
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_vehicle_link import fresh_camera_frame


CARLA = Path(__file__).resolve().parents[3] / "CARLA"
SIM_PROFILES = tuple(CARLA / name for name in ("client_vision.yaml", "client_lane.yaml", "client_carla.yaml"))


@pytest.mark.parametrize("profile", SIM_PROFILES, ids=lambda path: path.stem)
def test_repeated_status_reply_cannot_refresh_a_frozen_camera_speed(profile, tmp_path):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 12.})
    speed = SpeedSource(cfg)
    now = 1.
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: now, log_dir=tmp_path)

    def receive(frame, kmh):
        link._consume_reply(f"STA G=D Y=200 X=0 T=M V={kmh} SER=SIM UPPER=1 CTRL=NET "
                            f"CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME={frame} VTL=14", visible=False)
        update_carla_speed(speed, link.snapshot())
        return speed.observed_at(now)

    try:
        assert receive(170, 7.2) == (2., "carla_telemetry")
        link.set_auto(True)
        frame = fresh_camera_frame(1, .1, "CRUISE", kmh=7.2)
        frame.lane_capture_time = now
        frame.prediction.speed_source = "carla_telemetry"
        frame.advisory.reason = "前方畅通"
        link.update(frame)
        assert link.target.mode == "cruise"
        now += .95
        # The network heartbeat is new but the measured frame hasn't advanced.
        value, origin = receive(170, 7.2)
        assert link.snapshot()["report_stale"]
        assert origin == "unavailable" and math.isnan(value)
        assert speed.observation_key_at(now) is None
        display = carla_display_result(frame, link.snapshot())
        assert math.isnan(display.carla_speed_kmh) and display.advisory.tip_level == "stop"
        assert frame.advisory.reason not in display.advisory.tip
        now += .1
        assert receive(171, 0.) == (0., "carla_telemetry")
        assert speed.observation_key_at(now) == 171
    finally:
        link.close()


def test_legacy_navigation_reply_remains_display_only_without_a_camera_clock():
    speed = SpeedSource(live.live_config(config.load_config(CARLA / "client_carla.yaml"), {}))
    snapshot = dict(usable=True, carla_navigation=True, reply_age_s=1., lane_status_age_s=None,
                    last_reply="STA CARLA=1 NAV=1 VTL=14 WH=2.5 V=9. HIT=0 GUIDE=3 FRAME=49 BLOCK=none")
    status, _, expired = _fresh_carla_status(snapshot)
    assert not expired and status.wheel_deg == 2.5
    update_carla_speed(speed, snapshot)
    assert speed.observed_at(1.)[1] == "unavailable"
    snapshot["reply_age_s"] = 3.
    status, _, expired = _fresh_carla_status(snapshot)
    assert expired and status is None


def test_legacy_navigation_reply_during_camera_control_shows_the_hold_not_a_route_command(tmp_path):
    cfg = config.load_config(CARLA / "client_carla.yaml")
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: 4., log_dir=tmp_path)
    try:
        status = "STA G=D Y=200 X=0 T=M V=7 SER=SIM UPPER=1 CTRL=NET CARLA=1 HIT=0 BLOCK=none VTL=14 "
        link._consume_reply(status + "NAV=0 LANE=1 FRAME=29", visible=False)
        link.set_auto(True)
        frame = fresh_camera_frame(1, .1, "CRUISE", kmh=7.)
        frame.lane_capture_time = 4.
        frame.prediction.speed_source = "carla_telemetry"
        link.update(frame)
        assert link.target.mode == "cruise"
        link._consume_reply(status + "NAV=1 GUIDE=2 FRAME=30", visible=False)
        snapshot = link.snapshot()
        assert snapshot["mode"] == "hold" and snapshot["steer_target"] is None
        assert snapshot["reason"] in carla_route_text(snapshot)
        assert "AT+TL2" not in carla_route_text(snapshot)
        assert carla_display_result(frame, snapshot).advisory.tip_level == "stop"
        assert snapshot["reason"] in VehicleWindow._summary(snapshot, frame_status="视频帧 1")
    finally:
        link.close()


@pytest.mark.parametrize("profile", SIM_PROFILES, ids=lambda path: path.stem)
@pytest.mark.parametrize("invalid", [{"control_api_host": "192.0.2.1"}, {"control_api_port": 8090}])
def test_simulator_control_api_cannot_be_redirected_to_another_vehicle(profile, invalid):
    valid = {"control_api_host": "127.0.0.1", "control_api_port": 28090}
    config.load_config(profile, overrides={"vehicle": {"transport": valid}})
    with pytest.raises(config.ConfigError):
        config.load_config(profile, overrides={"vehicle": {"transport": invalid}})
    # A real camera may use a separate chassis service. No connection is opened.
    config.load_config(config.LIVE_VEHICLE_CONFIG, overrides={"vehicle": {"transport": invalid}})


@pytest.mark.parametrize("profile", SIM_PROFILES, ids=lambda path: path.stem)
def test_camera_only_report_shows_the_actual_wait_reason_and_severity(profile, tmp_path):
    link = VehicleLink(config.load_config(profile), DryRunTransport(), clock=lambda: 10., log_dir=tmp_path)
    try:
        link._consume_reply("STA G=D Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET "
                            "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=170 VTL=14", visible=False)
        link.set_auto(True)
        advice = Advisory("WAIT", "红灯，停止线前等待", tip="等待绿灯", tip_level="stop")
        frame = FrameResult(1, .1, RoadGeometry(), SteeringOutput(), advisory=advice, lane_capture_time=10.)
        link.update(frame)
        snapshot = link.snapshot()
        assert snapshot["engaged"] and snapshot["mode"] == "hold"
        assert snapshot["reason"] in carla_route_text(snapshot)
        display = carla_display_result(frame, snapshot)
        assert display.advisory.tip_level == "stop"
        assert advice.reason in display.advisory.tip or advice.tip in display.advisory.tip
    finally:
        link.close()
