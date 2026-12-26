"""Replay only. No socket, physical device, CARLA process or controller thread."""
import json
import math
from pathlib import Path

import pytest

from ruralav import config, live
from ruralav.speed import SpeedSource
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput
from ruralav.vehicle.carla_status import MAX_LANE_STATUS_AGE_S
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport

SIM = Path(__file__).resolve().parents[3] / "09_模拟软件" / "CARLA"
CLIENTS = ("client_vision.yaml", "client_lane.yaml", "client_carla.yaml")
CARLA = ("STA G=D Y=200 X=0 T=M V=7.2 SER=SIM UPPER=1 CTRL=NET "
         "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=40 VTL=14")


@pytest.mark.parametrize("path", [None, config.LIVE_VEHICLE_CONFIG])
@pytest.mark.parametrize("reply", [
    "STA G=D Y=200 X=0 T=M SER=OK UPPER=1 CTRL=NET MOTION=rolling STAMP=8",
    "STA G=D Y=200 X=0 T=M V=7.2",
    "STA G=D Y=200 X=0 T=M V=7.2 SER=OK STAMP=8",
    "160BrakePressure\r\n30SteeringWheel",
    CARLA,
])
def test_unverified_replies_do_not_supply_physical_vehicle_speed(path, reply, tmp_path):
    cfg = live.live_config(config.load_config(path), {"speed_kmh": None})
    speed = SpeedSource(cfg)
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: 1., log_dir=tmp_path)
    link._consume_reply(reply, visible=False)
    link._sync_server_snapshot({"stamp": 9, "vehicle": {"motion": "rolling", "throttle": 200, "speed_kmh": 7.2}})
    assert link._camera_feedback(1.) is None
    speed.set_carla_speed(7.2, 40)
    sample = speed.sample_at(1.)
    assert math.isnan(sample.mps) and sample.source == "unavailable" and sample.key is None
    speed.set_live_kmh(7.2)
    assert speed.sample_at(1.1) == (2., "live_operator", None)
    assert link._camera_feedback(1.1) is None


@pytest.mark.parametrize("profile", CLIENTS)
def test_replaying_last_camera_frame_after_link_loss_cannot_restore_feedback(profile, tmp_path):
    now = 1.
    cfg = live.live_config(config.load_config(SIM / profile), {})
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: now, log_dir=tmp_path)
    link._consume_reply(CARLA, visible=False)
    first = link._camera_feedback(now)
    assert first.speed_kmh == 7.2 and first.source == "carla_telemetry"
    assert first.valid_until == now + MAX_LANE_STATUS_AGE_S
    now += .1
    link._consume_reply(CARLA, visible=False)
    assert link._camera_feedback(now).valid_until == first.valid_until
    link._down("lost", "offline replay")
    now += .1
    for frame in (40, 39, 40):
        link._consume_reply(CARLA.replace("FRAME=40", f"FRAME={frame}"), visible=False)
        assert link._camera_feedback(now).veto
        assert link.snapshot()["lane_status_age_s"] is None
    now += .1
    link._consume_reply(CARLA.replace("FRAME=40", "FRAME=41").replace("V=7.2", "V=0"), visible=False)
    assert link._camera_feedback(now).speed_kmh == 0.
    now += MAX_LANE_STATUS_AGE_S + .01
    assert link._camera_feedback(now).veto


@pytest.mark.parametrize("path,origin", [(config.LIVE_VEHICLE_CONFIG, "live_operator"),
                                         (SIM / CLIENTS[0], "carla_telemetry")])
def test_frame_log_keeps_speed_provenance_even_for_identical_values(path, origin, tmp_path):
    cfg = live.live_config(config.load_config(path), {"speed_kmh": 7.2})
    speed = SpeedSource(cfg)
    speed.set_carla_speed(7.2, 40)
    sample = speed.sample_at(0.)
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput())
    result.prediction.raw_speed_mps = sample.mps
    result.prediction.speed_source = sample.source
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path)
    detail = json.loads(link._frame_detail(result))
    assert detail["speed_mps"] == 2.
    assert detail["speed_source"] == origin


@pytest.mark.parametrize("color", ["red", "yellow"])
@pytest.mark.parametrize("reply", [CARLA, "STA G=D Y=200 X=0 T=M V=7.2 SER=OK STAMP=8"])
def test_operator_input_cannot_enable_a_rolling_light_approach(color, reply, tmp_path):
    from ruralav.types import RoadGuidanceOutput, StopTarget, TrafficSignal
    from test_vehicle_link import fresh_camera_frame

    cfg = live.live_config(config.load_config(config.LIVE_VEHICLE_CONFIG), {"speed_kmh": 7.2})
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: 1., log_dir=tmp_path)
    link._consume_reply(reply, visible=False)
    link.controller.motion = "rolling"
    result = fresh_camera_frame(1, .1, "SLOW", kmh=7.2)
    result.lane_capture_time = 1.
    result.calibrated = True
    sample = SpeedSource(cfg).sample_at(.1)
    result.prediction.raw_speed_mps = sample.mps
    result.prediction.speed_source = sample.source
    result.signal = TrafficSignal(state=color, raw_state=color, stop_measured=True,
                                  stop=StopTarget("stop_line", 10.))
    result.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, polygon_ground=[(1., 0.)])
    link.update(result)
    assert link.target.mode == "hold" and "缺少实测车速" in link.target.reason
    assert not link.transport.sent


@pytest.mark.parametrize("reply", [
    CARLA.replace("V=7.2", "V=nan"), CARLA.replace("V=7.2", "V=-1"),
    CARLA + " V=0", CARLA.replace("SER=SIM", "SER=OK"),
    CARLA.replace("VTL=14", ""), CARLA.replace("FRAME=40", "FRAME=39"),
])
def test_inconsistent_report_breaks_measurement_continuity(reply, tmp_path):
    cfg = live.live_config(config.load_config(SIM / CLIENTS[0]), {})
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: 1., log_dir=tmp_path)
    link._consume_reply(CARLA, visible=False)
    assert link._camera_feedback(1.).speed_kmh == 7.2
    for report in (reply, CARLA):
        link._consume_reply(report, visible=False)
        assert link._camera_feedback(1.).veto
        assert link.snapshot()["lane_status_age_s"] is None
