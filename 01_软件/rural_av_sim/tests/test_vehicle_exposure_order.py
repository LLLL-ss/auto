"""A new frame ID on an old camera exposure cannot cancel a stop."""
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.types import RoadGuidanceOutput
from ruralav.vehicle import protocol
from test_camera_stop_stability import PROFILES
from test_recovery_link_road_loss import camera_link
from test_vehicle_link import fresh_camera_frame


def submit(link, idx, state, captured):
    # Analysis timestamps increase even if exposures arrive out of order.
    result = fresh_camera_frame(idx, idx / 20., state, angle=0., kmh=7.)
    result.prediction.speed_source = "carla_telemetry" if carla_live_vehicle(link.options) else "live_operator"
    result.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, restart_path_verified=True)
    result.lane_capture_time = captured
    link.update(result)


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("capture", [9.85, 9.90])
@pytest.mark.parametrize("motion", ["braked", "rolling"])
def test_old_clear_result_cannot_cancel_wait(path, capture, motion, tmp_path):
    link = camera_link(path, tmp_path, motion, speed=7.)
    c = link.controller
    c.status_interval = 0.
    c.throttle, c.brake = (254, 200) if motion == "braked" else (180, 0)

    submit(link, 1, "WAIT", 9.90)
    assert link.target.mode == "hold"
    submit(link, 2, "CRUISE", capture)
    if motion == "rolling":
        assert c.poll(10.) == protocol.throttle(254)
        c.sent(10.)
        assert c.poll(10. + c.command_interval) == protocol.brake(c.hold_brake)
    else:
        assert c.poll(10.) is None
    assert link.target.mode == "hold"
    if motion == "braked":
        submit(link, 3, "CRUISE", 9.95)
        assert c.poll(10.) is protocol.START


@pytest.mark.parametrize("path", PROFILES)
def test_reanalysis_can_still_escalate_wait_to_emergency(path, tmp_path):
    link = camera_link(path, tmp_path, "rolling", speed=7.)
    submit(link, 1, "WAIT", 9.90)
    submit(link, 2, "STOP", 9.90)
    assert link.controller.poll(10.) is protocol.EMERGENCY_STOP
