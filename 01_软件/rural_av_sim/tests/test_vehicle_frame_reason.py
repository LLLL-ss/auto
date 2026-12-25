"""Frame diagnostics must distinguish perception waits from a veto at the vehicle link."""
import csv
import json
from dataclasses import replace

import pytest

from ruralav.config import load_config
from ruralav.types import RoadGuidanceOutput, TrafficLamp, TrafficSignal
from ruralav.vehicle.controller import DriveTarget
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_vehicle_link import frame


@pytest.mark.parametrize("precision", [False, True])
def test_frame_detail_reports_visual_wait_and_current_route_without_extra_columns(tmp_path, precision):
    cfg = load_config()
    cfg["vehicle"]["log"].update(precision_columns=precision, frame_rows=True)
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path)
    result = frame(12, .5, "WAIT", valid=False)
    result.advisory.reason = "疑似左侧路口，前方路线未确认"
    result.signal = TrafficSignal(state="none", raw_state="yellow", note="unrelated signal metadata")
    result.road_guidance = RoadGuidanceOutput(source="painted_lane", display_source="old_overlay",
                                               reason='疑似左侧路口, 等待确认"直行"')
    link._open_log()
    with link._log_file:
        link.update(result)
        link.update(result)  # A redraw must not create a second diagnostic row.
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert len(row) == (21 if precision else 13) and None not in row
    assert (row["event"], row["advisory"], row["mode"]) == ("FRAME", "WAIT", "hold")
    assert row["detail"] and "unrelated signal metadata" not in row["detail"]
    detail = json.loads(row["detail"])
    assert detail["advisory_reason"] == "疑似左侧路口，前方路线未确认"
    assert detail["target_reason"] == "停车等待"
    assert (detail["signal_state"], detail["signal_raw_state"]) == ("none", "yellow")
    assert detail["start_signal_pending"] is True
    assert detail["guidance_source"] == "painted_lane"
    assert detail["guidance_reason"] == '疑似左侧路口, 等待确认"直行"'
    assert not link.events and not link.transport.sent


def test_frame_detail_tracks_start_veto_after_lamp_disappears_and_release_on_green(tmp_path):
    link = VehicleLink(load_config(), DryRunTransport(), log_dir=tmp_path)
    waiting = frame(1, .1, "WAIT")
    waiting.signal = TrafficSignal(raw_state="red")
    clear = frame(2, .2, angle=30.)
    clear.steering_wheel_turn = replace(clear.steering_wheel_turn, direction="left")
    released = frame(3, .3, angle=30.)
    released.signal = TrafficSignal(state="green", raw_state="green")
    link._open_log()
    with link._log_file:
        for result in (waiting, clear, released):
            link.update(result)
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        _, held, go = csv.DictReader(stream)
    assert (held["advisory"], held["mode"], go["mode"]) == ("CRUISE", "hold", "cruise")
    assert held["detail"] and go["detail"]
    veto, release = json.loads(held["detail"]), json.loads(go["detail"])
    assert veto["start_signal_pending"] is True and "绿灯" in veto["target_reason"]
    assert not veto["signal_state"] and not veto["guidance_source"]
    assert veto["steer_direction"] == "left"
    assert release["start_signal_pending"] is False and release["signal_state"] == "green"


def test_late_unconfirmed_red_after_an_unrelated_stop_does_not_latch_start_veto():
    """A weak red pixel seen long after an obstacle stop is not a confirmed signal stop."""
    link = VehicleLink(load_config(), DryRunTransport(), clock=lambda: 20.)
    link.controller.motion = "braked"
    link.controller.gear = "D"
    link.controller.last_rolling_brake_at = 10.
    result = frame(4, .4, "SLOW", kmh=0.)
    result.signal = TrafficSignal(state="none", raw_state="red")
    target = DriveTarget("hold", None, "停车后等待本帧近处路面确认")

    gated = link._guard_start_signal(result, target, False, 20., True)

    assert gated == target
    assert link._start_signal_pending is False


def test_weak_single_amber_box_after_obstacle_stop_does_not_latch_start_veto():
    """A low-score, unresolved yellow box without a stop target is not a signal stop."""
    link = VehicleLink(load_config(), DryRunTransport(), clock=lambda: 20.)
    link.connection = "dry_run"
    link.controller.motion = "braked"
    link.controller.gear = "D"
    link.controller.last_rolling_brake_at = 19.8
    result = frame(5, .5, "SLOW", kmh=0.)
    result.signal = TrafficSignal(
        state="none", raw_state="yellow",
        lamps=[TrafficLamp((301, 204, 307, 218), .242, "yellow", "unknown", True, 9.)])
    target = DriveTarget("hold", None, "等待制动指令发出后的新画面")

    gated = link._guard_start_signal(result, target, False, 20., True)

    assert gated == target
    assert link._start_signal_pending is False


def test_non_text_diagnostic_cannot_interrupt_an_emergency_target(tmp_path):
    link = VehicleLink(load_config(), DryRunTransport(), log_dir=tmp_path)
    result = frame(1, .1, "STOP", valid=False)
    result.road_guidance = RoadGuidanceOutput(reason=b"unexpected raw buffer")
    link._open_log()
    with link._log_file:
        link.update(result)
    assert link.target.mode == "estop"
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["mode"] == "estop" and not json.loads(row["detail"])["guidance_reason"]


def test_standstill_log_distinguishes_unknown_preview_from_zero_speed(tmp_path):
    link = VehicleLink(load_config(), DryRunTransport(), log_dir=tmp_path)
    result = frame(42, 5., 'WAIT', valid=False, kmh=0.)
    result.road_guidance = RoadGuidanceOutput(valid=True, target_x_m=6.75, target_y_m=-.12, speed_mps=0.)
    result.steering_wheel_turn = replace(result.steering_wheel_turn, note='车头路面待确认')
    detail = json.loads(link._frame_detail(result))
    assert detail['guidance_speed_mps'] == 0.
    assert (detail['target_x_m'], detail['target_y_m']) == (6.75, -.12)
    assert detail['steer_note'] == '车头路面待确认'
    result.road_guidance = RoadGuidanceOutput()
    detail = json.loads(link._frame_detail(result))
    assert detail['guidance_speed_mps'] is None and detail['target_x_m'] is None
