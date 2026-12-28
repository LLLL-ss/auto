"""Frame diagnostics must distinguish perception waits from a veto at the vehicle link."""
import csv
import json
from dataclasses import replace

import pytest

from ruralav.config import load_config
from ruralav.types import RoadGuidanceOutput, TrafficLamp, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.camera_policy import CameraFeedback
from ruralav.vehicle.controller import DriveTarget
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport, SendResult
from test_vehicle_link import frame, fresh_camera_frame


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


def _rolling_link(tmp_path, clock):
    cfg = load_config()
    cfg["vehicle"]["live_camera"] = True
    link = VehicleLink(cfg, DryRunTransport(), clock=clock, log_dir=tmp_path)
    link.connection = "dry_run"
    link.set_auto(True)
    c = link.controller
    c.motion, c.gear, c.steer, c.throttle, c.brake = "rolling", "D", 0, 180, 0
    c.status_interval = 0.
    link._open_log()
    return link


def _camera_frame(i, captured, state="CRUISE", age=0.):
    f = fresh_camera_frame(i, i*.2, state, kmh=7.2)
    f.prediction.speed_source = "measured"
    f.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, restart_path_verified=True,
                                         observation_age_s=age)
    f.lane_capture_time = captured
    return f


def _dispatch(link, during_send=None, fail=False):
    """One actual link polling and send cycle with deterministic time, without a network or thread."""
    def send(command):
        link._stop = True
        if during_send:
            during_send()
        result = DryRunTransport.send(link.transport, command)
        return SendResult(False, error="test retry") if fail else result
    link._stop = False
    link.transport.send = send
    # Unexpectedly getting no command must fail instead of spinning forever.
    link._wake.wait = lambda *_: pytest.fail("Missing command")
    link._serve()
    return link.transport.sent[-1]


def _details(link, kind):
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        return [json.loads(r["detail"]) for r in csv.DictReader(stream) if r["event"] == kind]


@pytest.mark.parametrize("watchdog,age,feedback_ttl,first", [
    (1., .15, .45, ["vision"]), (.1, 0., .45, ["result_gap"]), (1., 0., .1, ["feedback"]),
    (.5, 0., .5, ["result_gap", "vision", "feedback"]),
])
def test_first_deadline_survives_a_later_speed_report_and_delayed_poll(tmp_path, watchdog, age,
                                                                      feedback_ttl, first):
    now = 10.
    link = _rolling_link(tmp_path, lambda: now)
    link.controller.watchdog = watchdog
    sample = CameraFeedback(7.2, "measured", now + feedback_ttl, observed_at=now - .2)
    link._camera_feedback = lambda _: sample
    with link._log_file:
        link.update(_camera_frame(1, 9.9, age=age))
        assert link.target.mode == "cruise"
        now = 10.55
        sample = CameraFeedback(7.2, "measured", 11., observed_at=10.5)
        assert _dispatch(link) == protocol.throttle(254)
    frame_detail, = _details(link, "FRAME")
    t = frame_detail["timing"]
    assert t["exposure_age_ms"] == 100 and t["feedback_age_ms"] == 200
    assert t["vision_remaining_ms"] == 500 - age*1000
    assert t["feedback_remaining_ms"] == feedback_ttl*1000
    assert t["target_remaining_ms"] == min(t["vision_remaining_ms"], t["feedback_remaining_ms"])
    stop, = _details(link, "STOP")
    assert stop["first"] and stop["trigger"]["first_expired"] == first
    assert stop["timing"]["watchdog_remaining_ms"] == watchdog*1000 - 550
    assert stop["timing"]["result_age_ms"] == 550 and stop["timing"]["feedback_age_ms"] == 750
    assert stop["timing"]["feedback_remaining_ms"] == feedback_ttl*1000 - 550
    assert not any(event[1] == "STOP" for event in link.events)


def test_frame_during_send_cannot_replace_first_stop_or_contaminate_next_start(tmp_path):
    now = 10.
    link = _rolling_link(tmp_path, lambda: now)
    with link._log_file:
        f = _camera_frame(515, 9.652)
        link.update(f)
        now = 10.10
        link.update(f)  # redraw, must not move the original deadline
        now = 10.26
        assert _dispatch(link, lambda: link.update(_camera_frame(516, 10.21))) == protocol.throttle(254)
        now = 10.40
        assert _dispatch(link) == protocol.brake(link.controller.hold_brake)
        now = 10.49
        link.update(_camera_frame(517, 10.39))
        now = 10.61
        link.update(_camera_frame(518, 10.57))
        assert _dispatch(link) == protocol.START
        now = 10.75
        link.update(_camera_frame(519, 10.72, "STOP"))
        assert _dispatch(link) == protocol.EMERGENCY_STOP
    release, brake, emergency = _details(link, "STOP")
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        assert [r["frame_idx"] for r in csv.DictReader(stream) if r["event"] == "STOP"] == ["515", "516", "519"]
    assert release["trigger"]["frame_idx"] == 515 and release["trigger"]["first_expired"] == ["vision"]
    assert release["timing"]["vision_remaining_ms"] == -8 and release["timing"]["feedback_age_ms"] is None
    assert brake["trigger"] == release["trigger"] and not brake["first"]
    assert brake["decision"]["frame_idx"] == 516 and brake["decision"]["cause"] == "hold"
    before, pending, held, ready, after = _details(link, "FRAME")
    assert before["result_interval_ms"] is None and pending["result_interval_ms"] == 260
    assert held["trigger"] == pending["trigger"] == release["trigger"] == ready["trigger"]
    assert "制动" in held["target_reason"] and after["trigger"] is None
    assert emergency["first"] and emergency["trigger"]["cause"] == "emergency"
    assert emergency["trigger"]["frame_idx"] == 519


def test_initial_brake_coast_and_tap_are_not_rolling_stops(tmp_path):
    link = _rolling_link(tmp_path, lambda: 10.)
    c = link.controller
    with link._log_file:
        c.motion = "unknown"
        assert _dispatch(link) == protocol.throttle(254)
        c.motion, c.throttle = "rolling", 180
        c.set_target(DriveTarget("coast", 0.), 11.)
        cmd = c.poll(11.)
        assert cmd == protocol.throttle(254) and link._stop_trace(cmd, 11.) is None
        c.sent(11.)
        c.tap_on_slow = True
        c.set_target(DriveTarget("slow", 0.), 12.)
        cmd = c.poll(12.)
        assert cmd is protocol.TAP_BRAKE and link._stop_trace(cmd, 12.) is None
    assert not _details(link, "STOP")


def test_retry_retains_initial_veto_and_distinguishes_failed_send(tmp_path):
    now = 10.
    link = _rolling_link(tmp_path, lambda: now)
    link.controller.throttle = 254
    with link._log_file:
        link.update(_camera_frame(1, 9.98, "WAIT"))
        assert _dispatch(link, fail=True) == protocol.brake(link.controller.hold_brake)
        now += link.controller.retry + .1
        link.update(_camera_frame(2, now - .01))
        assert _dispatch(link) == protocol.brake(link.controller.hold_brake)
    failed, retry = _details(link, "STOP")
    assert failed["first"] and not retry["first"]
    assert retry["trigger"] == failed["trigger"] and failed["trigger"]["cause"] == "hold"
    with link.log_path.open(encoding="utf-8-sig", newline="") as stream:
        assert [r["ok"] for r in csv.DictReader(stream) if r["event"] == "STOP"] == ["0", "1"]


def test_nonfinite_exposure_cannot_break_stop_log(tmp_path):
    link = _rolling_link(tmp_path, lambda: 10.)
    with link._log_file:
        link.update(_camera_frame(1, float("nan"), "STOP", age=float("inf")))
        assert _dispatch(link) == protocol.EMERGENCY_STOP
    stop, = _details(link, "STOP")
    assert stop["timing"]["exposure_age_ms"] is None and stop["timing"]["vision_remaining_ms"] is None


@pytest.mark.parametrize("profile", ["client_vision.yaml", "client_lane.yaml", "client_carla.yaml"])
def test_stale_speed_is_visible_without_revalidating_it(profile, tmp_path):
    from pathlib import Path
    from ruralav.vehicle.carla_status import MAX_LANE_STATUS_AGE_S

    now = 10.
    path = Path(__file__).resolve().parents[3] / "09_模拟软件" / "CARLA" / profile
    link = VehicleLink(load_config(path), DryRunTransport(), clock=lambda: now, log_dir=tmp_path)
    reply = ("STA G=D Y=200 X=0 T=M V=7.2 SER=SIM UPPER=1 CTRL=NET "
             "CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=40 VTL=14")
    link._consume_reply(reply, visible=False)
    link.set_auto(True)
    link.controller.motion, link.controller.throttle = "rolling", 180
    link._open_log()
    with link._log_file:
        now += MAX_LANE_STATUS_AGE_S + .04
        f = _camera_frame(10, now - .1)
        f.prediction.speed_source = "carla_telemetry"
        assert link.update(f).mode == "hold"
        assert link._camera_feedback(now).valid_until is None
        assert _dispatch(link) == protocol.throttle(254)
    detail, = _details(link, "FRAME")
    assert detail["timing"]["feedback_remaining_ms"] == -40
    assert detail["timing"]["feedback_veto"] == detail["target_reason"]
    assert detail["timing"]["target_remaining_ms"] is None
    stop, = _details(link, "STOP")
    assert stop["trigger"]["cause"] == "hold" and not stop["trigger"]["first_expired"]
