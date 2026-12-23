"""Generated fail-closed properties for CARLA startup, freshness and controls."""

from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "车载服务端"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.dynamic_run import lane_checks
from traffic.start import validate_state
from vserver import rules
from vserver.carla_adapter import (ProtocolState, apply_protocol_command, control_values,
                                  local_lane_throttle, steer_fraction, throttle_fraction)


def _ready_state(local_lane):
    return {
        "mode": "CARLA",
        "backend_ok": True,
        "local_lane": local_lane,
        "route_enabled": not local_lane,
        "route_available": not local_lane,
        "route_error": "",
        "watchdog_fired": False,
        "watchdog_count": 0,
        "collision_count": 0,
        "collision_latched": False,
        "gear": "N",
    }


@pytest.mark.parametrize("local_lane", [False, True])
def test_only_the_requested_carla_mode_passes_startup_preflight(local_lane):
    validate_state(_ready_state(local_lane), local_lane=local_lane)
    other = _ready_state(not local_lane)
    with pytest.raises(RuntimeError):
        validate_state(other, local_lane=local_lane)


@pytest.mark.parametrize("local_lane", [False, True])
@pytest.mark.parametrize("field,value", [
    ("mode", "other"), ("backend_ok", False), ("local_lane", None),
    ("route_enabled", None), ("route_error", "planner failed"),
    ("watchdog_fired", True), ("watchdog_count", 1), ("collision_count", 1),
    ("collision_latched", True), ("gear", "D"),
])
def test_any_unsafe_service_invariant_aborts_carla_preflight(local_lane, field, value):
    state = _ready_state(local_lane)
    state[field] = value
    with pytest.raises(RuntimeError):
        validate_state(state, local_lane=local_lane)


def test_missing_full_map_route_is_rejected_but_lane_mode_does_not_require_a_route():
    full = _ready_state(False)
    full["route_available"] = False
    with pytest.raises(RuntimeError, match="route planner"):
        validate_state(full, local_lane=False)
    validate_state(_ready_state(True), local_lane=True)


def test_lane_safety_accepts_exactly_fresh_camera_observations():
    status = "STA G=N CARLA=1 LANE=1 NAV=0 SER=SIM CTRL=NET UPPER=1 HIT=0 BLOCK=none FRAME=24"
    active = [{"last_reply": status}]
    fixed = {"mode": "cruise", "playing": True, "source": "steering_wheel_corridor"}
    # Boundary values are milliseconds because the GUI reports received frame age.
    for age in range(0, 1001):
        frame = {**fixed, "received_age_ms": age}
        problems = lane_checks(active, [frame])
        assert ("stale camera observation" not in problems) == (age <= 600)


@pytest.mark.parametrize("age", [None, -1, 600.001, 1000])
def test_missing_negative_and_overdue_camera_ages_fail_closed(age):
    status = "STA G=N CARLA=1 LANE=1 NAV=0 SER=SIM CTRL=NET UPPER=1 HIT=0 BLOCK=none FRAME=24"
    frame = {"mode": "slow", "playing": True, "source": "steering_wheel_corridor", "received_age_ms": age}
    assert "stale camera observation" in lane_checks([{"last_reply": status}], [frame])


def test_all_wire_throttle_values_stay_bounded_and_monotone_for_both_profiles():
    for active_min in (141, 170):
        outputs = [throttle_fraction(value, active_min=active_min) for value in range(256)]
        assert all(0. <= value <= .25 for value in outputs)
        assert all(left >= right for left, right in zip(outputs, outputs[1:]))
        assert outputs[254:] == [0., 0.]

    lane = [local_lane_throttle(value) for value in range(141, 256)]
    assert all(0. <= value <= .45 for value in lane)
    assert all(left >= right for left, right in zip(lane, lane[1:]))
    assert local_lane_throttle(200) == pytest.approx(.40)
    assert local_lane_throttle(216) == pytest.approx(.35)
    assert local_lane_throttle(254) == 0.


def test_simulated_controls_never_apply_throttle_outside_drive_or_reverse_without_brake():
    for gear in ("N", "D", "R"):
        for throttle in range(255):
            for brake in (0, 1, 127, 254):
                state = ProtocolState(gear=gear, throttle=throttle, brake=brake)
                actual = control_values(state, 0., local_lane=True)
                assert 0. <= actual["throttle"] <= .45
                assert 0. <= actual["brake"] <= 1.
                if gear == "N" or brake:
                    assert actual["throttle"] == 0.
                assert actual["reverse"] == (gear == "R")
                assert actual["gear"] == {"N": 0, "D": 1, "R": -1}[gear]


@pytest.mark.parametrize("throttle,brake,steer", [(value, value % 255, (value % 61) - 30)
                                                    for value in range(255)])
def test_emergency_stop_neutralizes_every_prior_control_combination(throttle, brake, steer):
    state = ProtocolState(gear=("N", "D", "R")[throttle % 3], throttle=throttle,
                          brake=brake, steer=steer, estopped=False)
    apply_protocol_command(state, rules.ESTOP, now=4.)
    controls = control_values(state, 4., local_lane=True)
    assert state.estopped
    assert (state.gear, state.throttle, state.brake, state.steer) == ("N", 254, 254, 0)
    assert (controls["gear"], controls["throttle"], controls["brake"], controls["steer"]) == (0, 0., 1., 0.)


def test_every_legal_steering_command_stays_in_range_and_reverses_carla_axis():
    values = [steer_fraction(signed) for signed in range(-30, 31)]
    assert all(-.70 <= value <= .70 for value in values)
    assert values[30] == 0.
    assert all(left == pytest.approx(-right) for left, right in zip(values[:30], reversed(values[31:])))
