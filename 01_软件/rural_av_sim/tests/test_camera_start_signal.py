"""A cold start must not consume an unconfirmed stop colour as clear road."""
from pathlib import Path

import pytest

from ruralav.config import LIVE_VEHICLE_CONFIG, carla_live_vehicle, load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, TrafficSignal
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_vehicle_link import fresh_camera_frame

CARLA = Path(__file__).resolve().parents[3] / "CARLA"
PROFILES = (None, LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
            CARLA / "client_vision.yaml", CARLA / "client_carla.yaml")


def setup_link(path, tmp_path):
    cfg = load_config(path)
    cfg["vehicle"]["transport"]["dry_run"] = True
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path, clock=lambda: 10.)
    link.connection = "dry_run"
    link.controller.motion = "braked"
    return link


def submit(link, i, raw, state="none", advice="CRUISE", *, age=0., stale=False,
           turning=False, kmh=None, live=True):
    carla = carla_live_vehicle(link.options)
    # Model distinct camera exposures, even on Windows where several calls
    # to time.monotonic() in a tight loop can return the same value.
    link.clock = lambda: 10. + i*.3
    if carla:
        link._consume_reply("STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 LANE=1 "
                            f"HIT=0 BLOCK=none FRAME={40+i} VTL=14", visible=True)
    speed = (float('nan') if carla else 10.) if kmh is None else kmh
    f = fresh_camera_frame(i, i*.3, advice, kmh=speed)
    f.lane_capture_time = link.clock() - .1
    f.prediction.speed_source = "unavailable" if carla else "live_operator"
    f.signal = TrafficSignal(raw_state=raw, state=state, observation_age_s=age, turning=turning)
    if stale:
        f.lane_capture_time -= 1.
    link.update(f, live=live)
    return link.target.mode


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("raw", ["red", "yellow"])
def test_unconfirmed_stop_light_blocks_start_until_fresh_confirmed_green(tmp_path, path, raw):
    link = setup_link(path, tmp_path)
    try:
        assert submit(link, 0, raw) == "hold"
        assert "灯" in link.target.reason
        assert submit(link, 1, "none") == "hold"
        assert submit(link, 2, "green") == "hold"
        assert submit(link, 3, "green", "green", age=.3) == "hold"
        assert submit(link, 4, "green", "green", stale=True) == "hold"
        assert submit(link, 5, "green", "green", live=False) == "hold"
        assert submit(link, 6, "none") == "hold"
        assert submit(link, 7, "green", "green", advice="WAIT") == "hold"
        assert submit(link, 8, "green", "green", advice="STOP") == "estop"
        assert submit(link, 9, "green", "green") == "cruise"
    finally:
        link.close()


def test_fresh_green_ignores_transient_stop_candidate_but_stale_green_still_blocks_start():
    fsm = AdvisoryFSM(load_config())
    road = RoadGeometry(status="ok")
    fresh_green_with_amber_candidate = TrafficSignal(
        state="green", raw_state="yellow", observation_age_s=0.)
    stale_green_with_red_candidate = TrafficSignal(
        state="green", raw_state="red", observation_age_s=.31)
    fresh_green = TrafficSignal(state="green", raw_state="green", observation_age_s=0.)
    fresh_green_with_red_candidate = TrafficSignal(
        state="green", raw_state="red", observation_age_s=0.)

    assert fsm.update(road, [], 0., True, fresh_green_with_amber_candidate, 0.).state == "CRUISE"
    assert fsm.update(road, [], .3, True, stale_green_with_red_candidate, 0.).state == "WAIT"
    assert fsm.update(road, [], .6, True, fresh_green_with_amber_candidate, 0.).state == "WAIT"
    assert fsm.update(road, [], .9, True, fresh_green, 0.).state == "CRUISE"
    assert fsm.update(road, [], 1.2, True, fresh_green_with_red_candidate, 0.).state == "WAIT"
    assert fsm.update(road, [], 1.5, True, fresh_green, 0.).state == "CRUISE"


def test_candidate_does_not_command_new_braking_in_motion_or_at_a_turn(tmp_path):
    link = setup_link(LIVE_VEHICLE_CONFIG, tmp_path)
    try:
        assert submit(link, 0, "yellow", turning=True) == "cruise"
        link.controller.motion = "rolling"
        assert submit(link, 1, "red", kmh=18.) == "cruise"
        assert submit(link, 2, "red", "red", advice="WAIT", kmh=18.) == "hold"
        assert submit(link, 3, "red", "red", advice="STOP", kmh=18.) == "estop"
    finally:
        link.close()


@pytest.mark.parametrize("path", PROFILES)
def test_continuous_amber_at_low_frame_rate_never_requests_a_start(tmp_path, path):
    # In the 8 s light9 stress replay, 26 consecutive yellow candidates
    # never reached four frames per 750 ms. The first two requests were WAIT.
    link = setup_link(path, tmp_path)
    try:
        for i in range(26):
            assert submit(link, i, "yellow", advice="WAIT" if i < 2 else "CRUISE") == "hold"
        assert submit(link, 26, "none") == "hold"
        assert submit(link, 27, "green", "green", turning=True) == "hold"
        assert submit(link, 28, "green", "green") == "cruise"
    finally:
        link.close()


@pytest.mark.parametrize("raw", ["red", "yellow"])
def test_stopped_advice_waits_for_current_confirmed_green_even_when_a_box_is_lost(raw):
    fsm = AdvisoryFSM(load_config())
    road = RoadGeometry(status="ok")
    signals = [TrafficSignal(raw_state=raw), TrafficSignal(), TrafficSignal(raw_state="green"),
               TrafficSignal(state="green", raw_state="green", observation_age_s=.28),
               TrafficSignal(state="green", raw_state="green", turning=True),
               TrafficSignal(state="green", raw_state="green")]
    assert [fsm.update(road, [], .3*i, True, s, 0.).state for i, s in enumerate(signals)] == [
        "WAIT", "WAIT", "WAIT", "WAIT", "WAIT", "CRUISE"]


def test_stop_candidate_cannot_brake_a_rolling_vehicle_or_override_an_emergency():
    fsm = AdvisoryFSM(load_config())
    road = RoadGeometry(status="ok")
    candidate = TrafficSignal(raw_state="red")
    assert fsm.update(road, [], 0., True, candidate, .5).state == "CRUISE"
    assert fsm.update(road, [], .2, True, TrafficSignal(raw_state="red", turning=True), 0.).state == "CRUISE"
    car = Obstacle(1, "car", .9, (240, 220, 340, 479), in_corridor=True, zone="truncated")
    assert fsm.update(road, [car], .4, True, candidate, 0.).state == "STOP"


@pytest.mark.parametrize("path", PROFILES)
def test_candidate_reported_while_already_waiting_cannot_be_lost_on_the_next_frame(tmp_path, path):
    link = setup_link(path, tmp_path)
    try:
        assert submit(link, 0, "red", advice="WAIT") == "hold"
        assert submit(link, 1, "none") == "hold"
        assert submit(link, 2, "green", "green") == "cruise"
    finally:
        link.close()
