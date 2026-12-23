"""Interleave camera and sender events without a live transport."""
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.types import TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.link import MAX_CAMERA_AGE_S
from test_camera_stop_stability import PROFILES
from test_recovery_link_road_loss import camera_link, report
from test_shared_drive_reengagement import issue, submit


def rolling_query(path, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=7.2)
    c = link.controller
    c.throttle = c.throttle_for['cruise']
    submit(link, 10., 9.95, kmh=7.2)
    link.query_status()
    assert c.poll(10.36) is protocol.STATUS
    return link


def stop_during_query(path, tmp_path):
    link = rolling_query(path, tmp_path)
    # A fresh emergency arrives after a camera gap. The next picture is
    # withheld for the gap interval while the query is still being sent.
    submit(link, 11.10, 11.05, state='STOP', kmh=7.2)
    assert link.target.mode == 'estop'
    submit(link, 11.22, 11.17, kmh=7.2)
    assert link.target.mode == 'hold'
    return link


@pytest.mark.parametrize('path', PROFILES)
def test_query_cannot_erase_a_stop_or_start_the_clearance_timer(path, tmp_path):
    link = stop_during_query(path, tmp_path)
    c = link.controller
    c.sent(11.25)
    assert issue(c, 11.25) is protocol.EMERGENCY_STOP
    assert c.engaged and not c.estop_latched
    measured = carla_live_vehicle(link.options)
    actions = []
    for tick in range(1, 49):
        now = 11.25 + tick / 8.
        link.clock = lambda: now
        if measured:
            report(link, 0., tick=40 + tick)
        if tick >= 12:
            submit(link, now, now - .05, kmh=0. if measured else 7.2)
        cmd = issue(c, now)
        if cmd:
            actions.append((now, cmd))
    assert [cmd for _, cmd in actions if cmd.kind in ('gear', 'start')] == [
        protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START]
    assert next(t for t, cmd in actions if cmd is protocol.GEAR_NEUTRAL) >= 12.75 + c.resume_delay
    assert c.motion == 'rolling'


@pytest.mark.parametrize('green_before_brake', [True, False])
def test_lamp_seen_while_stop_is_pending_can_veto_but_not_authorize_restart(tmp_path, green_before_brake):
    link = rolling_query(None, tmp_path)
    c = link.controller
    red = TrafficSignal(state='red', raw_state='red')
    green = TrafficSignal(state='green', raw_state='green')
    submit(link, 10.46, 10.41, red if green_before_brake else None, state='STOP')
    submit(link, 10.58, 10.53, green if green_before_brake else TrafficSignal(raw_state='red'))
    c.sent(10.61)
    assert issue(c, 10.61) is protocol.EMERGENCY_STOP
    for tick in range(1, 25):
        now = 10.61 + tick / 8.
        submit(link, now, now - .05)
        assert link.target.mode == 'hold'
        assert issue(c, now) in (None, protocol.EMERGENCY_STOP)
    submit(link, 13.75, 13.70, green)
    assert issue(c, 13.75) is protocol.GEAR_NEUTRAL


def test_superseded_stop_keeps_its_original_capture_deadline(tmp_path):
    link = stop_during_query(None, tmp_path)
    c = link.controller
    end = 11.05 + MAX_CAMERA_AGE_S + .01
    c.sent(end)
    assert issue(c, end) is None
    assert issue(c, end + .11) == protocol.throttle(254)
    assert issue(c, end + .22) == protocol.brake(200)


def test_pending_camera_stop_does_not_cross_a_manual_takeover(tmp_path):
    link = stop_during_query(None, tmp_path)
    c = link.controller
    c.take_over(11.23)
    c.sent(11.25)
    assert issue(c, 11.25) is None and c.remote
    c.engage(11.26)
    assert issue(c, 11.36) == protocol.throttle(254)
