"""The same stop and release decision for every camera configuration."""
from dataclasses import replace
import math

import pytest

from ruralav.planning.advisory import AdvisoryFSM, pending_start_signal
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import DriveTarget, VehicleController
from test_camera_stop_stability import PROFILES, profile


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('speed', [0., 2.3])
def test_unresolved_signal_requires_current_green_even_after_occlusion(path, speed):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    conflict = TrafficSignal(state='unknown', raw_state='unknown')
    assert fsm.update(road, [], 1., True, conflict, speed).state == 'WAIT'
    green = TrafficSignal(state='green', raw_state='green')
    # A missed lamp can outlast the normal eight-frame blocker clearance.
    for i, signal in enumerate([TrafficSignal()] * 10 + [replace(green, turning=True),
                                replace(green, observation_age_s=.25), replace(green, raw_state='none')], 1):
        assert fsm.update(road, [], 1.+i*.15, True, signal, 0.).state == 'WAIT'
    assert fsm.update(road, [], 2.95, True, green, 0.).state == 'WAIT'  # duplicate exposure
    assert fsm.update(road, [], 3.10, True, green, 0.).state == 'CRUISE'


@pytest.mark.parametrize('path', PROFILES)
def test_current_confirmed_green_resolves_unknown_without_extra_wait(path):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    unknown = TrafficSignal(state='unknown', raw_state='unknown')
    green = TrafficSignal(state='green', raw_state='green')
    assert fsm.update(road, [], 0., True, unknown, 0.).state == 'WAIT'
    assert fsm.update(road, [], .2, True, green, 0.).state == 'CRUISE'


def test_unconfirmed_start_candidate_expires_after_fresh_clear_frames():
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    candidate = TrafficSignal(state='none', raw_state='yellow')
    clear = TrafficSignal(state='none', raw_state='none')
    assert fsm.update(road, [], 0., True, candidate, 0.).state == 'WAIT'
    for i in range(1, fsm.release):
        assert fsm.update(road, [], .3 * i, True, clear, 0.).state == 'WAIT'
    assert fsm.update(road, [], .3 * fsm.release, True, clear, 0.).state == 'CRUISE'


def test_confirmed_red_does_not_expire_when_the_lamp_leaves_the_frame():
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    red = TrafficSignal(state='red', raw_state='red')
    clear = TrafficSignal(state='none', raw_state='none')
    assert fsm.update(road, [], 0., True, red, 0.).state == 'WAIT'
    for i in range(1, fsm.release + 2):
        assert fsm.update(road, [], .3 * i, True, clear, 0.).state == 'WAIT'


@pytest.mark.parametrize('state', ['red', 'yellow', 'unknown'])
def test_confirmed_stop_during_braking_latches_even_when_raw_color_is_lost(state):
    signal = TrafficSignal(state=state, raw_state='none', observation_age_s=.12)
    assert pending_start_signal(signal, False, stopped=True)
    assert not pending_start_signal(signal, False, stopped=False)
    assert not pending_start_signal(replace(signal, turning=True), False, stopped=True)
    assert not pending_start_signal(replace(signal, enabled=False), False, stopped=True)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('color', ['red', 'yellow'])
@pytest.mark.parametrize('interruption', ['pedestrian', 'opening'])
def test_interrupted_approach_waits_for_green_after_the_path_clears(path, color, interruption):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    light = TrafficSignal(state=color, raw_state=color, stop=StopTarget('stop_line', 9.), stop_measured=True)
    assert fsm.update(road, [], 0., True, light, 2., corridor_verified=True).state == 'SLOW'
    # An independent hazard forces a stop before reaching the line. The
    # signal then disappears from view during the brake stroke.
    person = Obstacle(4, 'person', .95, (300., 198., 349., 479.), in_corridor=True, zone='truncated')
    blocked = interruption == 'pedestrian'
    advice = fsm.update(road, [person] if blocked else [], .15, True, light, 2.,
                        corridor_verified=True, opening='' if blocked else '左')
    assert advice.state == ('STOP' if blocked else 'WAIT')
    for i in range(2, 14):
        signal = TrafficSignal()
        assert fsm.update(road, [], i*.15, True, signal, 0.).state in ('STOP', 'WAIT')
    green = TrafficSignal(state='green', raw_state='green')
    assert fsm.update(road, [], 2.10, True, green, 0.).state == 'CRUISE'


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('braking', [True, False])
def test_stop_and_restart_use_the_first_allowed_command_slot(path, braking):
    controller = VehicleController(profile(path)['vehicle'])
    controller.engage(9.)
    controller.motion = 'rolling' if braking else 'braked'
    controller.gear, controller.steer = 'D', 0
    controller.throttle = 185 if braking else 254
    controller.set_target(DriveTarget('hold'), 10.)
    first = controller.poll(10.)
    assert first == (protocol.throttle(254) if braking else protocol.STATUS_POLL)
    controller.sent(10.)
    if not braking:
        controller.set_target(DriveTarget('cruise', 0., valid_until=10.1), 10.05)
    # No tolerance is needed. Just before the deadline is still too early.
    assert controller.poll(math.nextafter(10.1, 0.)) is None
    assert controller.poll(10.1) == (protocol.brake(200) if braking else protocol.START)


@pytest.mark.parametrize('gear,first,second', [('?', protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE),
                                                ('N', protocol.GEAR_DRIVE, protocol.START)])
def test_restart_respects_the_exact_gear_and_start_deadlines(gear, first, second):
    controller = VehicleController(profile(None)['vehicle'])
    controller.engage(9.)
    controller.motion, controller.gear, controller.steer = 'braked', gear, 0
    controller.set_target(DriveTarget('cruise', 0.), 10.)
    assert controller.poll(10.) is first
    controller.sent(10.)
    controller.set_target(DriveTarget('cruise', 0.), 10.5)
    assert controller.poll(math.nextafter(10.6, 0.)) is None
    assert controller.poll(10.6) is second
