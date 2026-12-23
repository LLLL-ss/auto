"""Offline regression cases for the simulated MKZ's cornering controls."""
import math
from types import SimpleNamespace as NS

import pytest

from vserver import rules
from vserver.carla_adapter import ProtocolState, apply_protocol_command, control_values
from vserver.carla_curves import BendLimit


def arc(radius, spacing=1., straight=0.):
    """An arc on an initially straight road, crossing the +/-180 heading seam."""
    for index in range(48):
        s = index * spacing
        angle = max(0., s - straight) / radius
        loc = NS(x=min(s, straight) + radius * math.sin(angle), y=radius * (1. - math.cos(angle)))
        rot = NS(yaw=(179. + math.degrees(angle)) % 360. - 180.)
        yield NS(transform=NS(location=loc, rotation=rot)), None


def test_braking_is_independent_of_lane_sampling_and_begins_before_the_bend():
    # A 10 m radius at the simulator's 1.2 m/s² lateral acceleration budget
    # gives about 12.5 km/h regardless of how finely the road was sampled.
    for spacing in (.5, 1., 2.):
        bend = BendLimit()
        target = bend.target(32., arc(10., spacing, straight=10.), 30.)
        assert target == pytest.approx(12.47, abs=.15)
        control = NS(throttle=.75, brake=0., steer=0.)
        bend.apply(control, 30.)
        assert control.throttle == 0. and control.brake > 0.
        # Braking shortens the time-based preview. Do not lose the same turn.
        for _ in range(10):
            assert bend.target(32., arc(10., spacing, straight=8.), 8.) <= target + .15


def test_straight_approach_keeps_the_curve_speed_limit_without_forcing_a_crawl():
    # Town10HD road 19 to road 18. Braking briefly shortened the preview,
    # then the MKZ crawled at 3 km/h for 15 m before the first steering input.
    bend = BendLimit()
    target = bend.target(32., arc(10., straight=18.), 28.)
    assert target == pytest.approx(12.47, abs=.15)
    for _ in range(12):
        assert bend.target(32., arc(10., straight=16.), 8.) == pytest.approx(target)
    requested = []
    for distance in (15., 2., 1., 0.):
        bend.target(32., arc(10., straight=distance), 8.)
        control = NS(throttle=.75, brake=0., steer=.002)
        bend.apply(control, 8.)
        requested.append(control.throttle)
    assert .25 < requested[0] < .75
    assert requested[0] >= requested[1] > requested[2] > requested[3] == .43


def test_approach_caps_turn_torque_and_never_overrides_braking():
    bend = BendLimit()
    assert bend.target(32., arc(-10., straight=12.), 0.) > 5.
    for steer, brake in ((.001, .86), (-.024, 0.), (.1, 0.)):
        control = NS(throttle=.75, brake=brake, steer=steer)
        bend.apply(control, 8.)
        assert control.throttle == (0. if brake else .43)
        assert control.brake >= brake
    # A second bend on the horizon must not re-enable full torque mid-corner.
    bend.target(32., arc(10., straight=12.), 8.)
    control = NS(throttle=.75, brake=0., steer=0.)
    bend.apply(control, 8.)
    assert control.throttle == .43


def test_no_cruise_injection_during_a_decreasing_radius_or_partial_steering_release():
    bend = BendLimit()
    tight = bend.target(32., arc(-9.), 18.)
    assert bend.target(32., arc(-36.), 12.) <= tight
    for _ in range(12):
        bend.target(32., arc(-1e6), 8.)
        control = NS(throttle=.7, brake=0., steer=-.043)
        bend.apply(control, 8.)
        assert 0. < control.throttle <= .43
    # Restore normal throttle after a confirmed straight. No full-power first step.
    released = []
    for _ in range(30):
        target = bend.target(32., arc(-1e6), 8.)
        control = NS(throttle=.7, brake=0., steer=.003)
        bend.apply(control, 8.)
        if control.throttle:
            released.append(control.throttle)
    assert target == 32. and 0. < released[0] < .5 and released[-1] == .7


def test_route_bend_profile_maintains_speed_while_creep_and_braking_remain_unchanged():
    # The old binary .35/0 switch was crossed 52 times in a single long bend.
    bend = BendLimit()
    state = ProtocolState(gear='D', brake=0, throttle=200, steer=3)

    def throttle(speed, braked=False):
        bend.target(32., arc(-35.), speed)
        control = NS(throttle=.75, brake=.8 if braked else 0., steer=-.08)
        bend.apply(control, speed)
        return control.throttle

    assert throttle(2.4) == throttle(5.) == throttle(8.) == .43
    assert .43 > throttle(10.) > throttle(11.) > throttle(12.) == 0.
    assert throttle(18.) == throttle(3.5, True) == 0.


def test_live_vision_speed_limit_reduces_requested_throttle_and_keeps_braking():
    state = ProtocolState(gear='D', brake=0, throttle=200, steer=3, vision_tl14=True)

    def throttle(speed, braked=False):
        state.brake = 200 if braked else 0
        return control_values(state, 0., local_lane=True, speed_kmh=speed)

    assert throttle(4.9)['throttle'] == throttle(4.)['throttle'] == .4
    assert .4 > throttle(10.)['throttle'] > throttle(11.)['throttle'] > 0.
    assert throttle(12.)['throttle'] == 0.
    assert throttle(12.)['brake'] > 0.
    assert throttle(3.5, True)['throttle'] == 0.


def test_camera_lane_recovers_from_a_brief_neutral_steering_command_without_accelerating():
    state = ProtocolState(gear='D', brake=0, throttle=200, vision_tl14=True)
    apply_protocol_command(state, rules.parse('AT+TR3'), 1.)
    apply_protocol_command(state, rules.parse('AT+TM'), 2.)
    assert control_values(state, 2.1, local_lane=True, speed_kmh=7.)['throttle'] == .4
    assert control_values(state, 2.6, local_lane=True, speed_kmh=7.)['throttle'] == .4


@pytest.mark.parametrize('speed', [math.nan, math.inf])
def test_bad_speed_does_not_activate_lane_throttle_or_leave_a_sticky_zero_target(speed):
    state = ProtocolState(gear='D', brake=0, throttle=200, steer=3)
    values = control_values(state, 1., local_lane=True, speed_kmh=speed)
    assert values['brake'] == 1. and values['throttle'] == 0.
    bend = BendLimit()
    assert bend.target(32., arc(10.), speed) == 0.
    assert bend.target(32., arc(10.), 7.) > 0.


