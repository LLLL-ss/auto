"""Offline regression checks for low-speed CARLA turn exits."""
from types import SimpleNamespace

import pytest

from vserver.carla_curves import BendLimit


def exiting_bend(speed, steer):
    bend = BendLimit()
    bend.apply(SimpleNamespace(steer=.1, throttle=.75, brake=0.), speed)
    for _ in range(8):
        bend.target(30., [], speed)
        control = SimpleNamespace(steer=steer, throttle=.75, brake=0.)
        bend.apply(control, speed)
    return bend, control.throttle


@pytest.mark.parametrize('speed, residual, released', [
    (3.21179, -.020382, -.019066),  # Town02_Opt, frames 8738–8748
    (3.21433, .020555, .019824),    # Town07, frames 8529–8543
    (3.16505, -.023418, -.019560),  # neighborPassD, frames 9904–9920
])
def test_straightening_does_not_cut_existing_creep_torque(speed, residual, released):
    # Keep speed fixed at the release sample to isolate steering recovery.
    bend, creep = exiting_bend(speed, residual)
    assert .25 < creep <= .43
    restored = []
    for _ in range(6):
        bend.target(30., [], speed)
        control = SimpleNamespace(steer=released, throttle=.75, brake=0.)
        bend.apply(control, speed)
        restored.append(control.throttle)
    assert creep <= restored[0] <= .43
    assert restored == sorted(restored)
    assert restored[-1] == .75


@pytest.mark.parametrize('throttle, brake', [(.08, 0.), (.75, .6), (0., 0.)])
def test_low_speed_recovery_respects_lower_planner_requests_and_brakes(throttle, brake):
    bend, _ = exiting_bend(3.2, -.023)
    bend.target(30., [], 3.2)
    control = SimpleNamespace(steer=-.018, throttle=throttle, brake=brake)
    bend.apply(control, 3.2)
    assert control.throttle == (0. if brake else throttle)
    assert control.brake == brake
