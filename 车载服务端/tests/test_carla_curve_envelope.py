"""Unit tests for CARLA's route-only curve speed and throttle envelope."""
import math
from types import SimpleNamespace as NS

import pytest

from vserver.carla_curves import BendLimit


def arc(radius, spacing=1.0, straight=0.0):
    """Build CARLA-like pose samples across its +/-180 degree seam."""
    for index in range(96):
        travelled = index * spacing
        angle = max(0.0, travelled - straight) / radius
        location = NS(
            x=min(travelled, straight) + radius * math.sin(angle),
            y=radius * (1.0 - math.cos(angle)),
        )
        yaw = (179.0 + math.degrees(angle)) % 360.0 - 180.0
        yield NS(transform=NS(location=location, rotation=NS(yaw=yaw))), None


@pytest.mark.parametrize("spacing", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_curve_speed_uses_actual_waypoint_distance_and_unwraps_heading(spacing):
    target = BendLimit().target(32.0, arc(10.0, spacing, straight=10.0), 30.0)
    # A 10 m radius and 1.2 m/s² lateral budget gives 12.47 km/h.
    assert target == pytest.approx(12.47, abs=0.15)


def test_one_isolated_lane_join_heading_jump_does_not_create_a_fake_curve():
    points = list(arc(-1000.0))
    points[30][0].transform.rotation.yaw = 92.0
    assert BendLimit._curvature(points, 20.0) == 0.0
    assert BendLimit().target(32.0, points, 20.0) == 32.0


def test_corner_speed_cap_stays_on_the_tightest_turn_until_the_curve_ends():
    bend = BendLimit()
    tight = bend.target(32.0, arc(4.0), 18.0)
    assert tight == 9.0
    assert bend.target(32.0, arc(36.0), 12.0) <= tight
    assert bend.target(32.0, arc(-1000.0), 12.0) <= tight


def test_turn_uses_distance_preview_to_reduce_speed_before_the_apex():
    bend = BendLimit()
    target = bend.target(32.0, arc(10.0, spacing=1.0, straight=18.0), 30.0)
    assert target == pytest.approx(12.47, abs=0.15)


def test_turn_throttle_cap_is_smooth_across_five_kmh_and_never_overrides_braking():
    bend = BendLimit()
    values = []
    for speed in (4.9, 5.0, 5.1, 6.0, 12.0):
        target = bend.target(32.0, arc(10.0), speed)
        control = NS(throttle=0.7, brake=0.0, steer=0.0)
        bend.apply(control, speed)
        assert target < 15.0
        values.append(control.throttle)
    assert values == pytest.approx([.43, .43, .43, .43, 0.])

    target = bend.target(32.0, arc(10.0), 30.0)
    control = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(control, 30.0)
    assert target < 15.0
    assert control.throttle == 0.0
    assert 0.0 < control.brake <= 0.42


def test_active_bend_tapers_torque_and_brakes_over_cap():
    bend = BendLimit()
    target = bend.target(32.0, arc(10.0), 20.0)
    assert target == pytest.approx(12.47, abs=0.15)

    near = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(near, target - 1.5)
    assert near.throttle == pytest.approx(.43 * 1.5 / 2.5)

    at_limit = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(at_limit, target)
    assert at_limit.throttle == 0.0

    over_limit = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(over_limit, target + 1.0)
    assert over_limit.throttle == 0.0 and over_limit.brake > 0.0


def test_slow_bend_entry_can_recover_but_never_overrides_planner():
    bend = BendLimit()
    target = bend.target(32.0, arc(10.0), 8.0)
    assert target == 12.0
    control = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(control, 8.0)
    assert control.throttle == pytest.approx(.43)
    for request in (0., .1, .35):
        control = NS(throttle=request, brake=0., steer=.08)
        bend.apply(control, 8.)
        assert control.throttle == request
    assert bend.target(6., arc(10.), 7.) == 6.
    control = NS(throttle=.7, brake=0., steer=.08)
    bend.apply(control, 7.)
    assert control.throttle == 0.


def test_stopped_bend_entry_restarts_with_bounded_torque_then_releases_after_exit():
    bend = BendLimit()
    for _ in range(6):
        target = bend.target(32.0, arc(10.0), 0.0)
        assert target == 12.0
        control = NS(throttle=0.7, brake=0.0, steer=0.0)
        bend.apply(control, 0.0)
        assert .25 < control.throttle <= .43

    straight = arc(-1000.0)
    for _ in range(8):
        target = bend.target(32.0, straight, 0.0)
    assert target == 32.0


def test_tightening_curve_brakes_when_current_speed_exceeds_the_new_entry_cap():
    bend = BendLimit()
    assert bend.target(32.0, arc(36.0), 20.0) == 17.0

    target = bend.target(32.0, arc(4.0), 18.0)
    assert target == 9.0
    control = NS(throttle=0.7, brake=0.0, steer=0.1)
    bend.apply(control, 18.0)
    assert control.throttle == 0.0
    assert control.brake >= 0.36


def test_curve_entry_cap_resets_only_after_exit_confirmation():
    bend = BendLimit()
    assert bend.target(32.0, arc(4.0), 8.0) == 9.0
    straight = arc(-1000.0)
    for _ in range(8):
        target = bend.target(32.0, straight, 8.0)
    assert target == 32.0

    assert bend.target(32.0, arc(10.0), 10.0) == pytest.approx(12.0)


def test_curve_exit_holds_a_residual_steering_then_restores_throttle_gradually():
    bend = BendLimit()
    assert bend.target(32.0, arc(10.0), 10.0) < 15.0
    straight = list(arc(-1000.0))
    for _ in range(8):
        bend.target(32.0, straight, 10.0)
        control = NS(throttle=0.7, brake=0.0, steer=0.04)
        bend.apply(control, 10.0)
        assert control.throttle == pytest.approx(.43 * 2. / 2.5)

    restored = []
    for _ in range(6):
        bend.target(32.0, straight, 10.0)
        control = NS(throttle=0.7, brake=0.0, steer=0.001)
        bend.apply(control, 10.0)
        restored.append(control.throttle)
    assert restored == pytest.approx([.344, .344, 3 * 0.7 / 6,
                                      4 * 0.7 / 6, 5 * 0.7 / 6, 0.7])


@pytest.mark.parametrize("speed", [math.nan, math.inf])
def test_unknown_speed_brakes_then_recovers_without_a_sticky_zero_limit(speed):
    bend = BendLimit()
    assert bend.target(32.0, arc(10.0), speed) == 0.0
    brake = NS(throttle=0.7, brake=0.0, steer=0.0)
    bend.apply(brake, speed)
    assert brake.throttle == 0.0 and brake.brake == 1.0
    straight = list(arc(-1000.0))
    assert bend.target(32.0, straight, 12.0) == 32.0
