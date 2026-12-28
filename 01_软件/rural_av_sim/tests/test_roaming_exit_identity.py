"""Unconfirmed roads cannot move an already selected exit."""
import pytest

from test_local_cruise import road_image
from test_roaming import choose, planner
from test_roaming_continuity import _enter_turn, _one_exit
from test_roaming_modes import PROFILES, _decisions, _fork, replay
from test_roaming_recovery import _turning_fork


def _changing_exits(direction):
    # The far opening flickers between one and two visible components.
    # None stays visible long enough to establish a new path.
    for i, distance in enumerate((3.1, 2.7, 2.3, 1.9, 1.5, 1.1, .7, .3)):
        if i % 2:
            yield _turning_fork(direction * (distance - 3.))
        else:
            yield _one_exit(direction, distance)


@pytest.mark.parametrize('direction', [-1, 1])
def test_uncertain_views_cannot_move_the_committed_exit_or_authorize_a_parallel_road(planner, direction):
    _enter_turn(planner, direction)
    selected = planner.chosen_end
    for i, mask in enumerate(_changing_exits(direction), 3):
        route = choose(planner, mask, i*.15)
        assert not route.valid and planner.chosen_end == selected
    parallel = _one_exit(0)
    for i in range(11, 17):
        route = choose(planner, parallel, i*.15)
        assert route is not None and not route.valid and planner.chosen_end == selected
    for i in range(17, 20):
        route = choose(planner, _one_exit(direction), i*.15)
        assert route.valid == (i == 19)
    assert direction * route.target_y_m > 1.


@pytest.mark.parametrize('direction', [-1, 1])
def test_the_same_exit_can_move_during_a_continuous_turn_without_early_commit(planner, direction):
    _enter_turn(planner, direction)
    selected = planner.chosen_end
    for i, distance in enumerate((3.1, 2.7, 2.3), 3):
        route = choose(planner, _one_exit(direction, distance), i*.15)
        if i < 5:
            assert not route.valid and planner.chosen_end == selected
    assert route.valid and direction * route.target_y_m == pytest.approx(2.3*.49, abs=.06)


def test_rolling_fork_recovers_original_route_after_flicker_in_all_camera_modes(replay):
    blank = road_image(sides=())
    ambiguous = [road[::2, ::2] for road in _changing_exits(1)]
    selected = _one_exit(1)[::2, ::2]

    def frames(mask):
        for road in [_fork()]*7 + ambiguous + [selected]*14:
            mask[:] = road
            yield blank, (), 'none'

    reference = None
    for profile in PROFILES:
        mask = _fork()
        trace = replay(profile, mask, frames(mask), speed_kmh=6.48, seed=0)
        assert trace[6].road_guidance.valid and trace[6].road_guidance.target_y_m > 1.
        for frame in trace[7:17]:
            assert not frame.road_guidance.valid and not frame.steering_wheel_turn.valid
            assert frame.advisory.state in ('WAIT', 'STOP')
        for frame in trace[-3:]:
            guide = frame.road_guidance
            assert guide.valid and guide.source == 'visual_fork' and guide.vehicle_anchored
            assert guide.observation_age_s == 0. and guide.target_y_m > 1.
            assert frame.advisory.state in ('SLOW', 'CRUISE') and frame.steering_wheel_turn.valid
            assert frame.steering_wheel_turn.filter_target_deg > 0.
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile
