"""A visual exit can move towards the optical axis as the car turns into it."""

import numpy as np
import pytest

from ruralav.types import Obstacle, TrafficSignal
from test_roaming import CAM, choose, planner, surface


def _turning_fork(offset):
    v, u = np.indices((480, 640))
    x, y = CAM.image_to_ground(u, v)
    # At 10 m the exit centres are 6 m apart. Both move across the image
    # as the car aligns with its selected exit.
    left = np.abs(y - (3. + offset) * (x / 10.)**2) < 2.
    right = np.abs(y - (-3. + offset) * (x / 10.)**2) < 2.
    return ((x <= 18.) & (left | right)).reshape(v.shape).astype(np.float32)


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('last_visible_shift', [1.2, 1.6])
def test_turn_recovers_same_exit_after_a_passing_car_clears(planner, direction, last_visible_shift):
    other = (197., 213., 266., 282.) if direction < 0 else (374., 213., 443., 282.)
    parked = Obstacle(1, 'car', .95, other)
    fork = _turning_fork(0.)
    for t in (0., .15, .30):
        chosen = choose(planner, fork, t, obstacles=[parked])
    assert chosen.valid and direction * chosen.target_y_m > 1.
    for i, shift in enumerate((.4, .8, 1.2, last_visible_shift), 3):
        path = choose(planner, _turning_fork(-direction * shift), i * .15)
        assert path.valid and direction * path.target_y_m > 0.

    fork = _turning_fork(-direction * 2.)
    passing = Obstacle(2, 'car', .95, (260., 200., 380., 365.))
    for i in range(7, 11):
        assert not choose(planner, fork, i * .15, obstacles=[passing]).valid
    for i in (11, 12):
        assert not choose(planner, fork, i * .15).valid
    for i in range(13, 19):
        resumed = choose(planner, fork, i * .15)
        assert resumed.valid and resumed.source == 'visual_fork'
        assert .4 < direction * resumed.target_y_m < .6


@pytest.mark.parametrize('interruption', ['blocked', 'red', 'gap'])
def test_handoff_needs_new_continuous_road_after_interruption(planner, interruption):
    fork, straight = surface(), surface(False)
    for t in (0., .15, .30):
        chosen = choose(planner, fork, t)
    assert chosen.valid
    for t in (.45, .60):
        assert not choose(planner, straight, t).valid
    if interruption == 'blocked':
        assert not choose(planner, straight, .75, blocked=True).valid
    if interruption == 'red':
        red = TrafficSignal(state='red', raw_state='red')
        assert not choose(planner, straight, .75, signal=red).valid
    first = 2. if interruption == 'gap' else .90
    for t in (first, first + .15):
        waiting = choose(planner, straight, t)
        assert waiting is not None and not waiting.valid
    assert choose(planner, straight, first + .30) is None


def test_a_disappearing_fork_cannot_reuse_old_clearance(planner):
    fork = surface()
    for t in (0., .15, .30):
        chosen = choose(planner, fork, t)
    assert chosen.valid
    assert not choose(planner, np.zeros_like(fork), .45).valid
    for t in (.60, .75):
        assert not choose(planner, fork, t).valid
    recovered = choose(planner, fork, .90)
    assert recovered.valid and recovered.target_y_m * chosen.target_y_m > 0.


@pytest.mark.parametrize('old_right_visible', [True, False])
def test_an_extra_exit_requires_reconfirmation_of_the_same_path(planner, old_right_visible):
    fork = _turning_fork(-2.)
    planner.rng.seed(0)
    for t in (0., .15, .30):
        chosen = choose(planner, fork, t)
    assert chosen.valid and .4 < chosen.target_y_m < .6

    v, u = np.indices(fork.shape)
    x, y = CAM.image_to_ground(u, v)
    if not old_right_visible:
        ahead = (x <= 18.) & (np.abs(y - (x / 10.)**2) < 2.)
        fork = ahead.reshape(v.shape).astype(np.float32)
    extra = (x <= 18.) & (np.abs(y - 5.9 * (x / 10.)**2) < 1.5)
    fork[extra.reshape(v.shape)] = 1.
    for t in (.45, .60):
        assert not choose(planner, fork, t).valid
    recovered = choose(planner, fork, .75)
    assert recovered.valid and .4 < recovered.target_y_m < .6

    # The chosen exit disappears. The free road on the other side is
    # not the one the car was turning into and cannot inherit the choice.
    right = (x <= 18.) & (np.abs(y + 5. * (x / 10.)**2) < 2.)
    other = (right | extra).reshape(v.shape).astype(np.float32)
    for t in (.90, 1.05, 1.20, 1.35, 1.50):
        assert not choose(planner, other, t).valid
