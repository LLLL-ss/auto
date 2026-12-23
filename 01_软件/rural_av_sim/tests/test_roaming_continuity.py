"""Inside a turn the camera can lose sight of the *other* fork exit."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.local_lane import LaneEstimate
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, RoadGuidanceOutput, TrafficSignal
from test_local_cruise import road_image
from test_marked_lane import VEH
from test_roaming import CAM, choose, planner, surface
from test_roaming_modes import PROFILES, _decisions, _fork, replay


def _one_exit(direction, offset=3.5):
    v, u = np.indices((480, 640))
    x, y = CAM.image_to_ground(u, v)
    clear = (x <= 18.) & (np.abs(y - direction * offset * (x / 10.)**2) <= 2.2)
    return clear.reshape(v.shape).astype(np.float32)


def _enter_turn(planner, direction):
    planner.rng.seed(0 if direction > 0 else 1)
    fork = surface()
    for t in (0., .15, .30):
        first = choose(planner, fork, t)
    assert first.valid and direction * first.target_y_m > 1.


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('offset,target', [(3.5, 1.715), (2.7, 1.323)])
def test_stopped_in_selected_turn_restarts_when_only_that_road_is_in_view(planner, direction, offset, target):
    _enter_turn(planner, direction)
    # Braking can carry us partway into the turn while a car blocks the view.
    road = _one_exit(direction, offset)
    car = Obstacle(7, 'car', .95, (260., 200., 380., 365.))
    for t in (.45, .60, .75, .90):
        assert not choose(planner, road, t, obstacles=[car]).valid
    for i in range(7, 16):
        path = planner.update(road, i*.15, 0., signal=TrafficSignal(), obstacles=(),
                              marked=None, lane=None, blocked=False)
        if i < 9:
            assert not path.valid
        else:
            assert path.valid and path.source == 'visual_fork'
            assert direction * path.target_y_m == pytest.approx(target, abs=.06)
            assert path.speed_mps == 0. and path.observation_age_s == 0.


def test_stationary_resampling_cannot_walk_the_selection_to_another_road(planner):
    _enter_turn(planner, 1)
    for i, offset in enumerate((3.1, 2.7, 2.3, 1.9, 1.9, 1.9), 3):
        road = _one_exit(1, offset)
        path = planner.update(road, i*.15, 0., signal=TrafficSignal(), obstacles=(),
                              marked=None, lane=None, blocked=False)
        assert path is not None and not path.valid


@pytest.mark.parametrize('case', ['other', 'gap', 'person', 'red', 'green', 'wiper'])
def test_one_road_cannot_replace_a_lost_or_blocked_turn(planner, case):
    _enter_turn(planner, 1)
    road = _one_exit(-1 if case == 'other' else 1)
    kwargs = {}
    if case == 'gap':
        road[305:310] = 0.
    if case == 'person':
        kwargs['obstacles'] = [Obstacle(4, 'person', .96, (268., 180., 380., 375.))]
    if case in ('red', 'green'):
        kwargs['signal'] = TrafficSignal(state=case, raw_state=case)
    if case == 'wiper':
        kwargs['blocked'] = True
    for i in range(3, 12):
        stopped = choose(planner, road, i*.15, **kwargs)
        assert stopped is not None and not stopped.valid and stopped.polygon_px is None


def test_lone_bend_cannot_start_a_new_fork_choice(planner):
    road = _one_exit(1)
    for i in range(6):
        assert choose(planner, road, i*.15) is None


@pytest.mark.parametrize('case', ['parallel', 'car', 'narrow', 'divider', 'paint'])
def test_straight_space_cannot_switch_to_another_lane_when_turn_is_lost(planner, case):
    _enter_turn(planner, 1)
    road = surface(False)
    kwargs = {}
    if case == 'parallel':
        road = _one_exit(0)
    elif case == 'paint':
        # Paint can separate two lanes even if segmentation says asphalt
        # everywhere. The measured straight lane is not the selected exit.
        kwargs['lane'] = LaneEstimate(True, 'tracking', left_rows=30, right_rows=13,
                                      residual_m=.01, extent_m=11., left_continuous_m=9.)
        kwargs['marked'] = RoadGuidanceOutput(valid=True, source='painted_lane',
                                              target_x_m=7., target_y_m=0.)
    elif case == 'car':
        # The left exit is occupied 9 m ahead. Straight ahead is clear.
        kwargs['obstacles'] = [Obstacle(2, 'car', .95, (206., 215., 245., 281.))]
    elif case == 'narrow':
        # Remove the outside half of the selected road at 9--11 m.
        road[273:282, :227] = 0.
    elif case == 'divider':
        # A narrow strip of non-road separates the two clear bands.
        road[273:277, 273:278] = 0.
    for i in range(3, 11):
        held = choose(planner, road, i*.15, **kwargs)
        assert held is not None and not held.valid and held.polygon_px is None
    # The selected exit is reacquired from new observations only.
    observed = _one_exit(1)
    for i in (11, 12):
        assert not choose(planner, observed, i*.15).valid
    resumed = choose(planner, observed, 1.95)
    assert resumed.valid and resumed.target_y_m > 1.


def test_turn_hands_off_after_alignment_on_a_single_narrow_road(planner):
    _enter_turn(planner, 1)
    for i, offset in enumerate((3.1, 2.7, 2.3, 1.9, 1.5, 1.1, .7, .3, 0.), 3):
        path = choose(planner, _one_exit(1, offset), i*.15)
        if 5 <= i <= 8:
            assert path.valid and path.target_y_m > 0.
    assert path is None


@pytest.mark.parametrize('direction', [-1, 1])
def test_same_turn_can_rejoin_measured_paint_only_after_fresh_confirmation(planner, direction):
    _enter_turn(planner, direction)
    lane = MarkedLane(load_config(), CAM, VEH)
    road = _one_exit(direction)
    v, u = np.indices(road.shape)
    x, y = CAM.image_to_ground(u, v)
    # Project two 14 cm stripes, each 1.75 m normal to the selected curve.
    offset = np.abs(y - direction * .035 * x**2) / np.hypot(1., .07*x)
    image = np.full((480, 640, 3), 90, np.uint8)
    image[((x <= 18.) & (np.abs(offset-1.75) < .07)).reshape(road.shape)] = 205
    car = Obstacle(1, 'car', .93, (260., 200., 380., 365.))
    for i in range(3, 27):
        t = i*.15
        current = road.copy()
        if 20 <= i <= 22:
            # A break at 11 m, just past the end of the paint measurement.
            column = 320 - direction * 103
            current[273, column-4:column+5] = 0.
        marked = lane.update(image, current, t, 1.8, False)
        if i >= 5:
            assert marked.valid and direction * marked.target_y_m > 1.
        if 7 <= i <= 9:
            marked = replace(marked, observation_age_s=.15)
        signal = TrafficSignal(state='green', raw_state='green') if 10 <= i <= 12 else TrafficSignal()
        chosen = choose(planner, current, t, marked=marked, lane=lane.lane, signal=signal,
                        obstacles=[car] if 15 <= i <= 17 else [])
        if i < 25:
            assert chosen is not None and not chosen.valid
        else:
            assert chosen is None and not planner.through


def test_same_curve_keeps_the_measured_target_across_a_stop_in_all_camera_modes(replay):
    blank = road_image(sides=())
    car = (234, 'car', .96, (260., 200., 380., 365.))

    def exposures(mask):
        for _ in range(6):
            yield blank, (), 'none'
        mask[:] = _one_exit(1)[::2, ::2]
        for _ in range(3):
            yield blank, (car,), 'none'
        for _ in range(12):
            yield blank, (), 'none'

    reference = None
    for profile in PROFILES:
        mask = _fork()
        trace = replay(profile, mask, exposures(mask), speed_kmh=0., seed=0)
        assert trace[5].advisory.state == 'SLOW'
        assert all(r.advisory.state in ('STOP', 'WAIT') for r in trace[6:16])
        assert all(r.advisory.state == 'SLOW' and r.steering_wheel_turn.valid
                   and r.steering_wheel_turn.filter_target_deg > 0. for r in trace[16:])
        for r in trace[2:6] + trace[16:]:
            guide = r.road_guidance
            assert guide.valid and guide.vehicle_anchored and guide.source == 'visual_fork'
            # Smoothing the visible extent must not turn the same 7 m
            # observation into a 9.6 m target on the next stationary frame.
            assert guide.target_x_m == pytest.approx(7.)
            assert guide.target_y_m == pytest.approx(1.715, abs=.06)
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile
