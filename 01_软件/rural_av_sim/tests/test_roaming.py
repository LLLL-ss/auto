"""Check route selection separately from inference and vehicle transport."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.local_lane import LaneEstimate
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import Obstacle, RoadGuidanceOutput, TrafficSignal
from test_marked_lane import CAM


@pytest.fixture
def planner():
    from ruralav.planning.roaming import VisualRoaming
    return VisualRoaming(VisibleRoadGuidance(load_config(), CAM), CAM)


def surface(split=True):
    v, u = np.indices((480, 640))
    x, y = CAM.image_to_ground(u, v)
    road = (x <= 18.) & (np.abs(np.abs(y) - .035*x*x) <= 2.2 if split else np.abs(y) < 6.)
    return road.reshape(v.shape).astype(np.float32)


def choose(planner, pavement, t, **kwargs):
    params = dict(signal=TrafficSignal(), obstacles=(), marked=None, lane=None, blocked=False)
    params.update(kwargs)
    return planner.update(pavement, t, 1.8, **params)


def test_no_random_lateral_offset_on_an_ordinary_wide_road(planner):
    pavement = surface(False)
    for i in range(12):
        assert choose(planner, pavement, .12*i) is None


def test_no_revote_on_an_existing_fork_or_on_duplicate_images(planner):
    pavement = surface()
    assert choose(planner, pavement, 0.) is None
    for _ in range(5):
        assert choose(planner, pavement, .12) is None
    assert choose(planner, pavement, 2.) is None
    assert choose(planner, pavement, 2.12) is None
    first = choose(planner, pavement, 2.24)
    assert first.valid and first.source == 'visual_fork'
    assert abs(first.target_y_m) > 1.
    for i in range(1, 25):
        chosen = choose(planner, pavement, 2.24+i*.12)
        assert chosen.valid and chosen.target_y_m * first.target_y_m > 0.
    planner.reset()
    assert choose(planner, pavement, 0.) is None


@pytest.mark.parametrize('danger', ['wiper', 'person', 'red', 'pending', 'gap', 'missing', 'boundary'])
def test_an_old_choice_cannot_authorize_an_unseen_or_blocked_path(planner, danger):
    pavement = surface()
    for i in range(5):
        current = choose(planner, pavement, i*.15)
    assert current.valid
    kwargs = {}
    if danger == 'person':
        kwargs['obstacles'] = [Obstacle(1, 'person', .9, (268, 180, 380, 375))]
    elif danger == 'red':
        kwargs['signal'] = TrafficSignal(state='red', raw_state='red')
    elif danger == 'pending':
        kwargs['signal'] = TrafficSignal(raw_state='yellow')
    elif danger == 'gap':
        pavement[305:310] = 0.
    elif danger == 'missing':
        pavement[:] = 0.
    else:
        kwargs['blocked'] = True
    stopped = choose(planner, pavement, .75, **kwargs)
    assert stopped is not None and not stopped.valid
    assert stopped.polygon_px is None


def test_occupied_exit_is_not_drawn_even_if_the_road_network_filled_the_object(planner):
    # A contact 9 m ahead and 2.9 m to the left. The right-hand fork is open.
    parked = Obstacle(2, 'car', .95, (197., 213., 266., 282.))
    pavement = surface()
    for seed in (0, 1):
        planner.reset()
        planner.rng.seed(seed)
        for i in range(5):
            path = choose(planner, pavement, i*.15, obstacles=[parked])
        assert path.valid and path.target_y_m < -1.


@pytest.mark.parametrize('defect', ['', 'old', 'unknown', 'unverified', 'far_gap', 'weak', 'green_crossing'])
def test_paint_alone_is_not_a_verified_continuation(planner, defect):
    pavement = surface(False)
    if defect == 'far_gap':
        pavement[271:274] = 0.
    lane = LaneEstimate(True, 'green_crossing' if defect == 'green_crossing' else 'tracking',
                        left_rows=30, right_rows=3 if defect == 'weak' else 8, residual_m=.015,
                        extent_m=10., left_continuous_m=7.25, right_continuous_m=1.75)
    marked = RoadGuidanceOutput(valid=True, source='painted_lane', speed_mps=1.8,
                                observation_age_s=.3 if defect == 'old' else 0.,
                                pavement_unverified=defect == 'unverified',
                                target_x_m=7., target_y_m=0.)
    signal = TrafficSignal(raw_state='unknown') if defect == 'unknown' else TrafficSignal()
    for i in range(5):
        choose(planner, pavement, i*.15, lane=lane, marked=marked, signal=signal)
    assert planner.through == (not defect)
    assert not planner.supports(replace(marked, valid=False))
    assert not planner.supports(replace(marked, vehicle_anchored=True, observation_age_s=.1))
