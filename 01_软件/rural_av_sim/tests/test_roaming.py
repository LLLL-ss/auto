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


def signal_entry():
    from ruralav.planning.marked_lane import PaintedLaneGuidance
    from ruralav.types import TrafficLamp
    lamps = [TrafficLamp((x-3, 180, x+3, 195), .8, 'green', 'round', True) for x in (300, 340)]
    signal = TrafficSignal(state='green', raw_state='green', lamps=lamps, green_pair_frames=5)
    lane = LaneEstimate(False, 'one_side', left_rows=21, extent_m=8., left_continuous_m=5.25,
                        residual_m=.02)
    marked = PaintedLaneGuidance(valid=True, source='painted_lane', speed_mps=0.,
                                 target_x_m=7., target_y_m=0., green_crossing=True, entry_markings=True)
    return dict(signal=signal, obstacles=[], lane=lane, marked=marked, blocked=False)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('fault', ['clear', 'gap', 'single', 'missing', 'crossing', 'bar', 'stale', 'red',
                                   'car', 'person', 'fork', 'lost', 'old', 'duplicate', 'swapped', 'short',
                                   'bad_fit', 'blocked', 'far_gap', 'unverified', 'late'])
def test_short_opposite_dash_needs_three_independent_divider_and_road_observations(planner, sign, fault):
    from test_distant_opening import approach
    from ruralav.planning.marked_lane import MarkedLane, PaintedLaneGuidance
    from test_marked_lane import VEH

    markings = MarkedLane(load_config(), CAM, VEH)
    markings.locked = markings.straight_entry = True
    side = '左' if sign < 0 else '右'
    left, right = (32, 4) if sign < 0 else (4, 32)
    lane = LaneEstimate(True, 'tracking', left_rows=left, right_rows=right, residual_m=.01,
                        extent_m=10., left_continuous_m=(left-1)/4, right_continuous_m=(right-1)/4)
    marked = PaintedLaneGuidance(valid=True, source='painted_lane', target_x_m=7., target_y_m=0.,
                                 speed_mps=1., vehicle_anchored=True, restart_path_verified=True,
                                 center_ground=np.array([[x, 0.] for x in np.arange(2.25, 7.01, .25)]))
    for i in range(3):
        issue = fault if i == 1 else 'clear'
        t = 0. if issue == 'duplicate' else .2*i
        image = approach(sign, issue, adjacent=True) if issue != 'missing' else None
        if issue == 'bar':
            image[293:300] = 225
        pavement = surface(False)
        if issue == 'far_gap':
            pavement[270:274] = 0.
        current = replace(lane, valid=issue != 'lost', extent_m=8. if issue == 'short' else 10.,
                          residual_m=.07 if issue == 'bad_fit' else .01)
        guide = replace(marked, observation_age_s=.1 if issue == 'stale' else 0.,
                        restart_path_verified=issue != 'unverified')
        markings.times.append(t-.1 if issue == 'late' else t)
        markings.lane, markings.crossing, markings.unmarked_fork = current, issue == 'crossing', issue == 'fork'
        signal = TrafficSignal(raw_state='red' if issue == 'red' else 'none',
                               observation_age_s=.1 if issue == 'old' else 0.)
        obs = [Obstacle(9, issue, .8, (300., 220., 345., 320.))] if issue in ('car', 'person') else []
        planner.update(pavement, t, 1., signal=signal, obstacles=obs, marked=marked, lane=current,
                       blocked=issue == 'blocked', image=image)
        check = ('左' if side == '右' else '右') if issue == 'swapped' else side
        ok = planner.divided_lane(check, t, 1., image, markings, marked, guide, signal, obs)
        assert ok == (fault == 'clear' and i == 2)


def test_entry_needs_both_transverse_paint_and_current_zebra_stripes():
    from ruralav.planning.marked_lane import MarkedLane
    from test_marked_lane import PAVEMENT, VEH, road_image
    model = MarkedLane(load_config(), CAM, VEH)
    for i in range(4):
        guide = model.update(road_image(), PAVEMENT, i*.15, 0., False)
    assert guide.valid and not guide.green_crossing and not guide.entry_markings
    signal = signal_entry()['signal']
    image = road_image(sides=(-1,))
    v, u = np.indices(image.shape[:2])
    x, y = CAM.image_to_ground(u, v)
    x, y = x.reshape(v.shape), y.reshape(v.shape)
    image[((x >= 7.6) & (x <= 7.9)) | ((x >= 9.7) & (x <= 10.1))] = 225
    without_zebra = image.copy()
    image[(x >= 10.2) & (x <= 12.5) & (np.cos((y+.25)*2*np.pi) > 0.)] = 225
    flags = []
    for i, frame in enumerate([image, image, without_zebra], start=4):
        guide = model.update(frame, PAVEMENT, i*.15, 0., False, crossing_signal=signal)
        assert guide.valid and guide.green_crossing
        flags.append(guide.entry_markings)
    assert model.crosswalk  # The speed cap may persist. Entry evidence must not.
    assert flags == [False, True, False]


@pytest.mark.parametrize('fault', ['none', 'missing_bar', 'unverified', 'old', 'turn', 'one_head', 'side',
                                   'not_aligned', 'person', 'far_gap', 'red', 'yellow', 'unconfirmed', 'wiper',
                                   'false_bilateral', 'different_signal', 'path_gap'])
def test_controlled_straight_crossing_checks_beyond_the_paint_on_each_exposure(planner, fault):
    args = signal_entry()
    road = surface(False)
    signal = args['signal']
    if fault in ('missing_bar', 'false_bilateral'):
        args['marked'].entry_markings = False
    if fault == 'false_bilateral':
        # A short bilateral fit may be retained as raw data while steering
        # still depends on the crossing. Do not mistake this for reacquisition.
        args['lane'] = replace(args['lane'], valid=True, reason='tracking', extent_m=10., right_rows=7)
    if fault == 'different_signal':
        signal.lamps.append(replace(signal.lamps[0], color='yellow'))
    if fault == 'path_gap':
        args['marked'].partially_visible = True
    if fault == 'unverified':
        args['marked'].pavement_unverified = True
    if fault == 'old':
        signal.observation_age_s = .08
    if fault == 'turn':
        signal.turning = True
    if fault == 'one_head':
        signal.lamps.pop()
    if fault == 'side':
        signal.lamps[1].box = (290, 180, 296, 195)
    if fault == 'not_aligned':
        args['lane'] = replace(args['lane'], offset_m=.6)
    if fault == 'person':
        args['obstacles'] = [Obstacle(2, 'person', .9, (95., 195., 125., 274.))]
    if fault == 'far_gap':
        road[264:267] = 0.
    if fault in ('red', 'yellow'):
        signal.state = signal.raw_state = fault
    if fault == 'unconfirmed':
        signal.green_pair_frames = 1
    if fault == 'wiper':
        args['blocked'] = True
    for i in range(6):
        assert planner.update(road, i*.15, 0., **args) is None
        if i < 2:
            assert not planner.through
    assert bool(planner.through) == (fault == 'none')


@pytest.mark.parametrize('lost', ['stop', 'delay', 'obstacle', 'light', 'direction', 'missing', 'none'])
def test_crossing_progress_cannot_restart_from_a_previous_bar(planner, lost):
    args = signal_entry()
    road = surface(False)
    for i in range(4):
        planner.update(road, i*.15, 0., **args)
    assert planner.through
    args['marked'].entry_markings = False
    args['lane'] = LaneEstimate()
    if lost == 'light':
        args['signal'].raw_state = 'unknown'
    if lost == 'obstacle':
        args['obstacles'] = [Obstacle(3, 'car', .9, (267., 225., 375., 274.))]
    if lost == 'direction':
        args['marked'].target_y_m = .7
    if lost == 'missing':
        road[280:288] = 0.
    planner.update(road, 2. if lost == 'delay' else .60, 0. if lost == 'stop' else 2., **args)
    assert bool(planner.through) == (lost == 'none')
    planner.update(surface(False), .75, 0., **args)
    assert not planner.through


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


@pytest.mark.parametrize('case', ['clear', 'line', 'person', 'lost', 'gap', 'no_prior', 'weak_lane',
                                  'stale', 'unverified', 'stopped', 'strong', 'round', 'near', 'pair',
                                  'confirmed', 'queue', 'turn', 'wiper', 'uncalibrated', 'no_image'])
def test_unresolved_horizon_vote_only_maintains_a_moving_verified_lane(planner, case):
    from ruralav.types import StopTarget, TrafficLamp

    image = np.full((480, 640, 3), 115, np.uint8)
    pavement = surface(False)
    lane = LaneEstimate(True, 'tracking', left_rows=31, right_rows=8, extent_m=10.,
                        residual_m=.015, left_continuous_m=7.25, right_continuous_m=1.75)
    marked = RoadGuidanceOutput(valid=True, source='painted_lane', speed_mps=1.8,
                                target_x_m=7., target_y_m=0.)
    if case != 'no_prior':
        for i in range(5):
            choose(planner, pavement, i*.15, lane=lane, marked=marked)
        assert planner.through
    if case == 'uncalibrated':
        planner.cam = replace(CAM, calibrated=False)
    if case == 'line':
        image[310:317] = 225
    if case == 'lost':
        pavement[271:274] = 0.
    if case == 'weak_lane':
        lane = replace(lane, right_rows=2)
    if case == 'unverified':
        marked.pavement_unverified = True
    obstacles = [Obstacle(5, 'person', .85, (295, 244, 334, 340))] if case == 'person' else []
    for i, color in enumerate(('yellow', 'red', 'red'), 1):
        lamp = TrafficLamp((312, 140 if case == 'near' else 218, 316, 226),
                           .85 if case == 'strong' else .26, color,
                           'round' if case == 'round' else 'unknown', True)
        signal = TrafficSignal(raw_state=color, lamps=[lamp], turning=case == 'turn',
                               observation_age_s=.1 if case == 'stale' else 0.)
        if case == 'pair':
            signal.lamps.append(replace(lamp, box=(330, 218, 334, 226)))
        if case == 'confirmed':
            signal.state = color
        if case == 'queue':
            signal.stop = StopTarget('lead_vehicle', 3.)
        planner.update(pavement, .6+.2*i+(.6 if case == 'gap' else 0.), 0. if case == 'stopped' else 1.8,
                       signal=signal, obstacles=obstacles, lane=lane, marked=marked, blocked=case == 'wiper',
                       image=None if case == 'no_image' else image, offset_m=.84)
        assert planner.through == (case == 'clear' and i <= 2)
        assert planner.chosen_end is None
        assert signal.raw_state == color
