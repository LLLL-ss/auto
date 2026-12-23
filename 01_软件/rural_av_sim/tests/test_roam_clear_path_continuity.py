"""A previous paint lock must not permanently hide the next unmarked fork."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH
from test_roaming import planner, surface
from test_roaming_continuity import _enter_turn, _one_exit
from test_roaming_modes import PROFILES, _decisions, _fork, replay


@pytest.fixture
def tracking():
    detector = MarkedLane(load_config(), CAM, VEH)
    image = np.minimum(road_image(), 150)
    pavement = surface(False)
    for i in range(4):
        marked = detector.update(image, pavement, .15*i, 1.8, False)
    assert marked.valid and detector.locked
    return detector


def _step(planner, tracking, image, pavement, i, *, signal=None, obstacles=(), blocked=False, speed=0.):
    t = i * .15
    signal = signal or TrafficSignal()
    marked = tracking.update(image, pavement, t, speed, blocked, obstacles=obstacles, crossing_signal=signal)
    return planner.update(pavement, t, speed, signal=signal, obstacles=obstacles, blocked=blocked,
                          marked=marked, lane=tracking.lane, unmarked_fork=tracking.unmarked_fork)


def _conflicting_paint(case):
    if case in ('left', 'right'):
        return road_image(sides=(-1,) if case == 'left' else (1,))
    image = road_image(sides=())
    image[300:303] = 205
    if case == 'pair':
        image[284:287] = 205
    return image


@pytest.mark.parametrize('case', ['left', 'right', 'bar', 'pair'])
@pytest.mark.parametrize('before', [0, 2, 5])
def test_unlocked_paint_blocks_fork_selection_and_invalidates_old_clearance(planner, case, before):
    lane = MarkedLane(load_config(), CAM, VEH)
    blank, warning = road_image(sides=()), _conflicting_paint(case)
    fork = surface()
    for i in range(before):
        prior = _step(planner, lane, blank, fork, i)
    if before == 5:
        assert prior.valid
    for i in range(before, before+5):
        held = _step(planner, lane, warning, fork, i)
        assert held is not None and not held.valid and not lane.locked
    # Never combine the two first exposures with a clear one after the
    # stripe. Even an existing choice needs three new observations.
    for j in (1, 2, 3):
        result = _step(planner, lane, blank, fork, i+j)
        assert bool(result and result.valid) == (j == 3)
    if before == 5:
        assert prior.target_y_m*result.target_y_m > 0.


def test_partial_stripes_only_block_a_fork_and_not_an_ordinary_road(planner):
    lane = MarkedLane(load_config(), CAM, VEH)
    normal = _one_exit(0)
    for i in range(5):
        assert _step(planner, lane, _conflicting_paint('left'), normal, i) is None


def test_starting_on_an_ambiguous_fork_holds_instead_of_using_generic_guidance(replay):
    frames = [(img, (), 'none') for img in map(_conflicting_paint, ('left', 'right', 'bar', 'pair'))
              for _ in range(4)]
    frames += [(road_image(sides=()), (), 'none')]*10
    for profile in PROFILES:
        trace = replay(profile, _fork(), frames, speed_kmh=0., seed=0)
        assert all(r.advisory.state in ('WAIT', 'STOP') and not r.road_guidance.valid
                   and not r.steering_wheel_turn.valid for r in trace[:16]), profile
        for r in trace[-3:]:
            g = r.road_guidance
            assert g.valid and g.vehicle_anchored and g.restart_path_verified and g.source == 'visual_fork'
            assert r.advisory.state == 'SLOW' and r.steering_wheel_turn.valid


def test_missing_stripes_require_three_new_clear_observations_and_do_not_reset_paint(planner, tracking):
    image = road_image(sides=())
    pavement = surface()
    for i in (4, 5):
        assert _step(planner, tracking, image, pavement, i) is None
    assert _step(planner, tracking, image, pavement, 6, blocked=True) is None
    assert not tracking.unmarked_fork
    for i in (7, 8):
        assert _step(planner, tracking, image, pavement, i) is None
    selected = _step(planner, tracking, image, pavement, 9)
    assert selected.valid and selected.source == 'visual_fork' and tracking.locked
    car = Obstacle(2, 'car', .96, (260., 200., 380., 365.))
    for i in (10, 11, 12):
        assert not _step(planner, tracking, image, pavement, i, obstacles=[car]).valid
    for i in (13, 14):
        assert not _step(planner, tracking, image, pavement, i).valid
    resumed = _step(planner, tracking, image, pavement, 15)
    assert resumed.valid and resumed.target_y_m == selected.target_y_m
    paint = np.minimum(road_image(), 150)
    road = surface(False)
    assert [tracking.update(paint, road, .15*i, 0., False).valid for i in (16, 17, 18)] == [False, False, True]
    assert not tracking.unmarked_fork


@pytest.mark.parametrize('case', ['one_side', 'boundary', 'crossing', 'zebra', 'stop_bar', 'single_bar', 'red',
                                  'green', 'ambiguous', 'unconfirmed_lamp', 'stop_target', 'gap', 'pedestrian'])
def test_a_failed_fit_or_an_uncertain_path_never_chooses_a_new_fork(planner, tracking, case):
    pavement = surface()
    image = road_image(sides=(1,) if case == 'one_side' else ())
    signal = TrafficSignal()
    obstacles = []
    if case == 'boundary':
        tracking.boundary_hold = True
    elif case == 'crossing':
        tracking.crossing = True
    elif case == 'zebra':
        tracking.zebra.update = lambda image, t: True
    elif case == 'stop_bar':
        image[284:287] = image[300:303] = 205
    elif case == 'single_bar':
        image[300:303] = 205
    elif case in ('red', 'green'):
        signal = TrafficSignal(state=case, raw_state=case)
    elif case == 'ambiguous':
        signal.raw_state = 'unknown'
    elif case == 'unconfirmed_lamp':
        signal.lamps = [TrafficLamp((300, 180, 310, 198), .9, 'green', relevant=True)]
    elif case == 'stop_target':
        signal.stop = StopTarget('stop_line', 3.)
    elif case == 'gap':
        pavement[305:310] = 0.
    elif case == 'pedestrian':
        obstacles = [Obstacle(2, 'person', .95, (268., 180., 380., 375.))]
    for i in range(4, 12):
        branch = _step(planner, tracking, image, pavement, i, signal=signal, obstacles=obstacles)
        assert branch is None or (not branch.valid and branch.polygon_px is None)
        assert not planner.through and planner.chosen_end is None
        if case in ('one_side', 'boundary', 'crossing', 'zebra', 'stop_bar', 'single_bar'):
            assert not tracking.unmarked_fork


@pytest.mark.parametrize('seed, direction', [(0, 1), (1, -1)])
def test_painted_road_can_reach_next_unmarked_fork_after_a_stop(replay, seed, direction):
    painted = np.minimum(road_image(), 150)
    empty = road_image(sides=())
    car = (234, 'car', .96, (260., 200., 380., 365.))

    def exposures(mask):
        for _ in range(6):
            yield painted, (), 'none'
        mask[:] = _fork()
        for _ in range(4):
            yield empty, (car,), 'none'
        for _ in range(14):
            yield empty, (), 'none'

    reference = None
    for profile in PROFILES:
        mask = surface(False)[::2, ::2].copy()
        trace = replay(profile, mask, exposures(mask), speed_kmh=0., seed=seed)
        assert trace[5].road_guidance.valid and trace[5].road_guidance.source == 'painted_lane'
        assert all(r.advisory.state in ('STOP', 'WAIT') for r in trace[6:12])
        for result in trace[-3:]:
            guide = result.road_guidance
            assert guide.valid and guide.source == 'visual_fork', (profile, guide.reason)
            assert guide.vehicle_anchored and not guide.pavement_unverified
            assert guide.observation_age_s == 0. and guide.target_y_m * direction > 1.
            assert result.steering_wheel_turn.valid and result.advisory.state == 'SLOW'
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile


def _returning_road(direction, half_width=2.2):
    # The same road bends back towards the optical axis beyond 9 m. Its
    # two visible edges leave room for a single full-width driving band.
    v, u = np.indices((CAM.height, CAM.width))
    x, y = CAM.image_to_ground(u, v)
    centre = np.interp(x, [1., 4., 7., 9., 11., 18.], [0., .18, .53, .94, .56, 0.])
    return ((x <= 18.) & (np.abs(y-direction*centre) <= half_width)).reshape(v.shape).astype(np.float32)


def _single_turn(direction):
    for offset in (3.5, 3.5, 3.5, 3.1, 2.7, 2.3, 1.9, 1.5, 1.3):
        yield _one_exit(direction, offset)


@pytest.mark.parametrize('direction', [-1, 1])
def test_prior_paint_does_not_trap_a_car_finishing_the_same_unmarked_bend(planner, tracking, direction):
    blank = road_image(sides=())
    planner.rng.seed(0 if direction > 0 else 1)
    for i, road in enumerate([surface()]*4 + list(_single_turn(direction)), 4):
        turn = _step(planner, tracking, blank, road, i, speed=2.)
    assert turn.valid and direction*turn.target_y_m > .5
    road = _returning_road(direction)
    for j in (1, 2):
        waiting = _step(planner, tracking, blank, road, i+j, speed=2.)
        assert waiting is not None and not waiting.valid
    assert _step(planner, tracking, blank, road, i+3, speed=2.) is None
    assert tracking.locked and not planner.through


@pytest.mark.parametrize('case', ['unfinished', 'unchanged', 'stationary', 'braking', 'gap', 'occluded', 'other_side',
                                  'wide', 'parallel', 'far_parallel', 'divider', 'hole', 'person', 'car', 'stripe', 'red',
                                  'green', 'unknown', 'lamp', 'stop_bar', 'yaw'])
def test_missing_paint_cannot_supply_alignment_or_clearance(planner, tracking, case):
    blank = road_image(sides=())
    planner.rng.seed(0)
    approach = list(_single_turn(1))
    if case == 'unfinished':
        approach = approach[:4]
    elif case == 'unchanged':
        approach.extend([approach[-1]]*3)
    for i, road in enumerate([surface()]*4 + approach, 4):
        turn = _step(planner, tracking, blank, road, i, speed=2.)
    assert turn.valid and turn.target_y_m > .5
    road = _returning_road(1)
    if case == 'wide':
        road = _returning_road(1, 4.)
    elif case == 'other_side':
        road = _returning_road(-1)
    elif case == 'parallel':
        road[:, 156:185] = 1.
    elif case == 'far_parallel':
        v, u = np.indices(road.shape)
        x, y = CAM.image_to_ground(u, v)
        road[((x >= 8.) & (x < 18.) & (y > 6.3) & (y < 8.8)).reshape(road.shape)] = 1.
    elif case == 'divider':
        road[273:284, 284:287] = 0.
    elif case == 'hole':
        road[322:326, 310:330] = 0.
    elif case == 'stripe':
        blank = road_image(sides=(1,))
    elif case == 'stop_bar':
        blank[300:303] = 205
    for j in range(1, 8):
        opts = {'speed': 2.}
        if case == 'stationary' or (case == 'braking' and j >= 3):
            opts['speed'] = .1/3.6
        elif case == 'occluded' and j == 2:
            opts['blocked'] = True
        elif case in ('person', 'car'):
            opts['obstacles'] = [Obstacle(7, case, .96, (278., 210., 361., 354.))]
        elif case in ('red', 'green', 'unknown'):
            opts['signal'] = TrafficSignal(state=case, raw_state=case)
        elif case == 'lamp':
            opts['signal'] = TrafficSignal(lamps=[TrafficLamp((300, 180, 310, 198), .9, 'green', relevant=True)])
        elif case == 'yaw':
            opts['signal'] = TrafficSignal(turning=True)
        gap = 8 if case == 'gap' and j >= 2 else 0
        result = _step(planner, tracking, blank, road, i+j+gap, **opts)
        assert result is not None and not result.valid and result.polygon_px is None


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('stopped', [0., .1/3.6])
def test_open_pavement_at_rest_cannot_complete_an_unmarked_turn(planner, direction, stopped):
    _enter_turn(planner, direction)
    unmarked = dict(signal=TrafficSignal(), obstacles=(), marked=None, lane=None, blocked=False)
    # Approaching an open junction can produce two clear observations
    # before braking. The stopped car still faces the original fork.
    wide = surface(False)
    for i in range(3, 11):
        result = planner.update(wide, .15*i, 1.8 if i < 5 else stopped, **unmarked)
        assert result is not None and not result.valid
    # Seeing the original road again can authorize that same turn at rest.
    chosen = _one_exit(direction)
    for i in range(11, 14):
        result = planner.update(chosen, .15*i, stopped, **unmarked)
    assert result.valid and result.target_y_m*direction > 1.


def test_finishing_a_measured_unmarked_bend_recovers_current_guidance_in_all_modes(replay):
    paint = np.minimum(road_image(), 150)
    blank = road_image(sides=())
    sequence = ([_fork()]*6 + [m[::2, ::2] for m in _single_turn(1)] + [_returning_road(1)[::2, ::2]]*12)

    def exposures(mask):
        for _ in range(5):
            yield paint, (), 'none'
        for road in sequence:
            mask[:] = road
            yield blank, (), 'none'

    reference = None
    for profile in PROFILES:
        mask = _one_exit(0)[::2, ::2].copy()
        trace = replay(profile, mask, exposures(mask), speed_kmh=7.2, seed=0)
        assert trace[4].road_guidance.source == 'painted_lane'
        assert trace[-13].road_guidance.source == 'visual_fork' and trace[-13].road_guidance.valid
        for frame in trace[-3:]:
            guide = frame.road_guidance
            assert guide.source == 'visible_road_guidance' and guide.valid and guide.vehicle_anchored, profile
            assert not guide.pavement_unverified and guide.observation_age_s == 0.
            assert frame.advisory.state in ('SLOW', 'CRUISE') and frame.steering_wheel_turn.valid
            assert guide.target_y_m > 0. and frame.steering_wheel_turn.filter_target_deg > 0.
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile
