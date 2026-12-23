"""Shared roaming continuity across passing traffic, turns and signal groups."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_local_cruise import road_image
from test_marked_lane import VEH
from test_roaming import CAM, choose, planner, surface
from test_roaming_continuity import _enter_turn, _one_exit
from test_roaming_modes import PROFILES, _decisions, _fork, replay
from test_roaming_recovery import _turning_fork
from test_traffic_light import GREEN, RED, YELLOW, housing, light


def _scattered(direction, *, wide=False):
    pavement = _one_exit(direction)
    # A disconnected patch at 10 m on the side opposite the selected road.
    col = round(CAM.cx + direction*.35*CAM.fx)
    radius = 42 if wide else 1
    pavement[275:278, col-radius:col+radius+1] = 1.
    return pavement


@pytest.mark.parametrize('direction', [-1, 1])
def test_clear_selected_turn_reappears_after_occlusion_despite_off_path_speckle(planner, direction):
    _enter_turn(planner, direction)
    road = _scattered(direction)
    passing = Obstacle(12, 'car', .95, (260., 200., 380., 365.))
    for i in range(3, 6):
        assert not choose(planner, road, i*.15, obstacles=[passing]).valid
    for i in (6, 7):
        assert not choose(planner, road, i*.15).valid
    for i in range(8, 14):
        branch = choose(planner, road, i*.15)
        assert branch.valid and direction*branch.target_y_m == pytest.approx(1.715, abs=.06)


@pytest.mark.parametrize('defect', ['other_turn', 'gap', 'partial_exit', 'pedestrian', 'red', 'wiper'])
def test_speckle_cannot_hide_a_conflict_or_switch_the_selected_road(planner, defect):
    _enter_turn(planner, 1)
    road = _scattered(-1 if defect == 'other_turn' else 1, wide=defect == 'partial_exit')
    kwargs = {}
    if defect == 'gap':
        road[305:310] = 0.
    if defect == 'pedestrian':
        kwargs['obstacles'] = [Obstacle(7, 'person', .95, (239., 188., 318., 350.))]
    if defect == 'red':
        kwargs['signal'] = TrafficSignal(state='red', raw_state='red')
    if defect == 'wiper':
        kwargs['blocked'] = True
    for i in range(3, 9):
        branch = choose(planner, road, i*.15, **kwargs)
        assert branch is not None and not branch.valid and branch.polygon_px is None


@pytest.mark.parametrize('direction', [-1, 1])
def test_speed_readout_jitter_at_a_stop_does_not_move_the_exit(planner, direction):
    _enter_turn(planner, direction)
    # A 0.1 km/h readout also occurs on braked frames. Over 900 ms the
    # vehicle cannot plausibly move sideways by 1.6 m to a different path.
    for i, offset in enumerate((3.1, 2.7, 2.3, 1.9, 1.9, 1.9), 3):
        branch = planner.update(_one_exit(direction, offset), i*.15, .1/3.6,
                                signal=TrafficSignal(), obstacles=(), marked=None, lane=None, blocked=False)
        assert branch is not None and not branch.valid
    for i in (9, 10, 11):
        recovered = choose(planner, _one_exit(direction), i*.15)
    assert recovered.valid and direction*recovered.target_y_m > 1.


def test_restart_in_the_same_turn_with_an_off_path_patch_in_every_camera_mode(replay):
    blank = road_image(sides=())
    car = (234, 'car', .96, (260., 200., 380., 365.))

    def exposures(mask):
        for _ in range(6):
            yield blank, (), 'none'
        mask[:] = _scattered(1)[::2, ::2]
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
        for r in trace[-3:]:
            guide = r.road_guidance
            assert r.advisory.state == 'SLOW' and r.steering_wheel_turn.valid, profile
            assert guide.valid and guide.source == 'visual_fork' and guide.restart_path_verified
            assert guide.vehicle_anchored and guide.target_y_m == pytest.approx(1.715, abs=.06)
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile


@pytest.mark.parametrize('color, state, transition', [
    (GREEN, 'green', 'clear'), (RED, 'red', 'clear'), (YELLOW, 'yellow', 'clear'),
    (GREEN, 'green', 'stopped'), (GREEN, 'green', 'no_lane'), (GREEN, 'green', 'occluded'),
    (GREEN, 'green', 'wrong_age'), (GREEN, 'green', 'old_green'), (GREEN, 'green', 'signal'),
    (GREEN, 'green', 'stop'), (GREEN, 'green', 'warning'),
])
def test_next_unlit_fork_after_a_signal_requires_a_previous_clear_and_new_road(planner, color, state, transition):
    detector = TrafficLightRecognizer(load_config(), CAM.width, CAM.height)
    tracking = MarkedLane(load_config(), CAM, VEH)
    image, box = housing(color, at=(285, 120))
    image = image[:CAM.height, :CAM.width].copy()
    blank, paint = road_image(sides=()), np.minimum(road_image(), 150)
    straight, fork = surface(False), surface()
    for i in range(6):
        signal = detector.update(image, [light(box)], i*.15, 0., CAM.fx)
        assert choose(planner, straight, i*.15, signal=signal) is None
    assert signal.state == signal.raw_state == state
    # The last confirmed colour leaves the frame. The recognizer retains
    # its timestamp after its short colour hold has ended.
    for i in range(6, 30):
        pavement = straight if i < 24 else fork
        frame = paint if i < 24 and transition != 'no_lane' else blank
        speed = 0. if transition == 'stopped' else 1.8
        blocked = i < 24 and transition == 'occluded'
        signal = detector.update(frame, [], i*.15, 0., CAM.fx)
        if i >= 24:
            assert signal.state == signal.raw_state == 'none'
            if transition == 'wrong_age':
                signal.observation_age_s += .1
            if transition == 'old_green':
                signal = replace(signal, state='green', raw_state='green')
            if transition == 'signal':
                signal.lamps = [TrafficLamp((285., 120., 310., 139.), .7, 'off', relevant=True)]
            if transition == 'stop':
                signal.stop = StopTarget('stop_line', 4.)
            if transition == 'warning' and i == 24:
                signal.raw_state = 'yellow'
        marked = tracking.update(frame, pavement, i*.15, speed, blocked, crossing_signal=signal)
        route = planner.update(pavement, i*.15, speed, signal=signal, obstacles=(), marked=marked,
                               lane=tracking.lane, unmarked_fork=tracking.unmarked_fork, blocked=blocked)
        if state == 'green' and transition == 'clear' and i >= 26:
            assert route is not None and route.valid and route.source == 'visual_fork'
        else:
            assert route is None


def test_an_unknown_historical_signal_cannot_grant_a_choice(planner):
    fork = surface()
    for i in range(1, 16):
        t = i*.15
        signal = TrafficSignal(observation_age_s=t)
        assert choose(planner, fork, t, signal=signal) is None


@pytest.mark.parametrize('direction', [-1, 1])
def test_yaw_in_an_already_chosen_unlit_bend_keeps_measuring_that_road(planner, direction):
    detector = TrafficLightRecognizer(load_config(), CAM.width, CAM.height)
    planner.rng.seed(0 if direction > 0 else 1)
    blank = road_image(sides=())
    for i in range(9):
        t = i*.15
        # The recognizer labels a high yaw rate as turning even when no
        # signal heads are present. Both roads remain visible in this bend.
        yaw = 0. if i < 3 else direction*11.
        signal = detector.update(blank, [], t, yaw, CAM.fx)
        pavement = _turning_fork(-direction*.2*max(i-2, 0))
        branch = planner.update(pavement, t, 2.7, signal=signal, obstacles=(),
                                marked=None, lane=None, blocked=False)
        if i >= 2:
            assert signal.turning == (i >= 3)
            assert branch.valid and branch.source == 'visual_fork'
            assert direction*branch.target_y_m == pytest.approx((3.-.2*(i-2))*.49, abs=.06)


@pytest.mark.parametrize('case', ['new', 'braked', 'starting', 'interrupted', 'obscured', 'light', 'off',
                                  'stop_line', 'pedestrian', 'unseen', 'different', 'handoff'])
def test_turning_does_not_grant_a_new_route_a_start_or_a_lost_view(planner, case):
    if case == 'starting':
        for i in range(3):
            previous = planner.update(surface(), i*.15, 0., signal=TrafficSignal(), obstacles=(),
                                      marked=None, lane=None, blocked=False)
        assert previous.valid
    elif case != 'new':
        _enter_turn(planner, 1)
    signal = TrafficSignal(turning=True)
    pavement = surface()
    obstacles = []
    if case == 'light':
        signal.raw_state = 'yellow'
    if case == 'off':
        signal.lamps = [TrafficLamp((285., 120., 310., 139.), .7, 'off', relevant=True)]
    if case == 'stop_line':
        signal.stop = StopTarget('stop_line', 5.)
    if case == 'pedestrian':
        obstacles = [Obstacle(8, 'person', .93, (300., 215., 343., 364.))]
    if case == 'unseen':
        pavement[305:310] = 0.
    if case == 'different':
        pavement = _turning_fork(-1.)
    if case == 'handoff':
        pavement = surface(False)
    for i in range(3, 9):
        t = i*.15 + (1. if case == 'interrupted' else 0.)
        branch = planner.update(pavement, t, .1/3.6 if case == 'braked' else 2.7,
                                signal=signal, obstacles=obstacles, marked=None, lane=None,
                                blocked=case == 'obscured')
        if case == 'new':
            assert branch is None
        else:
            assert branch is not None and not branch.valid
