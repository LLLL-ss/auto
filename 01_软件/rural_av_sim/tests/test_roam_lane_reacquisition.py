"""A stopped vehicle may reacquire the same selected bend between two visible road edges."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH
from test_roaming import planner, surface
from test_roaming_continuity import _enter_turn
from test_roaming_modes import PROFILES, _decisions, _fork, replay


def _bend(direction, *, dash_side=1, phase=0., extra_stripe=False, half_width=1.75, camera=CAM):
    # A 3.5 m lane with a solid edge opposite 3 m dashes and 3 m gaps.
    v, u = np.indices((camera.height, camera.width))
    x, y = camera.image_to_ground(u, v)
    lateral = (y-direction*.035*x*x) / np.hypot(1., .07*x)
    road = ((x <= 18.) & (np.abs(lateral) <= half_width)).reshape(v.shape)
    stripe = np.abs(np.abs(lateral)-1.75) < .07
    stripe &= (np.sign(lateral) != direction*dash_side) | ((x-phase) % 6. < 3.)
    if extra_stripe:
        stripe |= np.abs(lateral-.6) < .07
    image = np.full((*v.shape, 3), 90, np.uint8)
    image[((x <= 18.) & stripe).reshape(v.shape)] = 205
    return image, road.astype(np.float32)


@pytest.mark.parametrize('direction, dash_side, phase', [(1, 1, 0.), (-1, -1, 1.)])
def test_same_bend_after_a_car_clears_in_each_camera_mode(replay, direction, dash_side, phase):
    blank = road_image(sides=())
    image, road = _bend(direction, dash_side=dash_side, phase=phase)
    car = (212, 'car', .97, (260., 200., 380., 365.))

    def frames(mask):
        for _ in range(7):
            yield blank, (), 'none'
        mask[:] = road[::2, ::2]
        for _ in range(4):
            yield blank, (car,), 'none'
        for _ in range(16):
            yield image, (), 'none'

    reference = None
    for profile in PROFILES:
        mask = _fork()
        trace = replay(profile, mask, frames(mask), speed_kmh=0., seed=0 if direction > 0 else 1)
        assert trace[6].road_guidance.valid and direction*trace[6].road_guidance.target_y_m > 1.
        assert all(r.advisory.state in ('STOP', 'WAIT') for r in trace[7:18])
        for frame in trace[-3:]:
            guide, lane = frame.road_guidance, frame.lane_estimate
            assert lane.valid and min(lane.left_continuous_m, lane.right_continuous_m) < 5.
            assert guide.valid and guide.source == 'painted_lane', (profile, guide.reason)
            assert guide.vehicle_anchored and guide.restart_path_verified and not guide.pavement_unverified
            assert guide.observation_age_s == 0. and direction*guide.target_y_m == pytest.approx(1.715, abs=.06)
            assert frame.advisory.state in ('SLOW', 'CRUISE') and frame.steering_wheel_turn.valid
            assert direction*frame.steering_wheel_turn.filter_target_deg > 0.
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, profile


@pytest.mark.parametrize('fy, supported', [(150., False), (200., True)])
def test_far_dash_needs_distinct_camera_rows(fy, supported):
    camera = replace(CAM, fy=fy)
    image, road = _bend(1, phase=2., camera=camera)
    tracker = MarkedLane(load_config(), camera, VEH)
    for t in (0., .15, .30):
        marked = tracker.update(image, road, t, 0., False)
    depths = np.arange(8., 9., .25)
    _, rows = camera.ground_to_image(depths, -tracker.lane.center(depths))
    assert (len(np.unique(np.rint(rows))) == 4) == supported
    assert marked.valid and marked.paired_dashes == supported


@pytest.mark.parametrize('case', ['clear', 'single_dash', 'divider', 'stop_bar', 'zebra', 'wide', 'narrow', 'another_exit',
                                  'hole', 'other_side', 'stale', 'wiper', 'car', 'person', 'bicycle', 'red',
                                  'yellow', 'pending', 'unknown', 'green', 'unlit_head', 'stop_line', 'yaw'])
def test_dashed_handoff_requires_current_unambiguous_road_and_fresh_votes(planner, case):
    _enter_turn(planner, 1)
    tracker = MarkedLane(load_config(), CAM, VEH)
    image, road = _bend(1)
    if case == 'zebra':
        tracker.zebra.update = lambda image, t: 1. <= t <= 1.5
    clear_frames = 0
    for i in range(3, 16):
        # Interrupt after the first two valid votes and require a full new set.
        altered = case != 'clear' and 7 <= i <= 10
        t, signal, obstacles = i*.15, TrafficSignal(), []
        pixels, mask = image, road
        blocked = altered and case == 'wiper'
        if altered:
            if case == 'single_dash':
                pixels, _ = _bend(1, phase=4.)
            elif case == 'divider':
                pixels, _ = _bend(1, extra_stripe=True)
            elif case == 'stop_bar':
                pixels = image.copy()
                pixels[347:352] = 205
            elif case == 'wide':
                mask = surface(False)
            elif case == 'narrow':
                _, mask = _bend(1, half_width=1.38)
            elif case == 'another_exit':
                mask = surface()
            elif case == 'hole':
                mask = road.copy()
                mask[273, 211:219] = 0.
            elif case == 'other_side':
                pixels, mask = _bend(-1)
            elif case in ('car', 'person', 'bicycle'):
                obstacles = [Obstacle(3, case, .96, (189., 217., 259., 301.))]
            elif case in ('red', 'yellow', 'green', 'unknown'):
                signal.state = signal.raw_state = case
            elif case == 'pending':
                signal.raw_state = 'yellow'
            elif case == 'unlit_head':
                signal.lamps = [TrafficLamp((285., 120., 310., 139.), .7, 'off', relevant=True)]
            elif case == 'stop_line':
                signal.stop = StopTarget('stop_line', 3.)
            elif case == 'yaw':
                signal.turning = True
        marked = tracker.update(pixels, mask, t, 0., blocked, obstacles=obstacles, crossing_signal=signal)
        if altered and case == 'stale':
            marked = replace(marked, observation_age_s=.15)
        route = planner.update(mask, t, 0., signal=signal, obstacles=obstacles, marked=marked,
                               lane=tracker.lane, blocked=blocked, unmarked_fork=tracker.unmarked_fork)
        clear_frames = clear_frames+1 if not altered and marked and marked.valid else 0
        if clear_frames == 3:
            assert route is None and planner.chosen_end is None and not planner.through
            return
        assert route is not None and not route.valid and route.polygon_px is None, (case, i)
        assert planner.chosen_end > 3. and not planner.through
    pytest.fail('The selected road did not return after the obstruction cleared')
