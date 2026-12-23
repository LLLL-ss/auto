"""Shared camera observations while yielding, approaching and restarting."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.marked_lane import MarkedLane
from ruralav.planning.observation import interrupted
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_clipped_queue import lane_image
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH
from test_roaming import planner
from test_roaming_modes import PROFILES, _side_road, replay


def _red():
    return TrafficSignal(state='red', raw_state='red', light_distance_m=32., lamps=[
        TrafficLamp((293., 212., 297., 219.), .6, 'red', 'round', True),
        TrafficLamp((318., 211., 321., 220.), .6, 'red', 'round', True)])


def test_staggered_analysis_keeps_current_lane_at_red_acquisition():
    # Intervals from the approach in the 22 December recording, frames 54–65.
    times = np.cumsum([0., .186, .122, .224, .130, .301, .086, .305, .163, .133, .356, .181])
    lane = MarkedLane(load_config(), CAM, VEH)
    image, pavement = road_image(), np.ones((240, 320), np.float32)
    for i, t in enumerate(times):
        signal = _red() if i >= 7 else TrafficSignal()
        marked = lane.update(image, pavement, t, 2.7, False, crossing_signal=signal)
        if i >= 2:
            assert marked.valid and marked.observation_age_s == 0., i
        if i >= 7:
            assert lane.approach.current.approach

    # Keep the clock independent from geometry and actual frame loss.
    assert not lane.update(image, pavement, times[-1]+.59, 2.7, False).valid
    assert not lane.update(image, pavement, times[-1]+.75, 2.7, False).valid
    assert lane.update(image, pavement, times[-1]+.90, 2.7, False).valid


@pytest.mark.parametrize('intervals,dt,limit', [
    ([.1, .1, .24, .1, .1], .30, .7),  # one peak cannot corroborate itself
    ([.1, .1, .1, .1, .1], .30, .7),
    ([.301, .086, .305, .163, .133], .356, .35),
    ([.301, .086, .305, .163, .133], .50, .7),
    ([.301, .086, .305, .163, .133], 0., .7),
    ([.301, .086, .305, .163, .133], -.1, .7),
])
def test_jitter_cannot_hide_an_unsupported_gap_or_replayed_image(intervals, dt, limit):
    times = list(np.cumsum([0., *intervals]))
    assert interrupted(times[-1] + dt, times, limit)


@pytest.mark.parametrize('case', [
    'measured', 'tracked', 'flank', 'person', 'lead', 'single', 'other_light', 'old_light',
    'pending', 'stale_range', 'no_bar', 'unlocated', 'beyond_lane', 'reached', 'too_close',
    'stopped', 'fast', 'wiper', 'held', 'unanchored', 'missing_road', 'new_frame', 'other_lane',
    'stopping', 'start_veto', 'long_braking', 'duplicate',
])
def test_side_opening_needs_current_stopping_margin_and_measured_lane(planner, case):
    cfg = load_config()
    lane, fsm = MarkedLane(cfg, CAM, VEH), AdvisoryFSM(cfg)
    fsm.waiting_for_green = case == 'stopping'
    fsm.start_signal_pending = case == 'start_veto'
    if case == 'long_braking':
        fsm.reaction = 4.
    image, road = road_image(), np.ones((240, 320), np.float32)
    speed = {'stopped': 0., 'fast': 4.}.get(case, 2.)
    for i in range(5):
        t, signal = i*.15, _red()
        if case == 'single':
            signal.lamps.pop()
        if case == 'other_light':
            signal.lamps.append(replace(signal.lamps[0], color='green'))
        if case == 'old_light':
            signal.observation_age_s = .15
        if case == 'pending':
            signal.raw_state = 'none'
        marked = lane.update(image, road, t, speed, False)
        if case == 'missing_road' and i == 4:
            road[135:138] = 0.
        obstacles = []
        if case == 'person':
            obstacles.append(Obstacle(1, 'person', .93, (305., 200., 336., 355.)))
        if case == 'flank':
            obstacles.append(Obstacle(2, 'car', .95, (487., 212., 620., 345.)))
        assert planner.update(road, t, speed, signal=signal, obstacles=obstacles,
                              marked=marked, lane=lane.lane, blocked=case == 'wiper') is None
        assert not planner.through and planner.chosen_end is None
    guide = replace(marked, vehicle_anchored=case != 'unanchored',
                    observation_age_s=.12 if case == 'held' else 0.)
    if case == 'other_lane':
        guide = replace(guide, center_ground=guide.center_ground + [0., 1.5], target_y_m=1.5)
    # Range/queue selection happens after lane selection, on the same exposure.
    if case == 'new_frame':
        signal = _red()
    if case == 'duplicate':
        planner.update(road, t, speed, signal=signal, obstacles=(), marked=marked, lane=lane.lane, blocked=False)
    kind = {'lead': 'lead_vehicle', 'no_bar': 'none'}.get(case, 'stop_line')
    gap = {'too_close': 3.4, 'beyond_lane': 13.}.get(case, 8.)
    row = np.nan if case == 'unlocated' else CAM.cy + CAM.fy*CAM.height_m/(gap+.84)
    signal.stop_measured = case not in ('tracked', 'stale_range')
    signal.stop = (VisualStop(kind, gap, row_v=row, approach=True) if case == 'tracked'
                   else StopTarget(kind, gap, row_v=row, reached=case == 'reached'))
    assert planner.can_approach(signal, guide, speed, fsm) == (case in ('measured', 'tracked', 'flank'))


def test_verified_corner_never_fills_a_gap_or_removes_a_second_obstacle(planner):
    lane = MarkedLane(load_config(), CAM, VEH)
    image, road = lane_image(1), _side_road()
    for t in (0., .15, .30):
        marked = lane.update(image, road, t, 0., False)
    guide = replace(marked, vehicle_anchored=True, restart_path_verified=True)
    flank = Obstacle(5, 'car', .95, (427, 230, 639, 393), lane_outside=True)
    cyclist = Obstacle(6, 'bicycle', .95, (410, 300, 451, 397))
    verified = cv2.fillPoly(np.zeros_like(road, np.uint8), [np.rint(lane.band/2).astype(np.int32)], 1)
    verified[:, :210] = 0
    for i, obs in enumerate(([flank], [flank], [flank], [flank, cyclist], [cyclist, flank], [flank])):
        if i == 5:
            road[187:197, 210:220] = 0.
        planner.update(road, .45+i*.15, 0., signal=TrafficSignal(), obstacles=obs,
                       marked=marked, lane=lane.lane, blocked=False, verified_mask=verified.astype(bool))
        assert planner.through == (i == 2)
        if i == 2:
            assert planner.supports(guide)
            # The independent occupancy check runs after route selection.
            flank.in_corridor = True
            assert not planner.supports(guide)
            flank.in_corridor = False
        if i >= 3:
            assert not planner.supports(guide)


@pytest.mark.parametrize('side', [-1, 1])
def test_stopped_car_rechecks_the_same_lane_with_a_parked_flank_and_opening(replay, side):
    # The opening remains in view. First acquire a clear route, then yield to
    # a person. A clipped car stays alongside throughout the restart.
    blank, lane = road_image(sides=()), lane_image(side)
    a, b = (427, 639) if side == 1 else (1, 213)
    flank = (5, 'car', .95, (a, 230, b, 393))
    person = (7, 'person', .95, (300, 200, 340, 355))
    cut_in = lane.copy()
    cut_in[321:394, a:b] = 20
    observations = ([(blank, (), 'none')]*4 + [(lane, (), 'none')]*14
                    + [(lane, (flank,), 'none')]*4 + [(lane, (flank, person), 'none')]*3
                    + [(lane, (flank,), 'none')]*15 + [(cut_in, (flank,), 'none')]*3)
    # Mirror the opening with the car, so the same flank occludes the
    # side-branch detector and cannot independently clear its stop.
    opening = _side_road()
    if side == 1:
        opening = opening[:, ::-1].copy()
    trace = replay(PROFILES[1], opening, observations, speed_kmh=0.)
    assert trace[3].steering_wheel_turn.status == 'side_opening'
    assert trace[17].advisory.state == 'SLOW'
    assert all(r.advisory.state == 'SLOW' for r in trace[18:22])
    assert all(r.advisory.state == 'STOP' for r in trace[22:25])
    assert all(r.advisory.state in ('STOP', 'WAIT') for r in trace[25:27])
    for r in trace[37:40]:
        assert r.advisory.state == 'SLOW' and r.steering_wheel_turn.valid
        assert r.road_guidance.restart_path_verified and r.obstacles[0].lane_outside
    assert all(r.advisory.state in ('STOP', 'WAIT') for r in trace[40:])
