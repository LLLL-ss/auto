"""Reconfirm a continuous marked bend after a vehicle has obscured a side opening."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH
from test_roaming import planner
from test_roaming_modes import PROFILES, _side_road, replay


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('bend', [-.017, .017])
def test_stopped_on_marked_bend_rechecks_the_lane_after_traffic(replay, bend, profile):
    car = (8, 'car', .96, (260., 200., 380., 365.))
    blank, paint = road_image(sides=()), np.minimum(road_image(bend), 150)
    frames = [(blank, (), 'none')]*5 + [(paint, (car,), 'none')]*4 + [(paint, (), 'none')]*15
    trace = replay(profile, _side_road(), frames, speed_kmh=0.)
    assert trace[4].steering_wheel_turn.status == 'side_opening'
    assert all(r.advisory.state in ('WAIT', 'STOP') for r in trace[5:13])
    for frame in trace[-3:]:
        guide = frame.road_guidance
        assert frame.lane_estimate.valid and guide.valid, guide.reason
        assert guide.source == 'painted_lane' and guide.vehicle_anchored and guide.restart_path_verified
        assert frame.steering_wheel_turn.valid and frame.advisory.state == 'SLOW'
        assert guide.target_y_m == pytest.approx(-49*bend, abs=.06)


def test_visible_stop_bar_between_unbroken_lane_edges_cancels_bend_clearance(planner):
    tracker = MarkedLane(load_config(), CAM, VEH)
    image, road = np.minimum(road_image(-.017), 150), _side_road()
    stop = image.copy()
    stop[344:348, 220:420] = 205
    for i in range(12):
        t = i*.15
        marked = tracker.update(stop if 5 <= i <= 8 else image, road, t, 0., False)
        lane = tracker.lane
        assert min(lane.left_continuous_m, lane.right_continuous_m) >= 7.
        planner.update(road, t, 0., signal=TrafficSignal(), obstacles=(), marked=marked,
                       lane=lane, blocked=False)
        assert planner.through == (i in (4, 11))


@pytest.mark.parametrize('phase, clear', [(0., True), (4., False)])
def test_one_dash_cannot_replace_two_separate_visible_dashes(planner, phase, clear):
    tracker = MarkedLane(load_config(), CAM, VEH)
    v, u = np.indices((CAM.height, CAM.width))
    x, y = CAM.image_to_ground(u, v)
    lateral = (y-.017*x*x)/np.hypot(1., .034*x)
    stripes = (np.abs(np.abs(lateral)-1.75) < .07) & ((lateral > 0) | ((x-phase) % 6. < 3.))
    image = np.full((*v.shape, 3), 70, np.uint8)
    image[stripes.reshape(v.shape)] = 205
    road = _side_road()
    for i in range(7):
        t = i*.15
        marked = tracker.update(image, road, t, 0., False)
        planner.update(road, t, 0., signal=TrafficSignal(), obstacles=(), marked=marked,
                       lane=tracker.lane, blocked=False)
        assert planner.through == (clear and i >= 4)
    assert marked.valid and tracker.lane.right_continuous_m < 4.


@pytest.mark.parametrize('defect', ['car', 'red', 'green', 'stop_line', 'head', 'yaw', 'stale', 'short',
                                     'sparse', 'missing', 'blocked', 'reversed'])
def test_bend_needs_three_new_clear_views_after_interruption(planner, defect):
    tracker = MarkedLane(load_config(), CAM, VEH)
    image, road = np.minimum(road_image(-.017), 150), _side_road()
    for i in range(8):
        t = .15*i
        marked = tracker.update(image, road, t, 0., False)
        lane, signal, obstacles, mask = tracker.lane, TrafficSignal(), (), road
        if i == 4:
            if defect == 'car':
                obstacles = [Obstacle(1, 'car', .95, (260., 200., 380., 365.))]
            elif defect in ('red', 'green'):
                signal.state = signal.raw_state = defect
            elif defect == 'stop_line':
                signal.stop = StopTarget('stop_line', 5.)
            elif defect == 'head':
                signal.lamps = [TrafficLamp((285., 120., 310., 139.), .7, 'off', relevant=True)]
            elif defect == 'yaw':
                signal.turning = True
            elif defect == 'stale':
                marked = replace(marked, observation_age_s=.15)
            elif defect == 'short':
                lane = replace(lane, extent_m=7.25)
            elif defect == 'sparse':
                lane = replace(lane, right_rows=4, right_continuous_m=.25)
            elif defect == 'missing':
                mask = road.copy()
                mask[136:139] = 0.  # Beyond the steering target but still in the observed road.
            elif defect == 'reversed':
                lane = replace(lane, quadratic=-lane.quadratic)
        planner.update(mask, t, 0., signal=signal, obstacles=obstacles, marked=marked, lane=lane,
                       blocked=defect == 'blocked' and i == 4)
        assert planner.through == (i == 7)
