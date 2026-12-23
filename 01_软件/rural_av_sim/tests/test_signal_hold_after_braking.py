"""An occlusion during the brake stroke must not count as green."""
from dataclasses import replace
import math

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal
from test_camera_stop_stability import PROFILES, profile


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_confirmed_stop_survives_occlusion_before_speed_reaches_zero(path, color):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    light = TrafficSignal(state=color, raw_state=color, stop=StopTarget('stop_line', 3.1),
                          stop_measured=True)
    assert fsm.update(road, [], 0., True, light, 2.7, corridor_verified=True).state == 'WAIT'
    # The lamp disappears above the camera as the vehicle brakes. Even
    # eight clear road frames do not establish permission to enter.
    for i, speed in enumerate([1.2, .6, .1, math.nan] + [0.]*12, 1):
        assert fsm.update(road, [], i*.15, True, TrafficSignal(), speed).state == 'WAIT'
    green = TrafficSignal(state='green', raw_state='green')
    for i, bad in enumerate([replace(green, turning=True), replace(green, observation_age_s=.25),
                             replace(green, enabled=False), replace(green, raw_state='none'),
                             replace(green, raw_state='yellow'), None]):
        assert fsm.update(road, [], 3.+i*.15, True, bad, 0.).state == 'WAIT'
    assert fsm.update(road, [], 4., True, green, 0.).state == 'CRUISE'


def test_stop_signal_covered_by_a_higher_priority_obstacle_is_not_lost():
    fsm = AdvisoryFSM(profile(None))
    road = RoadGeometry(status='ok')
    child = Obstacle(8, 'person', .9, (205., 185., 320., 470.), in_corridor=True, zone='truncated')
    red = TrafficSignal(state='red', raw_state='red')
    assert fsm.update(road, [child], 0., True, red, 2.).state == 'STOP'
    for i in range(1, 16):
        result = fsm.update(road, [], i*.2, True, TrafficSignal(), 0.)
        assert result.state in ('STOP', 'WAIT')
    assert result.state == 'WAIT'
    fsm.reset()
    assert fsm.update(road, [], 0., True, TrafficSignal(), 0.).state == 'CRUISE'


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('first', ['red', 'green'])
@pytest.mark.parametrize('green_age', [0., .25])
def test_green_does_not_cancel_a_pedestrian_during_a_detection_gap(path, first, green_age):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    person = Obstacle(9, 'person', .94, (310., 100., 350., 270.), distance_m=3.6,
                      distance_forward_m=3.5, distance_lateral_m=1.22,
                      distance_source='ground_depth_fused', distance_status='measured')
    signal = TrafficSignal(state=first, raw_state=first)
    green = TrafficSignal(state='green', raw_state='none' if green_age else 'green',
                          observation_age_s=green_age)
    assert fsm.update(road, [person], 0., True, signal, 0.).state == 'WAIT'
    assert fsm.update(road, [], .15, True, green, 0.).state == 'WAIT'
    assert fsm.update(road, [person], .30, True, green, 0.).state == 'WAIT'
    current = TrafficSignal(state='green', raw_state='green')
    for i in range(1, 8):
        assert fsm.update(road, [], .30+i*.15, True, current, 0.).state == 'WAIT'
    assert fsm.update(road, [], 1.50, True, current, 0.).state == 'CRUISE'
