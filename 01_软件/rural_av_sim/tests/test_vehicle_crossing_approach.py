"""A car can be outside the lane now and entering it before the next stop."""
import math

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, TrafficSignal
from test_camera_stop_stability import PROFILES, profile


def approach(side=1):
    # Three measured positions before the intervening missed detection.
    rows = [(207., 241., 7.05, 2.70), (212., 261., 6.40, 2.15), (227., 282., 6.75, 1.79)]
    out = []
    for i, (left, right, forward, lateral) in enumerate(rows):
        if side < 0:
            left, right = 640.-right, 640.-left
        box = (left, 240., right, 267.+3.*i)
        out.append(Obstacle(30, 'car', .71, box, detector_box=box, edge_flank=True,
                            distance_m=math.hypot(forward, lateral), distance_forward_m=forward,
                            distance_lateral_m=lateral*side, distance_source='ground_depth_fused',
                            distance_status='low' if i == 2 else 'estimated'))
    return out


def observe(fsm, objects, t, *, speed=2.7, yaw=0., calibrated=True, signal=None):
    return fsm.update(RoadGeometry(status='ok', confidence=.9), objects, t, calibrated,
                      speed_mps=speed, yaw_rate_deg_s=yaw, corridor_verified=True, signal=signal)


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_inward_vehicle_is_a_blocker_even_before_it_enters_the_corridor(path, side):
    fsm = AdvisoryFSM(profile(path))
    a, b, c = approach(side)
    assert observe(fsm, [a], 1.).state == 'CRUISE'
    assert observe(fsm, [b], 1.25).state == 'CRUISE'
    wait = observe(fsm, [c], 1.48)
    assert (wait.state, wait.blocker_index, wait.blocker_kind) == ('WAIT', 0, 'ahead')
    assert not c.in_corridor and c.edge_flank
    green = TrafficSignal(state='green', raw_state='green')
    for i in range(1, fsm.release):
        assert observe(fsm, [], 1.48 + .2*i, signal=green).state == 'WAIT'
    assert observe(fsm, [], 1.48 + .2*fsm.release, signal=green).state == 'CRUISE'


@pytest.mark.parametrize('fault', ['parked', 'outward', 'growing', 'off_axis', 'gap', 'missing',
                                   'weak', 'occluded', 'borrowed', 'flow', 'new_id', 'conflict',
                                   'no_box', 'turning', 'no_yaw', 'no_scale', 'no_speed', 'far',
                                   'stopped', 'reverse', 'time_repeat', 'old', 'reset'])
def test_approach_requires_continuous_translation_and_independent_current_ranges(fault):
    fsm = AdvisoryFSM(profile(None))
    a, b, c = approach()
    opts = {}
    t = 1.48
    if fault == 'parked':
        a.distance_lateral_m = b.distance_lateral_m = c.distance_lateral_m
    elif fault == 'outward':
        a, c = c, a
        a.distance_status = 'estimated'
    elif fault == 'growing':
        c.detector_box = (202., 240., 302., 278.)
    elif fault == 'off_axis':
        for ob in (a, b, c):
            ob.distance_lateral_m += 3.
    elif fault == 'gap':
        t = 1.76
    elif fault == 'weak':
        b.distance_status = 'low'
    elif fault == 'occluded':
        b.wiper_contact_occluded = True
    elif fault == 'borrowed':
        c.distance_borrowed = True
    elif fault == 'flow':
        c.detection_source = 'optical_flow'
    elif fault == 'new_id':
        c.track_id = 39
    elif fault == 'conflict':
        b.distance_conflict = True
    elif fault == 'no_box':
        c.detector_box = None
    elif fault in ('turning', 'no_yaw'):
        opts['yaw'] = 4. if fault == 'turning' else math.nan
    elif fault == 'no_scale':
        opts['calibrated'] = False
    elif fault in ('no_speed', 'stopped'):
        opts['speed'] = math.nan if fault == 'no_speed' else 0.
    elif fault == 'far':
        for ob in (a, b, c):
            ob.distance_forward_m += 3.
    elif fault == 'reverse':
        c.distance_lateral_m = 2.45
    elif fault == 'time_repeat':
        t = 1.25
    elif fault == 'old':
        c.observation_age_s = .1
    observe(fsm, [a], 1.)
    observe(fsm, [] if fault == 'missing' else [b], 1.25)
    if fault == 'reset':
        fsm.reset()
    assert observe(fsm, [c], t, **opts).state == 'CRUISE'


def test_new_inward_crossing_cannot_replace_a_stronger_emergency():
    fsm = AdvisoryFSM(profile(None))
    a, b, c = approach()
    observe(fsm, [a], 1.)
    observe(fsm, [b], 1.25)
    lead = Obstacle(5, 'car', .96, (260., 230., 380., 320.), in_corridor=True, x_m=2.)
    emergency = observe(fsm, [c, lead], 1.48)
    assert (emergency.state, emergency.blocker_index) == ('STOP', 1)
