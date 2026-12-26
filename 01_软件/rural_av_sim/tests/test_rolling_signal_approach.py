"""Regulating speed on a verified approach must not latch a distant stop."""
from dataclasses import replace
import math

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import StopTarget, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import ok_road


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('kind', ['pair', 'tracked', 'measured'])
def test_deceleration_during_an_approach_does_not_latch_a_stop(path, kind):
    fsm = AdvisoryFSM(profile(path))
    stop = {'pair': VisualStop('none', approach=True),
            'tracked': VisualStop('stop_line', 8.2, approach=True),
            'measured': StopTarget('stop_line', 8.2)}[kind]
    red = TrafficSignal(state='red', raw_state='red', stop=stop,
                        stop_measured=kind == 'measured', light_distance_m=40.68)
    speeds = (8., 5.5, 2.9, 2.3, 2.2, 2.5, 4.5)
    states = [fsm.update(ok_road(), [], i*.2, True, red, v/3.6, corridor_verified=True).state
              for i, v in enumerate(speeds)]
    assert states == ['SLOW'] * len(speeds)
    close = replace(red, stop=VisualStop('stop_line', 2.6, approach=False))
    assert fsm.update(ok_road(), [], 1.4, True, close, 2.3/3.6, corridor_verified=True).state == 'WAIT'
    for i in range(12):
        observation = red if i % 2 else None
        assert fsm.update(ok_road(), [], 1.6+i*.2, True, observation, .65, corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize('speed', [0., .03, .2, -.6, math.nan, math.inf])
def test_stop_or_speed_noise_cannot_authorize_an_approach(speed):
    red = TrafficSignal(state='red', raw_state='red', stop=VisualStop('none', approach=True),
                        light_distance_m=40.68)
    assert AdvisoryFSM(profile(None)).update(ok_road(), [], .1, True, red, speed,
                                             corridor_verified=True).state == 'WAIT'


def test_a_visible_queue_approaches_the_front_car_before_waiting():
    fsm = AdvisoryFSM(profile(None))
    far = TrafficSignal(state='red', raw_state='red', light_distance_m=45.,
                        stop=StopTarget('lead_vehicle', 20., observation_age_s=0.))
    assert fsm.update(ok_road(), [], .1, True, far, 2.7,
                      corridor_verified=True).state == 'SLOW'

    near = TrafficSignal(state='red', raw_state='red', light_distance_m=45.,
                         stop=StopTarget('lead_vehicle', 4., observation_age_s=0.))
    assert fsm.update(ok_road(), [], .2, True, near, 2.7,
                      corridor_verified=True).state == 'WAIT'


def test_an_unlocated_visual_approach_keeps_crawling_until_the_stop_margin():
    fsm = AdvisoryFSM(profile(None))
    signal = TrafficSignal(state='red', raw_state='red', light_distance_m=45.,
                           stop=VisualStop('none', approach=True))
    assert fsm.update(ok_road(), [], .1, True, signal, .39,
                      corridor_verified=True).state == 'SLOW'
    assert fsm.update(ok_road(), [], .2, True, signal, .20,
                      corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize('case', ['stale', 'unverified', 'unmeasured', 'too_close', 'turning'])
def test_crawling_does_not_bypass_evidence_or_stopping_margin(case):
    signal = TrafficSignal(state='red', raw_state='red', turning=case == 'turning',
                           observation_age_s=.15 if case == 'stale' else 0.,
                           stop=StopTarget('stop_line', 2.65 if case == 'too_close' else 9.),
                           stop_measured=case != 'unmeasured')
    advice = AdvisoryFSM(profile(None)).update(ok_road(), [], .2, True, signal, .64,
                                               corridor_verified=case != 'unverified')
    assert advice.state == 'WAIT'
