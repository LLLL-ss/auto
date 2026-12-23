"""Restart on newly observed unmarked pavement after an actual stop."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.road_guidance import CrawlSpeedGate, VisibleRoadGuidance
from ruralav.types import Obstacle, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_road_guidance import scene
from test_vehicle_anchored_guidance import near_pavement


@pytest.mark.parametrize('path', PROFILES)
def test_unmarked_road_recovers_after_vehicle_leaves_even_after_crawl_expires(path):
    cfg = profile(path)
    _, cam, road = scene(0.)
    mask = near_pavement(cam, lambda x: 0.)
    visible = VisibleRoadGuidance(cfg, cam)
    anchor = VehicleAnchoredGuidance(cfg, [cam])
    steering = CorridorSteeringEstimator(cfg)
    gate, fsm = CrawlSpeedGate(cfg), AdvisoryFSM(cfg)
    blocker = Obstacle(234, 'car', .9, (500., 375., 780., 630.), in_corridor=True,
                       zone='near', x_m=1.7)
    states = []
    for i in range(60):
        t = i*.125
        speed = 2.2 if i < 4 else 0.
        obstacles = [blocker] if 3 <= i < 7 else []
        s = gate.update(speed, t)
        candidate = visible.update(road, t, s)
        assert not candidate.near_connected
        band = anchor.update(candidate, None, t, mask, s, boxes=[o.box for o in obstacles])
        turn = steering.update(None, t, band)
        advice = fsm.update(road, obstacles, t, True, TrafficSignal(), speed,
                            corridor_available=band.valid, corridor_verified=band.valid)
        states.append((advice.state, turn.valid))
    assert states[3][0] == 'STOP'
    assert all(s[0] == 'STOP' for s in states[7:14])
    assert states[14] == ('CRUISE', True)
    assert not gate.held and band.speed_mps == 0.
    assert states[-1] == ('CRUISE', True) and abs(turn.angle_deg) < .1


@pytest.mark.parametrize('defect', ['object', 'gap', 'distant_only', 'no_mask', 'side_crop',
                                     'unverified', 'stale', 'low_confidence', 'negative', 'unknown',
                                     'motion', 'lost_anchor'])
def test_display_band_alone_cannot_authorize_stationary_steering(defect):
    cfg, cam, road = scene(0.)
    cfg['steering_wheel'] = {'wheelbase_m': 2.7, 'steering_ratio': 15.}
    visible = VisibleRoadGuidance(cfg, cam)
    anchor = VehicleAnchoredGuidance(cfg, [cam])
    mask = near_pavement(cam, lambda x: 0.)
    if defect == 'gap':
        mask[540:550, 621:670] = 0
    if defect == 'distant_only':
        mask = road.support_mask
    if defect == 'no_mask':
        mask = None
    for i in range(6):
        g = visible.update(road, i*.15, 0.)
    assert g.valid and not g.near_connected
    if defect == 'side_crop':
        g = replace(g, partially_visible=True)
    boxes = [(580., 315., 720., 370.)] if defect == 'object' else []
    g = anchor.update(g, None, 1., mask, 0., boxes=boxes)
    changes = {'stale': dict(observation_age_s=.1), 'unverified': dict(pavement_unverified=True),
               'low_confidence': dict(confidence=.2), 'negative': dict(speed_mps=-1.),
               'unknown': dict(speed_mps=math.nan), 'motion': dict(source='motion_trend_guidance'),
               'lost_anchor': dict(vehicle_anchored=False)}
    g = replace(g, **changes.get(defect, {}))
    steering = CorridorSteeringEstimator(cfg)
    for i in range(6):
        assert not steering.update(None, 1.+i*.15, g).valid
