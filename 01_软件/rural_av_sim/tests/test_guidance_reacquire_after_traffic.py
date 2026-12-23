"""Unmarked road recovery uses current observations through a stopped queue."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.road_guidance import CrawlSpeedGate, VisibleRoadGuidance
from test_camera_stop_stability import PROFILES, profile
from test_road_guidance import scene
from test_vehicle_anchored_guidance import near_pavement


@pytest.mark.parametrize('path', PROFILES)
def test_expiring_crawl_floor_does_not_interrupt_fresh_road_after_queue(path):
    cfg = profile(path)
    _, camera, road = scene(0.)
    clear = near_pavement(camera, lambda x: 0.)
    hidden = np.zeros_like(clear)
    gate = CrawlSpeedGate(cfg)
    visible = VisibleRoadGuidance(cfg, camera)
    anchor = VehicleAnchoredGuidance(cfg, [camera])
    steering = CorridorSteeringEstimator(cfg)
    # The car ahead blocks the start, then leaves. Keep the ego car stopped
    # while several seconds of independent, clear road observations arrive.
    for i in range(30):
        t = i * .25
        speed = gate.update(2.2 if i < 4 else 0., t)
        blocked = 4 <= i < 8
        pavement = hidden if blocked else clear
        boxes = [(500., 375., 780., 630.)] if blocked else []
        candidate = visible.update(replace(road, support_mask=pavement), t, speed)
        band = anchor.update(candidate, None, t, pavement, speed, boxes=boxes)
        turn = steering.update(None, t, band)
        if blocked:
            assert not band.restart_path_verified and not turn.valid
        if i >= 10:
            assert band.restart_path_verified and turn.valid, (t, speed, band.reason)
            assert band.observation_age_s == 0. and abs(turn.angle_deg) < 1.
    assert not gate.held and band.speed_mps == 0.


def test_expiry_still_requires_current_ground_and_fresh_confirmations():
    cfg = profile(None)
    _, camera, road = scene(0.)
    visible = VisibleRoadGuidance(cfg, camera)
    gate = CrawlSpeedGate(cfg)
    missing = replace(road, support_mask=np.zeros_like(road.support_mask))
    for i in range(4):
        t = i * .25
        moving = visible.update(road, t, gate.update(2.2, t))
    assert moving.valid
    # Never inherit the moving road at the physical stop, even while the
    # display floor is active and pavement still looks identical.
    stopped = visible.update(road, 1., gate.update(0., 1.))
    assert gate.held and not stopped.valid
    for i in range(5, 25):
        t = i * .25
        g = visible.update(missing if i >= 22 else road, t, gate.update(0., t))
        if i >= 22:
            assert not g.valid
    assert not gate.held
    rebuilt = [visible.update(road, t, gate.update(0., t))
               for t in (6.25, 6.25, 6.5, 6.75)]
    assert [g.valid for g in rebuilt] == [False, False, False, True]
    assert rebuilt[-1].speed_mps == 0. and rebuilt[-1].observation_age_s == 0.


@pytest.mark.parametrize('source', ['visible_road_guidance', 'visual_fork', 'painted_lane'])
def test_close_blocker_revokes_a_repeated_start_without_reusing_old_steering(source):
    cfg = profile(None)
    _, camera, road = scene(0.)
    pavement = near_pavement(camera, lambda x: 0.)
    visible = VisibleRoadGuidance(cfg, camera)
    anchor = VehicleAnchoredGuidance(cfg, [camera])
    steering = CorridorSteeringEstimator(cfg)
    for i in range(6):
        t = i * .125
        candidate = replace(visible.update(road, t, 0.), source=source)
        clear = anchor.update(candidate, None, t, pavement, 0.)
        turn = steering.update(None, t, clear)
    assert clear.restart_path_verified and turn.valid
    # A later detection for the same exposure cuts the entire start band.
    blocked = anchor.update(candidate, None, t, pavement, 0., boxes=[(500., 360., 780., 690.)])
    assert not blocked.valid
    rejected = steering.update(None, t, blocked)
    assert not rejected.valid and not np.isfinite(rejected.vehicle_target_deg)
    assert not steering.update(None, t, clear).valid
    fresh = anchor.update(replace(visible.update(road, t + .125, 0.), source=source),
                          None, t + .125, pavement, 0.)
    assert fresh.restart_path_verified and steering.update(None, t + .125, fresh).valid
