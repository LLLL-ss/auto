"""Stationary starts require pavement between the visible bonnet edge and the route."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.road_guidance import VisibleRoadGuidance
from test_clipped_queue import lane_image
from test_local_cruise import road_image
from test_road_guidance import scene
from test_roaming_modes import PROFILES, _fork, replay
from test_vehicle_anchored_guidance import near_pavement


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('bottom', [210, 240])
def test_marked_restart_requires_visible_ground_up_to_the_paint_in_every_mode(replay, path, bottom):
    pavement = np.ones((240, 320), np.float32)
    pavement[:121] = 0.
    # The fixed visible ROI ends at row 210 (exclusive). Paint starts near
    # row 201. A gap in between cannot be filled by the display overlay.
    pavement[204:bottom, 65:255] = 0.
    image = road_image()
    image[408:2*bottom, 130:510] = 15
    trace = replay(path, pavement, [(image, (), 'none')] * 8, speed_kmh=0.)
    assert all(r.advisory.state in ('WAIT', 'STOP') and not r.steering_wheel_turn.valid
               for r in trace[3:]), path


@pytest.mark.parametrize('fork', [False, True])
@pytest.mark.parametrize('bottom', [210, 240])
def test_bonnet_only_does_not_block_confirmed_start(replay, fork, bottom):
    pavement = _fork() if fork else np.ones((240, 320), np.float32)
    pavement[:121] = 0.
    pavement[bottom:] = 0.
    image = road_image(sides=() if fork else (-1, 1))
    image[2*bottom:] = 15
    result = replay(PROFILES[-2], pavement, [(image, (), 'none')] * 8, speed_kmh=0., seed=0)[-1]
    assert result.advisory.state in ('SLOW', 'CRUISE') and result.steering_wheel_turn.valid
    assert result.road_guidance.source == ('visual_fork' if fork else 'painted_lane')
    assert result.road_guidance.restart_path_verified


def test_connector_label_cannot_authorize_a_distant_only_road():
    cfg = load_config()
    _, cam, road = scene(0.)
    x, _ = cam.image_to_ground(np.full(cam.height, cam.cx), np.arange(cam.height))
    mask = road.support_mask.copy()
    mask[x < 10., :] = 0
    road = replace(road, ref_ground=road.ref_ground[road.ref_ground[:, 0] >= 10.], support_mask=mask,
                   conf_parts={**road.conf_parts, 'visible_verge': 1.})
    visible = VisibleRoadGuidance(cfg, cam)
    anchor = VehicleAnchoredGuidance(cfg, [cam])
    steering = CorridorSteeringEstimator(cfg)
    for i in range(12):
        candidate = visible.update(road, i*.15, 0.)
        band = anchor.update(candidate, None, i*.15, mask, 0.)
        turn = steering.update(None, i*.15, band)
    assert candidate.near_connected and candidate.center_ground[0, 0] >= 10.
    assert not band.restart_path_verified and not turn.valid
    # The same distant fit is useful once the ground up to it is observed.
    current = near_pavement(cam, lambda x: 0.)
    for i in range(12, 19):
        candidate = visible.update(road, i*.15, 0.)
        band = anchor.update(candidate, None, i*.15, current, 0.)
        turn = steering.update(None, i*.15, band)
    assert band.restart_path_verified and turn.valid


@pytest.mark.parametrize('gap', ['between_stations', 'last_row', 'masked_corner', 'none'])
def test_unmarked_restart_checks_every_visible_row_not_just_ground_stations(gap):
    cfg = load_config()
    cfg['road']['roi_bottom_ratio'] = .875
    _, cam, road = scene(0.)
    visible = VisibleRoadGuidance(cfg, cam)
    mask = near_pavement(cam, lambda x: 0.)
    mask[630:] = 0
    if gap == 'between_stations':
        mask[624:628, 530:710] = 0
    elif gap == 'last_row':
        mask[629, 400:880] = 0
    elif gap == 'masked_corner':
        mask[614:627, 493:525] = 0
    for i in range(6):
        candidate = visible.update(road, i*.15, 0.)
    assert candidate.valid and not candidate.near_connected
    anchor = VehicleAnchoredGuidance(cfg, [cam])
    band = anchor.update(candidate, None, 1., mask, 0.)
    assert band.restart_path_verified == (gap == 'none')


def test_a_repeated_timestamp_cannot_hide_newly_missing_ground_support():
    cfg = load_config()
    _, cam, road = scene(0.)
    visible = VisibleRoadGuidance(cfg, cam)
    anchor = VehicleAnchoredGuidance(cfg, [cam])
    steering = CorridorSteeringEstimator(cfg)
    pavement = near_pavement(cam, lambda x: 0.)
    for i in range(9):
        candidate = visible.update(road, i*.15, 0.)
        band = anchor.update(candidate, None, i*.15, pavement, 0.)
        turn = steering.update(None, i*.15, band)
    assert band.restart_path_verified and turn.valid
    pavement[615:622, 500:780] = 0
    gap = anchor.update(candidate, None, 1.20, pavement, 0.)
    rejected = steering.update(None, 1.20, gap)
    assert not gap.restart_path_verified and not rejected.valid
    assert not np.isfinite(rejected.vehicle_target_deg)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'lead', 'missing', 'tyre'])
def test_parked_flank_padding_is_not_missing_pavement_but_a_real_gap_still_blocks(replay, side, case):
    pavement = np.zeros((240, 320), np.float32)
    pavement[124:210] = 1.
    image = lane_image(side)
    a, b = (427, 639) if side == 1 else (1, 213)
    boxes = [(5, 'car', .95, (a, 230, b, 393))]
    if case == 'lead':
        boxes.append((8, 'car', .96, (280, 210, 360, 355)))
    if case == 'missing':
        pavement[204:210, 65:255] = 0.
    if case == 'tyre':
        image[321:394, a:b] = 20
    exposures = [(lane_image(side), (), 'none')] * 5 + [(image, boxes, 'none')] * 8
    result = replay(PROFILES[-2], pavement, exposures, speed_kmh=0.)[-1]
    if case == 'clear':
        assert result.obstacles[0].lane_outside and not result.obstacles[0].in_corridor
        assert result.advisory.state in ('CRUISE', 'SLOW') and result.steering_wheel_turn.valid
    else:
        assert result.advisory.state in ('STOP', 'WAIT')
