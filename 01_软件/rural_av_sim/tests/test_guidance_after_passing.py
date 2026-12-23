"""Losing the far edge to a passing vehicle must not move a clear near target."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.road_guidance import CrawlSpeedGate, VisibleRoadGuidance
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import lane_image
from test_road_guidance import assert_supported_polygon, scene
from test_roaming_modes import replay  # noqa: F401 - offline pipeline fixture
from test_vehicle_anchored_guidance import near_pavement


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_far_side_occlusion_cuts_the_band_without_steering_off_a_clear_straight(path, side):
    cfg = profile(path)
    _, camera, road = scene(0.)
    visible = VisibleRoadGuidance(cfg, camera, stabilize_extent=False)
    anchor = VehicleAnchoredGuidance(cfg, [camera])
    steering = CorridorSteeringEstimator(cfg)
    clear = near_pavement(camera, lambda x: 0.)
    # The missing wedge moves away beyond the low-speed target at x=13 m.
    # An adjacent strip has a longer view, but getting there would require
    # moving sideways on a straight road. The missing area must stay excluded.
    corner = np.array([[0., .5], [0., 3.2], [3., 3.2], [3., .5]]) * [1., side]
    for i in range(24):
        phase = i % 12
        speed = 2.2 if i < 12 else 0.
        mask = clear.copy()
        if 4 <= phase < 10:
            start = 10. + phase
            pixels = np.column_stack(camera.ground_to_image(*(corner + [start, 0.]).T))
            cv2.fillPoly(mask, [np.rint(pixels).astype(np.int32)], 0)
        t = i * .228
        g = visible.update(replace(road, support_mask=mask), t, speed)
        band = anchor.update(g, None, t, mask, speed)
        turn = steering.update(None, t, band)
        if phase < 4:
            continue
        assert g.valid and g.target_x_m == pytest.approx(13.)
        assert abs(g.target_y_m) < .05
        assert_supported_polygon(g, mask)
        if phase < 10:
            assert g.center_ground[-1, 0] <= start
        else:
            assert g.center_ground[-1, 0] > 24.
        assert turn.valid and abs(turn.angle_deg) < 1.
        if speed == 0.:
            assert band.restart_path_verified


def test_a_crawl_floor_cannot_hide_a_stopped_vehicle_from_the_near_pavement_check():
    cfg, camera, road = scene(0.)
    cfg['steering_wheel'] = {'wheelbase_m': 2.7, 'steering_ratio': 15.}
    gate = CrawlSpeedGate(cfg)
    visible = VisibleRoadGuidance(cfg, camera)
    anchor = VehicleAnchoredGuidance(cfg, [camera])
    steering = CorridorSteeringEstimator(cfg)
    # No ground is visible between the bonnet and x=5 m, even after the
    # object goes away. The old 0.85 m/s display floor bypassed the check.
    for i in range(12):
        t = i * .15
        speed = gate.update(2.2 if i < 4 else 0., t)
        g = visible.update(road, t, speed)
        band = anchor.update(g, None, t, road.support_mask, speed)
        turn = steering.update(None, t, band)
        if i >= 4:
            assert not band.restart_path_verified and not turn.valid


def test_negative_speed_during_a_short_stop_cannot_become_a_positive_crawl():
    cfg = profile(None)
    gate = CrawlSpeedGate(cfg)
    gate.update(2., 0.)
    assert gate.update(-.1, .1) < 0. and not gate.held
    assert gate.update(0., .2) == 0.


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_rechecked_flank_corner_preserves_real_holes_and_recovers_on_new_pavement(replay, path, side):
    # The corner of the detection box overlaps the lane. Rows 191..193
    # are inside both the box and the full-width vehicle path, so blanking
    # them in the independent segmentation must revoke any previous clearance.
    a, b, col = (427, 639, 216) if side > 0 else (1, 213, 102)
    flank = [(5, 'car', .95, (a, 230, b, 393))]
    image = lane_image(side)
    mask = np.zeros((240, 320), np.float32)
    mask[124:210] = 1.

    def exposures():
        for i in range(17):
            mask[191:194, col:col+3] = 0. if 8 <= i < 11 else 1.
            yield image, flank if 4 <= i < 15 else (), 'none'

    trace = replay(path, mask, exposures(), speed_kmh=0.)
    for r in trace[8:11]:
        assert r.advisory.state in ('STOP', 'WAIT')
        assert not r.road_guidance.restart_path_verified and not r.steering_wheel_turn.valid
    # The same car can remain alongside during fresh confirmation, and
    # leaving the frame must not cause another interruption.
    for r in trace[4:8] + trace[13:]:
        assert r.advisory.state in ('CRUISE', 'SLOW'), (r.frame_idx, r.advisory.reason)
        assert r.road_guidance.restart_path_verified and r.steering_wheel_turn.valid
