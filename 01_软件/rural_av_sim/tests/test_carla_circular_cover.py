"""The circular pavement insert encountered on the Town10HD_Opt junction."""
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav.carla_road_cover import review_road_covers
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry
from ruralav.vehicle.mapping import target_from_result


def _fixture(kind='blocked', *, diameter=1.12, pattern='intact'):
    cam = CameraModel(640, 480, 268.511, 268.511, 320, 240, 0., 0., 1.35)
    # Project a flat 1.12 m disk with a pale annulus and a smaller hub ring.
    v, u = np.mgrid[240:480, 0:640]
    x, y = cam.image_to_ground(u, v)
    radius = np.hypot(x - 4.35, y + .32).reshape(v.shape) / diameter
    gray = np.full(v.shape, 125, np.uint8)
    gray[(radius > .26) & (radius <= .5)] = 196
    if pattern == 'tire':
        gray[(radius > .13) & (radius < .26)] = 35
    if pattern != 'plain_ring':
        gray[(radius > .045) & (radius < .104)] = 185
    if pattern == 'open':
        gray[radius < .15] = 18
    if pattern == 'covered':
        gray[(u > 339) & (u < 350) & (radius < .35)] = 80
    image = np.full((480, 640, 3), 125, np.uint8)
    image[240:] = cv2.GaussianBlur(gray, (3, 3), 0)[:, :, None]
    if pattern == 'solid_hub':
        image[240:][radius < .13] = 150
    left, top, w, h = cv2.boundingRect((radius <= .5).astype(np.uint8))
    box = (left, top + 239, left + w, top + 242 + h)
    ob = Obstacle(900003, 'object', .59, box, zone='mid', in_corridor=True,
                  clear_kind=kind, size_width_m=1., x_m=3.92, distance_m=1.59,
                  distance_forward_m=1.59, distance_lateral_m=-.28,
                  pass_side='right' if kind == 'bypass' else '', pass_width_m=6.2)
    return cam, image, ob


@pytest.mark.parametrize('kind', ['blocked', 'bypass'])
def test_round_insert_remains_visible_and_requests_slow_driving(kind):
    cam, image, ob = _fixture(kind)
    review_road_covers(image, [ob], cam)
    cfg = load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')
    road = RoadGeometry(status='ok', confidence=.9)
    advice = AdvisoryFSM(cfg).update(road, [ob], 0., True, speed_mps=.78)
    target = target_from_result(SimpleNamespace(advisory=advice), cfg['vehicle'], 16.)
    assert target.mode == 'slow'
    assert ob.carla_road_cover and ob.clear_kind == 'low' and '井盖' in advice.reason
    assert not ob.pass_side and math.isnan(ob.pass_width_m)


@pytest.mark.parametrize('pattern', ['tire', 'plain_ring', 'open', 'covered', 'solid_hub'])
def test_round_outline_does_not_clear_a_hazard(pattern):
    cam, image, ob = _fixture(pattern=pattern)
    review_road_covers(image, [ob], cam)
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'


@pytest.mark.parametrize('other', ['person', 'rock', 'debris', 'car', 'object'])
def test_an_intersecting_detection_vetoes_the_round_insert(other):
    cam, image, ob = _fixture()
    blocker = Obstacle(22, other, .95, (330, 264, 344, 322), in_corridor=True)
    review_road_covers(image, [ob, blocker], cam)
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'
    assert not blocker.carla_road_cover


@pytest.mark.parametrize('diameter', [.75, 1.45])
def test_round_insert_requires_metric_size(diameter):
    cam, image, ob = _fixture(diameter=diameter)
    review_road_covers(image, [ob], cam)
    assert not ob.carla_road_cover


def test_local_camera_only_mode_keeps_the_original_stop_evidence():
    cam, image, ob = _fixture('')
    review_road_covers(image, [ob], cam, local_lane=True)
    assert not ob.carla_road_cover and ob.clear_kind == ''
