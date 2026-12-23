"""A rust-edged pavement insert at the Town01 junction across a turning vehicle."""
from dataclasses import replace
import math
import struct

import cv2
import numpy as np
import pytest

from ruralav.carla_camera import decode_frame
from ruralav.carla_road_cover import review_road_covers
from ruralav.carla_traffic import Projection, Traffic
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry


def _scene(*, texture='intact', scale=1., signal=True, lateral=-1.65, forward=4.):
    cam = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35)
    v, u = np.mgrid[245:480, :640]
    x, y = cam.image_to_ground(u, v)
    dx, dy = (x.reshape(v.shape)-forward)/scale, (y.reshape(v.shape)-lateral)/scale
    radius = np.hypot(dx, dy)
    # A light, textured plate in a rusty metal surround, projected on level pavement.
    surface = np.full((*v.shape, 3), (137, 135, 138), np.uint8)
    outside = np.maximum(abs(dx), abs(dy)) if texture == 'square' else radius
    surface[outside <= .80] = (75, 80, 111) if texture != 'no_rim' else (131, 143, 150)
    surface[outside < .72] = (121, 126, 140)
    surface[outside < .61] = (130, 144, 150)
    interior = outside < .60
    stripes = 7*np.sin(32*dx+14*dy)
    surface[interior] = surface[interior]+stripes[interior, None]
    if texture == 'open':
        surface[radius < .32] = 12
    if texture == 'tire':
        surface[(radius > .25) & (radius < .42)] = 45
    if texture == 'stone':
        surface[(abs(dx-.15) < .08) & (abs(dy+.30) < .12)] = (99, 91, 100)
    if texture == 'carton':
        surface[(abs(dx) < .19) & (abs(dy) < .24)] = (135, 135, 140)
    if texture == 'paint':
        surface[interior] = (130, 144, 150)
    image = np.full((480, 640, 3), 135, np.uint8)
    image[245:] = surface
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    comment = struct.pack('>12sBH', b'CARLA-LAMP-1', 0, 0)
    metadata = b'\xff\xfe'+struct.pack('>H', len(comment)+2)+comment if signal else b''
    data = jpeg[:2].tobytes()+metadata+jpeg[2:].tobytes()
    img = decode_frame(np.frombuffer(data, np.uint8))
    left, top, width, height = cv2.boundingRect(np.uint8(outside <= .80))
    box = (left, top+244, left+width, top+height+246)
    ob = Obstacle(900001, 'object', .7, box, in_corridor=True, clear_kind='blocked', zone='mid',
                  x_m=3.15, distance_m=1.69, distance_source='ground_depth_fused', size_width_m=1.54)
    return cam, img, ob


@pytest.mark.parametrize('kind,side', [('blocked', -1.65), ('bypass', 1.3)])
def test_rust_edged_insert_is_reported_and_slowed_for(kind, side):
    cam, image, ob = _scene(lateral=side)
    ob.clear_kind, ob.pass_side, ob.pass_width_m = kind, 'right', 3.
    review_road_covers(image, [ob], cam)
    advice = AdvisoryFSM(load_config()).update(RoadGeometry(status='ok', confidence=.9), [ob], 0., True)
    assert ob.carla_road_cover and ob.clear_kind == 'low'
    assert not ob.pass_side and math.isnan(ob.pass_width_m)
    assert advice.state == 'SLOW' and '井盖' in advice.reason


def test_near_plate_can_sample_road_beyond_the_detector_crop():
    cam, image, ob = _scene(forward=3., lateral=-1.27)
    ob.box = (*ob.box[:3], ob.box[3]-12)
    review_road_covers(image, [ob], cam)
    assert ob.carla_road_cover


def test_one_desaturated_pixel_does_not_hide_a_plate():
    cam, image, ob = _scene()
    image[324, 409] = image[324, 409, 1]
    review_road_covers(image, [ob], cam)
    assert ob.carla_road_cover


@pytest.mark.parametrize('texture', ['square', 'open', 'tire', 'stone', 'carton', 'no_rim', 'paint'])
def test_similar_outline_is_not_sufficient(texture):
    cam, image, ob = _scene(texture=texture)
    review_road_covers(image, [ob], cam)
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'


@pytest.mark.parametrize('scale', [.6, 1.25])
def test_large_insert_requires_metric_size(scale):
    cam, image, ob = _scene(scale=scale)
    review_road_covers(image, [ob], cam)
    assert not ob.carla_road_cover


@pytest.mark.parametrize('mode', ['plain', 'untagged', 'local', 'projected', 'clipped', 'bad_box'])
def test_requires_a_complete_unoccluded_simulator_navigation_frame(mode):
    cam, image, ob = _scene(signal=mode != 'untagged')
    if mode == 'plain':
        image = np.asarray(image)
    if mode == 'projected':
        image.carla_traffic = Traffic(24, 0., (Projection(ob.box, 0., 0., False, False),))
    if mode == 'clipped':
        ob.box = (*ob.box[:2], 639, ob.box[-1])
    if mode == 'bad_box':
        ob.box = (math.nan, *ob.box[1:])
    review_road_covers(image, [ob], cam, local_lane=mode == 'local')
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'


@pytest.mark.parametrize('changes', [dict(cls='rock'), dict(original_cls='car'), dict(wiper_overlap=.1),
                                     dict(wiper_contact_occluded=True), dict(observation_age_s=.10),
                                     dict(classification_source='semantic_review'), dict(detection_source='optical_flow')])
def test_requires_unobscured_current_generic_object(changes):
    cam, image, ob = _scene()
    ob = replace(ob, **changes)
    review_road_covers(image, [ob], cam)
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'


@pytest.mark.parametrize('other', ['person', 'car', 'rock', 'debris', 'object', 'small', 'ranged', 'stale'])
def test_overlapping_hazards_are_never_cleared(other):
    cam, image, ob = _scene()
    blocker = Obstacle(2, other, .85, ob.box)
    if other == 'small':
        l, t, _, _ = ob.box
        blocker = Obstacle(2, 'object', .12, (l+12, t+7, l+28, t+18))
    if other == 'ranged':
        blocker = replace(ob, track_id=2, score=.12)
    if other == 'stale':
        blocker = Obstacle(2, 'object', .12, ob.box, observation_age_s=.25)
    review_road_covers(image, [ob, blocker], cam)
    assert not ob.carla_road_cover and not blocker.carla_road_cover


def test_weak_unranged_second_box_on_same_plate_has_no_authority_to_clear_a_target():
    cam, image, ob = _scene()
    l, t, r, b = ob.box
    duplicate = Obstacle(900002, 'object', .13, (l+1, t-2, r-17, b-6))
    review_road_covers(image, [ob, duplicate], cam)
    assert ob.carla_road_cover and ob.clear_kind == 'low'
    assert not duplicate.carla_road_cover and duplicate.clear_kind == ''
