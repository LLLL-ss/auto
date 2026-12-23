"""A close circular insert can exceed the detector crop in a turn."""
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import zlib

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
from ruralav.vehicle.mapping import target_from_result


CAM = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)


def _target(box):
    return Obstacle(900002, 'object', .19, box, zone='near', in_corridor=True,
                    clear_kind='bypass', size_width_m=.9, x_m=2.1, distance_m=.88,
                    distance_forward_m=.75, distance_lateral_m=-.43,
                    pass_side='right', pass_width_m=5.)


def _scene(hazard=None, *, tight=True):
    v, u = np.mgrid[245:480, :640]
    x, y = CAM.image_to_ground(u, v)
    dx, dy = x.reshape(v.shape)-2.85, y.reshape(v.shape)+.96
    r = np.hypot(dx, dy) / 1.12
    image = np.full((480, 640, 3), 123, np.uint8)
    pavement = image[245:]
    pavement[(r > .26) & (r <= .5)] = 196
    pavement[(r > .052) & (r < .097)] = 174
    if hazard == 'open':
        pavement[r < .13] = 8
    if hazard == 'tire':
        pavement[(r > .12) & (r < .23)] = 25
    if hazard == 'box':
        pavement[(abs(dx-.08) < .065) & (abs(dy-.09) < .08)] = 75
    if hazard == 'coloured':
        pavement[(abs(dx-.08) < .065) & (abs(dy-.09) < .08)] = (50, 100, 215)
    if hazard == 'missing_ring':
        pavement[r < .25] = 123
    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    lamp = struct.pack('>12sBH', b'CARLA-LAMP-1', 0, 0)
    packet = jpeg[:2].tobytes() + b'\xff\xfe' + struct.pack('>H', len(lamp)+2) + lamp + jpeg[2:].tobytes()
    frame = decode_frame(np.frombuffer(packet, np.uint8))
    a, b, w, h = cv2.boundingRect(np.uint8(r <= .5))
    if not tight:
        return frame, _target((a, b+245, a+w, b+h+245))
    return frame, _target((a+6, b+249, a+w-23, b+h+240))


def _check_slow(image, ob):
    review_road_covers(image, [ob], CAM)
    assert ob.carla_road_cover and ob.clear_kind == 'low'
    assert not ob.pass_side and math.isnan(ob.pass_width_m)
    cfg = load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')
    advice = AdvisoryFSM(cfg).update(RoadGeometry(status='ok', confidence=.9), [ob], 0., True, speed_mps=.8)
    assert target_from_result(SimpleNamespace(advisory=advice), cfg['vehicle'], 16.).mode == 'slow'


def test_near_insert_with_a_tight_detector_box_remains_visible_and_slows_down():
    _check_slow(*_scene())


@pytest.mark.parametrize('level', [35, 245])
def test_raised_patch_between_the_sampled_rings_vetoes_a_close_match(level):
    image, ob = _scene()
    u, v = CAM.ground_to_image(2.85, -.96 + .29)
    cv2.circle(image, (round(u[0]), round(v[0])), 4, (level,) * 3, -1)
    review_road_covers(image, [ob], CAM)
    assert not ob.carla_road_cover and ob.clear_kind == 'bypass'


def test_tighter_box_cannot_override_a_blocked_road():
    image, ob = _scene()
    ob.clear_kind, ob.pass_side = 'blocked', ''
    review_road_covers(image, [ob], CAM)
    assert not ob.carla_road_cover and ob.clear_kind == 'blocked'


@pytest.mark.parametrize('risk', ['open', 'tire', 'box', 'coloured', 'missing_ring', 'actor', 'parked',
                                  'debris', 'person', 'unmeasured', 'plain', 'untagged', 'small', 'lane'])
def test_a_tight_box_needs_full_unobstructed_evidence_on_a_navigation_frame(risk):
    image, ob = _scene(risk)
    obstacles = [ob]
    l, t, r, b = ob.box
    # Something at the outer edge of the insert, just outside the smaller box.
    edge = (r+2, t+2, r+15, b-5)
    if risk == 'actor':
        image.carla_traffic = Traffic(49, 0., (Projection(edge, 1., -.5, False, False),))
    elif risk == 'parked':
        image.carla_parked_boxes = (edge,)
    elif risk in ('debris', 'person'):
        obstacles.append(Obstacle(2, risk, .9, edge, clear_kind='blocked'))
    elif risk == 'unmeasured':
        ob.distance_m = math.nan
    elif risk == 'plain':
        image = np.asarray(image)
    elif risk == 'untagged':
        image.carla_signal = None
    elif risk == 'small':
        ob.box = (l+12, t+5, r-12, b-5)
    review_road_covers(image, obstacles, CAM, local_lane=risk == 'lane')
    assert not any(item.carla_road_cover for item in obstacles)
    assert ob.clear_kind == 'bypass' and ob.pass_side == 'right'


@pytest.mark.parametrize('run, seq, box', [
    ('180804', 6704, (366.75, 358.5, 457.75, 409.5)),
    ('181019', 6452, (310., 306.25, 371., 329.25)),
    ('181019', 6585, (351., 336.75, 441., 377.25)),
    ('181019', 6618, (362., 347., 457., 395.)),
    ('181019', 6651, (364., 347.25, 462., 398.25)),
    ('181019', 6893, (369.5, 351.25, 454.5, 397.25)),
    ('181019', 7320, (370., 350.5, 450., 390.5)),
])
def test_recorded_turn_does_not_request_a_detour_for_a_closed_lid(run, seq, box):
    base = Path(__file__).resolve().parents[1] / 'outputs' / 'carla_check' / 'rgb'
    path = base / f'traffic-20261215_{run}' / f'{seq:010d}.jpg'
    if not path.is_file():
        pytest.skip('Local CARLA recording unavailable')
    _check_slow(decode_frame(np.frombuffer(path.read_bytes(), np.uint8)), _target(box))


def test_recorded_rock_label_after_green_does_not_trigger_a_detour():
    base = Path(__file__).resolve().parents[1] / 'outputs' / 'carla_check' / 'rgb'
    path = base / 'traffic-20261215_214424' / '0000005320.jpg'
    if not path.is_file():
        pytest.skip('Local CARLA recording unavailable')
    data = path.read_bytes()
    assert zlib.crc32(data) == 3190156660
    image = decode_frame(np.frombuffer(data, np.uint8))
    ob = Obstacle(900004, 'rock', .269775390625, (314., 312., 381., 335.5), zone='mid',
                  in_corridor=False, clear_kind='bypass', pass_side='right', pass_width_m=6.2,
                  x_m=3.795705, y_m=-.388743, distance_m=1.606306, distance_status='conflict',
                  distance_source='ground_calibrated', distance_forward_m=1.592536,
                  distance_lateral_m=-.209881, size_width_m=.9)
    cfg = load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')
    road = RoadGeometry(status='ok', confidence=.9)
    review_road_covers(image, [ob], CAM)
    advice = AdvisoryFSM(cfg).update(road, [ob], 0., True, speed_mps=.8, corridor_available=False)
    assert target_from_result(SimpleNamespace(advisory=advice), cfg['vehicle'], 16.).mode == 'cruise'
    assert ob.carla_road_cover and ob.clear_kind == 'low'
    assert (ob.cls, ob.score, ob.distance_m, ob.distance_status) == ('rock', .269775390625, 1.606306, 'conflict')
    assert not ob.pass_side and math.isnan(ob.pass_width_m)


def test_low_confidence_rock_on_a_closed_lid_in_the_corridor_still_requires_slow_driving():
    image, ob = _scene(tight=False)
    ob.cls = ob.original_cls = 'rock'
    _check_slow(image, ob)


@pytest.mark.parametrize('risk', ['tight', 'open', 'tire', 'box', 'coloured', 'missing_ring', 'actor',
                                  'parked', 'overlap', 'untagged', 'plain', 'lane'])
def test_a_rock_requires_both_templates_and_unobstructed_simulator_evidence(risk):
    image, ob = _scene(risk, tight=risk == 'tight')
    ob.cls = 'rock'
    obstacles = [ob]
    if risk == 'actor':
        image.carla_traffic = Traffic(49, 0., (Projection(ob.box, 1., -.5, False, False),))
    elif risk == 'parked':
        image.carla_parked_boxes = (ob.box,)
    elif risk == 'overlap':
        obstacles.append(Obstacle(2, 'person', .9, ob.box, clear_kind='blocked'))
    elif risk == 'untagged':
        image.carla_signal = None
    elif risk == 'plain':
        image = np.asarray(image)
    review_road_covers(image, obstacles, CAM, local_lane=risk == 'lane')
    assert not any(item.carla_road_cover for item in obstacles)
    assert ob.clear_kind == 'bypass' and ob.pass_side == 'right'


@pytest.mark.parametrize('field, value', [
    ('score', .5), ('score', .91), ('score', 0.), ('score', math.nan), ('cls', 'debris'),
    ('clear_kind', 'blocked'), ('original_cls', 'object'), ('distance_m', 2.51), ('distance_m', math.nan),
    ('wiper_contact_occluded', True), ('wiper_overlap', .01), ('observation_age_s', .1),
    ('classification_source', 'track_hold'), ('detection_source', 'optical_flow'),
])
def test_a_matching_lid_cannot_override_stronger_or_ambiguous_rock_evidence(field, value):
    image, ob = _scene(tight=False)
    ob.cls = 'rock'
    setattr(ob, field, value)
    kind = ob.clear_kind
    review_road_covers(image, [ob], CAM)
    assert not ob.carla_road_cover and ob.clear_kind == kind and ob.pass_side == 'right'


@pytest.fixture
def small_insert():
    base = Path(__file__).resolve().parents[1] / 'outputs' / 'carla_check' / 'rgb'
    path = base / 'traffic-20261215_225521' / '0000005825.jpg'
    if not path.is_file():
        pytest.skip('Local CARLA recording unavailable')
    data = path.read_bytes()
    assert zlib.crc32(data) == 1279536220
    image = decode_frame(np.frombuffer(data, np.uint8))
    ob = Obstacle(900004, 'object', .47265625, (294.25, 299.5, 350.75, 314.5), zone='mid',
                  clear_kind='blocked', x_m=4.865636, y_m=-.045302, distance_m=2.271434,
                  distance_source='ground_calibrated', distance_status='conflict',
                  distance_forward_m=2.271289, distance_lateral_m=-.025598, size_width_m=1.)
    return image, ob


def test_small_insert_after_green_does_not_trigger_emergency_braking(small_insert):
    image, ob = small_insert
    cfg = load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')
    road = RoadGeometry(status='ok', confidence=.9)
    review_road_covers(image, [ob], CAM)
    advice = AdvisoryFSM(cfg).update(road, [ob], 0., True, speed_mps=.8, corridor_available=False)
    assert target_from_result(SimpleNamespace(advisory=advice), cfg['vehicle'], 16.).mode == 'cruise'
    assert ob.carla_road_cover and ob.clear_kind == 'low'
    assert (ob.cls, ob.distance_m, ob.distance_status) == ('object', 2.271434, 'conflict')


@pytest.mark.parametrize('risk', ['open', 'solid_hub', 'missing_ring', 'box', 'colour', 'bright',
                                  'person', 'actor', 'parked', 'untagged', 'plain', 'lane', 'wiper',
                                  'high_score', 'unmeasured', 'rock', 'far', 'held'])
def test_small_insert_needs_an_intact_unobstructed_navigation_frame(small_insert, risk):
    image, ob = small_insert
    obstacles = [ob]
    if risk in ('open', 'solid_hub', 'missing_ring'):
        level = {'open': 12, 'solid_hub': 158, 'missing_ring': 130}[risk]
        cv2.ellipse(image, (323, 305), (9, 3), 0, 0, 360, (level,)*3, -1)
    elif risk in ('box', 'colour', 'bright'):
        colour = {'box': (40,)*3, 'colour': (40, 100, 250), 'bright': (245,)*3}[risk]
        cv2.rectangle(image, (316, 302), (320, 305), colour, -1)
    elif risk == 'actor':
        image.carla_traffic = Traffic(49, 0., (Projection(ob.box, 1., -.5, False, False),))
    elif risk == 'parked':
        image.carla_parked_boxes = (ob.box,)
    elif risk == 'person':
        obstacles.append(Obstacle(2, 'person', .9, ob.box, clear_kind='blocked'))
    elif risk == 'untagged':
        image.carla_signal = None
    elif risk == 'plain':
        image = np.asarray(image)
    elif risk == 'wiper':
        ob.wiper_overlap = .1
    elif risk == 'high_score':
        ob.score = .5
    elif risk == 'unmeasured':
        ob.distance_m = math.nan
    elif risk == 'rock':
        ob.cls = 'rock'
    elif risk == 'far':
        ob.distance_m = 2.51
    elif risk == 'held':
        ob.classification_source = 'track_hold'
    review_road_covers(image, obstacles, CAM, local_lane=risk == 'lane')
    assert not any(item.carla_road_cover for item in obstacles)
    assert ob.clear_kind == 'blocked'
