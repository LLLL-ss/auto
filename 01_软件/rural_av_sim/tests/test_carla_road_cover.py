import cv2
import numpy as np
import pytest

from ruralav.carla_road_cover import review_road_covers
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry


def _scene(shape='circle', size=1.1, lid_gray=175):
    cam = CameraModel(640, 480, 268.511, 268.511, 320, 240, 0., 0., 1.35)
    square = np.full((128, 128, 3), 235, np.uint8)
    if shape == 'circle':
        cv2.circle(square, (64, 64), 44, (lid_gray,) * 3, -1)
    elif shape == 'shadow':
        square[:, :64] = 170
    elif shape == 'rock':
        square[:] = 105
    elif shape == 'rectangle':
        square[20:108, 20:108] = lid_gray
    corners = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
    x, y = ((corners / 127 - .5) * -size).T
    uv = np.stack(cam.ground_to_image(x + 3.3, y - .4), axis=1).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(corners, uv)
    image = cv2.warpPerspective(square, matrix, (640, 480), borderValue=(125, 125, 125))
    left, top, width, height = cv2.boundingRect(uv)
    target = Obstacle(1, 'object', .8, (left, top, left + width, top + height),
                      zone='near', in_corridor=True, clear_kind='blocked', size_width_m=1., x_m=1.3)
    return cam, image, target


def _advice(target):
    road = RoadGeometry(status='ok', confidence=.9)
    return AdvisoryFSM(load_config()).update(road, [target], 0., True, speed_mps=3.)


def test_square_carla_road_cover_is_still_reported_and_slows_down():
    cam, image, target = _scene()
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'low'
    advice = _advice(target)
    assert advice.state == 'SLOW'
    assert '井盖' in advice.reason and 'nan' not in advice.reason


@pytest.mark.parametrize('shape,gray,expected', [('circle', 199, 'SLOW'), ('circle', 220, 'STOP'),
                                                ('rectangle', 199, 'STOP')])
def test_bright_lid_requires_distinct_circular_contrast(shape, gray, expected):
    cam, image, target = _scene(shape, lid_gray=gray)
    review_road_covers(image, [target], cam)
    assert _advice(target).state == expected


@pytest.mark.parametrize('shape', ['rock', 'box', 'shadow', 'rectangle'])
def test_forward_obstacles_still_block(shape):
    cam, image, target = _scene(shape)
    review_road_covers(image, [target], cam)
    assert _advice(target).state == 'STOP'


@pytest.mark.parametrize('cls', ['rock', 'debris', 'person', 'car'])
def test_classified_obstacles_keep_priority_over_road_texture(cls):
    cam, image, target = _scene()
    target.cls = cls
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'blocked'
    assert _advice(target).state == 'STOP'


def test_cover_needs_matching_ground_scale_and_observation_extent():
    cam, image, target = _scene(size=.55)
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'blocked'
    cam, image, target = _scene()
    target.box = (300, 280, 480, 410)
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'blocked'


def test_cover_requires_current_detection_inside_image():
    cam, image, target = _scene()
    target.detection_source = 'optical_flow'
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'blocked'
    target.detection_source = 'detector'
    target.box = (725, 300, 822, 340)
    review_road_covers(image, [target], cam)
    assert target.clear_kind == 'blocked'


@pytest.mark.parametrize('kind', ['person', 'rider', 'bicycle', 'motorcycle', 'car', 'rock', 'debris', 'object'])
def test_lane_cover_does_not_clear_another_obstacle(kind):
    from types import SimpleNamespace
    from ruralav.perception.local_lane import LaneEstimate
    from ruralav.planning.local_cruise import blocking_obstacle

    cam, image, cover = _scene()
    cover.clear_kind = ''
    other = Obstacle(2, kind, .82, (278., 241., 333., 380.), in_corridor=True)
    result = SimpleNamespace(obstacles=[cover, other])
    lane = LaneEstimate(valid=True, extent_m=10.)
    review_road_covers(image, result.obstacles, cam, local_lane=True)
    assert cover.carla_road_cover and cover.clear_kind == 'low'
    assert not other.carla_road_cover
    assert blocking_obstacle(result, lane, 2., image)[0] == 1
    result.obstacles.reverse()
    assert blocking_obstacle(result, lane, 2., image)[0] == 0


@pytest.mark.parametrize('local_lane', [True, False])
@pytest.mark.parametrize('attribute,value', [('observation_age_s', .1), ('wiper_overlap', .1),
                                               ('wiper_contact_occluded', True), ('detection_source', 'optical_flow')])
def test_cover_needs_fresh_unobscured_detection(attribute, value, local_lane):
    cam, image, target = _scene()
    target.clear_kind = original = '' if local_lane else 'blocked'
    setattr(target, attribute, value)
    review_road_covers(image, [target], cam, local_lane=local_lane)
    assert not target.carla_road_cover and target.clear_kind == original
