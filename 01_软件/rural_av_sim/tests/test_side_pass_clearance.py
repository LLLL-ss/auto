"""A turning ego vehicle can see asphalt in the near corner of the other car's box."""
import cv2
import numpy as np
import pytest

from ruralav import config
from ruralav.perception.obstacles import assign_zones
from ruralav.pipeline import _anchor_obstacles
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, RoadGeometry
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'turn_into_car', 'cut_in', 'body', 'hidden_stripe',
                                  'unknown_road', 'too_close', 'stale', 'person', 'bicycle'])
def test_outside_of_bend_requires_current_road_paint_and_clear_motion(side, case):
    cfg = config.load_config()
    lane = MarkedLane(cfg, CAM, VEH)
    image = road_image(-.016 * side)
    image[image[:, :, 0] == 45] = 122
    road = np.ones((480, 640), np.float32)
    for t in (0., .15, .30):
        guide = lane.update(image, road, t, 2., False)
    assert guide.valid

    # Hand-projected 4.6 m car alongside a bend. Its inner wheels are
    # 2.45 m from the lane centre, with the nearer one 2.2 m forward.
    shape = np.array([[388, 236], [610, 228], [639, 228], [639, 405], [610, 405], [388, 293]])
    if case == 'cut_in':
        shape[-2] = (437, 405)
    if side < 0:
        shape[:, 0] = 640 - shape[:, 0]
    cv2.fillConvexPoly(image, shape, (7, 47, 91))
    cv2.fillConvexPoly(road, shape, 0.)
    if case == 'body':
        image[365:379, 320 + side * np.arange(82, 120)] = (45, 75, 140)
    elif case == 'hidden_stripe':
        image[402:405] = 122
    elif case == 'unknown_road':
        road[403, 320 + side * 124] = 0.
    left, right = (388, 639) if side > 0 else (1, 252)
    bottom = 453 if case == 'too_close' else 405
    detected = Obstacle(7, case if case in ('person', 'bicycle') else 'car', .94,
                        (left, 228, right, bottom), observation_age_s=.1 if case == 'stale' else 0.)
    masked = road.copy()
    masked[225:bottom + 4, max(0, left - 3):right + 4] = 0.
    guide = lane.update(image, masked, .45, 2., False, road_pixels=road, obstacles=[detected])

    end = 622 if case == 'turn_into_car' else 512
    motion = np.array([[120, 470], [255, 300], [366, 300], [end, 470]], float)
    if side < 0:
        motion[:, 0] = 640 - motion[:, 0]
    assign_zones([detected], motion, 240., 480, .2, .55, CAM, parametric=True)
    assert detected.in_corridor  # The uncorrected rectangle intersects the motion path.
    boxes = _anchor_obstacles([detected], guide, motion, lane, guide, image, road, set())
    advice = AdvisoryFSM(cfg).update(RoadGeometry(status='ok'), [detected], .45, True, speed_mps=2.)
    if case == 'clear':
        assert guide.valid and not boxes and not detected.in_corridor
        assert advice.state == 'CRUISE'
    else:
        assert boxes and detected.in_corridor
        assert advice.state == 'STOP'
