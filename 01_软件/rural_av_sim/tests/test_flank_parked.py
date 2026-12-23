"""A noisy opposite dash must not turn a car behind a solid stripe into a queue."""
import cv2
import numpy as np
import pytest

from ruralav import config
from ruralav.geometry.camera import CameraModel
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['parked', 'break', 'short', 'no_road', 'occupied', 'cut_in',
                                  'bike', 'untracked', 'wiper', 'stale', 'weak', 'inside'])
def test_parked_car_requires_a_current_paved_lane_and_continuous_near_divider(side, case):
    cam = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
    lane = MarkedLane(config.load_config(), cam, {'width_m': 1.837})
    # The adjacent edge is solid, but the opposite dash is 22 cm farther
    # away than the nominal lane model. This biases the fit on both sides.
    image = np.full((480, 640, 3), 122, np.uint8)
    for v in range(257, 430):
        depth = 1.35*268.511/(v-240)
        for edge in (1.90, -1.82):
            if edge < 0. and not 3. <= depth <= 5.5:
                continue
            if edge > 0. and ((case == 'break' and 4. <= depth <= 4.45)
                              or (case == 'short' and depth > 6.5)):
                continue
            u = round(320 + side*edge*(v-240)/1.35)
            r = max(1, round(.06*(v-240)/1.35))
            cv2.line(image, (u-r, v), (u+r, v), (220, 220, 220))
    road = np.ones((480, 640), np.float32)
    shape = np.array([[415, 255], [448, 228], [639, 228], [639, 353], [507, 347], [415, 290]])
    if case == 'cut_in':
        shape[-2] = (402, 347)
    if side < 0:
        shape[:, 0] = 640-shape[:, 0]
    cv2.fillConvexPoly(image, shape, (13, 22, 33))
    cv2.fillConvexPoly(road, shape, 0.)
    if case == 'no_road':
        road[340, 320+side*80] = 0.
    a, b = (415, 639) if side == 1 else (1, 225)
    if case == 'inside':
        a, b = (333, 639) if side == 1 else (1, 307)
    ob = Obstacle(None if case == 'untracked' else 1, 'bicycle' if case == 'bike' else 'car',
                  .3 if case == 'weak' else .94, (a, 228, b, 353), distance_m=1.32,
                  distance_forward_m=.71, distance_lateral_m=-side*1.11, in_corridor=case == 'occupied',
                  wiper_contact_occluded=case == 'wiper', observation_age_s=.1 if case == 'stale' else 0.)
    masked = road.copy()
    masked[225:357, max(0, a-3):b+4] = 0.
    for t in (0., .15, .30):
        guide = lane.update(image, masked, t, 0., False, road_pixels=road, obstacles=[ob])
    lead = Obstacle(2, 'car', .95, (257, 222, 388, 359), distance_m=2., distance_forward_m=2.,
                    distance_lateral_m=.1)
    outside = lane.beside_approach(image, road, [ob, lead])
    if case == 'parked':
        assert guide.valid and id(ob) in lane.separated
        assert outside == {id(ob)}
    else:
        assert not outside
