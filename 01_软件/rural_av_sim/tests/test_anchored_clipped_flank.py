"""Current evidence for a side car whose image box extends below the measured paint."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import lane_image
from test_marked_lane import CAM, VEH
from test_roaming_modes import replay


def _scene(side):
    # One continuous adjacent divider and a shorter opposite dash. The
    # near box corner projects below the first measured lane station.
    image = lane_image(side, .08, end=465)
    opposite = slice(None, 320) if side > 0 else slice(320, None)
    image[289:, opposite] = 122
    a, b = (436.92, 640.) if side > 0 else (0., 203.08)
    return image, (2, 'car', .95, (a, 228., b, 426.54))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('path', PROFILES)
def test_clear_ground_visible_below_first_station_is_rechecked_in_every_mode(replay, side, path):
    image, car = _scene(side)
    road = np.ones((240, 320), np.float32)
    road[:124] = 0.
    trace = replay(path, road, [(image, (), 'none')]*5 + [(image, (car,), 'none')]*5, speed_kmh=0.)
    result = trace[-1]
    guide = result.road_guidance
    assert guide.valid and guide.source == 'painted_lane' and guide.vehicle_anchored
    assert guide.restart_path_verified and not guide.restart_path_blocked
    assert result.advisory.state in ('CRUISE', 'SLOW') and result.steering_wheel_turn.valid


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('case', ['clear', 'gap', 'tyre', 'paint_gap', 'missing_divider_road', 'closing', 'old',
                                  'in_lane', 'wiper', 'overlap', 'uncertain', 'untracked', 'crossing'])
def test_clipped_corner_never_restores_occupied_unmeasured_or_uncertain_road(side, case):
    cfg = profile(PROFILES[-2])
    lane = MarkedLane(cfg, CAM, VEH)
    anchor = VehicleAnchoredGuidance(cfg, [CAM], vehicle=VEH)
    image, spec = _scene(side)
    road = np.ones((480, 640), np.float32)
    car = Obstacle(*spec)
    for t in (0., .15, .30):
        lane.update(image, road, t, 0., False)
    x = 320 + side*136
    divider = 320 + side*230
    if case == 'gap':
        road[419, x] = 0.
    elif case == 'tyre':
        image[402:408, x-5:x+6] = 15
    elif case == 'paint_gap':
        image[408:412, divider-18:divider+18] = 122
    elif case == 'missing_divider_road':
        road[410, divider-12*side] = 0.
    change = {'closing': dict(ttc_s=.5), 'old': dict(observation_age_s=.1), 'in_lane': dict(in_corridor=True),
              'wiper': dict(wiper_overlap=.2), 'uncertain': dict(score=.4), 'untracked': dict(track_id=None)}
    car = replace(car, **change.get(case, {}))
    obs = [car]
    if case == 'overlap':
        obs.append(Obstacle(9, 'person', .96, (x-5, 410, x+5, 450)))
    mask = road.astype(np.uint8)
    for ob in obs:
        a, b, c, d = map(int, ob.box)
        mask[b-3:d+4, max(0, a-3):c+4] = 0
    marked = lane.update(image, mask, .45, 0., False, road_pixels=road, obstacles=obs)
    if not marked or not marked.valid:
        assert case != 'clear'
        return
    _, verified = lane.verified_corners(image, road, obs)
    if verified is not None:
        mask[verified] = 1
    if case == 'crossing':
        lane.crossing = True
    before = mask.copy()
    lane.anchor_corners(image, road, obs, mask)
    if case == 'clear':
        assert mask[419, x] and not mask[420, x] and not mask[410, divider]
        assert anchor.update(marked, None, .45, mask, 0.).restart_path_verified
    else:
        assert np.array_equal(mask, before)
