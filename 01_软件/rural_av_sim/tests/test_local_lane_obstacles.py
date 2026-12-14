"""Camera-only lane membership at the lower corners of oblique car boxes."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.local_lane import LaneEstimate
from ruralav.planning.local_cruise import LocalCruise, guidance_for
from ruralav.types import Advisory, FrameResult, Obstacle, PredictionOutput, RoadGeometry, SteeringOutput


SIDE_CAR = Obstacle(1, 'car', .92, (399.67, 232., 639., 332.94))


def drive(obstacles, *, side=1, occluded=False, state='CRUISE', speed=0.):
    lane = LaneEstimate(valid=True, offset_m=side * .06, extent_m=10., left_rows=24, right_rows=24)
    image = np.full((480, 640, 3), 90, np.uint8)
    rows, columns = np.ogrid[241:415, :640]
    lateral = (columns - 320) * 1.35 / (rows - 240)
    image[241:415][np.abs(lateral - side * 1.81) < .06] = 190
    if occluded:
        image[306:321] = 50
    follower = LocalCruise()
    for index in range(3):
        result = FrameResult(index, index * .2, RoadGeometry(status='ok'), SteeringOutput(),
                             obstacles=obstacles, advisory=Advisory(state, state), lane_estimate=lane,
                             road_guidance=guidance_for(lane, speed),
                             prediction=PredictionOutput(raw_speed_mps=speed, speed_source='carla_telemetry'))
        decision = follower.update(image, result, 0., True)
    return decision


@pytest.mark.parametrize('side,box', [(1, SIDE_CAR.box), (-1, (1., 232., 240.33, 332.94))])
def test_visible_separating_line_clears_empty_corner_of_side_car(side, box):
    decision = drive([replace(SIDE_CAR, box=box)], side=side)
    assert decision.advisory.state == 'CRUISE'
    assert decision.steering_wheel_turn.valid
    assert len(decision.obstacles) == 1


def test_car_covering_boundary_still_blocks():
    assert drive([SIDE_CAR], occluded=True).lane_blocker[0] == 0


@pytest.mark.parametrize('kind', ['person', 'rider', 'bicycle', 'motorcycle'])
def test_visible_paint_never_clears_vulnerable_users(kind):
    assert drive([replace(SIDE_CAR, cls=kind)]).lane_blocker[0] == 0


@pytest.mark.parametrize('obstacle', [replace(SIDE_CAR, box=(347., 230., 639., 333.)),
                                      replace(SIDE_CAR, distance_forward_m=1.5),
                                      replace(SIDE_CAR, in_corridor=True),
                                      replace(SIDE_CAR, detection_source='optical_flow')])
def test_intrusion_close_range_and_uncertain_position_still_block(obstacle):
    assert drive([obstacle]).lane_blocker[0] == 0


def test_side_car_does_not_hide_lead_vehicle_or_override_emergency_brake():
    lead = Obstacle(2, 'car', .65, (291.6, 239.5, 351., 281.3), in_corridor=True, distance_forward_m=7.93)
    decision = drive([SIDE_CAR, lead], speed=4.)
    assert decision.advisory.state == 'WAIT'
    assert decision.lane_blocker == (1, 7.93)
    assert drive([SIDE_CAR], state='STOP').advisory.state == 'STOP'
