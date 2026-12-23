import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.side_opening import SideOpening, opening_side
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGeometry, RoadGuidanceOutput


def pavement(rows):
    return (np.arange(480)[:, None] >= np.repeat(rows, 50)).astype(np.uint8)


# Median top edge of the road in successive image strips from camera 0.
STRAIGHT = pavement([256, 245, 232, 220, 211, 201, 198, 200, 208, 216, 223, 233])
OPENING = pavement([209, 208, 207, 208, 209, 209, 198, 191, 212, 240, 258, 273])


@pytest.mark.parametrize("mask,side", [(OPENING, "左"), (OPENING[:, ::-1], "右")])
def test_motion_cannot_confirm_straight_at_opening(mask, side):
    detector = SideOpening()
    motion = RoadGuidanceOutput(valid=True, source="motion_trend_guidance")
    assert not detector.update(mask, .4, 0., motion)
    assert not detector.update(mask, .4, .1, motion)
    assert detector.update(mask, .4, .2, motion) == side
    fsm = AdvisoryFSM(load_config())
    advice = fsm.update(RoadGeometry(status="ok"), [], .2, False, opening=side)
    assert advice.state == "WAIT" and side in advice.reason
    visible = RoadGuidanceOutput(valid=True)
    for t in (.3, .4, .5, .6):
        assert detector.update(mask, .4, t, visible) == side
    assert detector.update(STRAIGHT, .4, .7, visible) == side
    assert detector.update(STRAIGHT, .4, .8, visible) == side
    assert not detector.update(STRAIGHT, .4, .9, visible)


def test_straight_missing_and_discontinuous_frames():
    for mask in (STRAIGHT, None, np.zeros_like(STRAIGHT), np.ones_like(STRAIGHT)):
        assert not opening_side(mask, .4)
    detector = SideOpening()
    for t in (0., .1, 2., 2.1):
        assert not detector.update(OPENING, .4, t, RoadGuidanceOutput())


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize("defect", ["", "other_edge", "fit", "dashed", "short", "old", "unverified", "partial"])
def test_only_current_bilateral_markings_continuous_on_opening_side_suppress_new_votes(side, defect):
    from ruralav.perception.local_lane import LaneEstimate
    mask = OPENING if side == "左" else OPENING[:, ::-1]
    correct_edge = (side == "左") != (defect == "other_edge")
    length = 6.75 if defect == "dashed" else 7.75
    lane = LaneEstimate(valid=True, reason="tracking", left_rows=32,
                        right_rows=7 if defect == "fit" else 10, residual_m=.02,
                        extent_m=9. if defect == "short" else 10.,
                        left_continuous_m=length if correct_edge else 2.,
                        right_continuous_m=2. if correct_edge else length)
    g = RoadGuidanceOutput(valid=True, source="painted_lane", partially_visible=defect == "partial",
                           observation_age_s=.1 if defect == "old" else 0., pavement_unverified=defect == "unverified")
    detector = SideOpening()
    results = [detector.update(mask, .4, t, g, lane=lane) for t in (0., .228, .456)]
    assert results == ["", "", side if defect else ""]


@pytest.mark.parametrize("side,mask", [("左", OPENING), ("右", OPENING[:, ::-1])])
@pytest.mark.parametrize("weak_rows", [8, 9])
def test_weak_opposite_boundary_does_not_clear_a_measured_side_opening(side, mask, weak_rows):
    from ruralav.perception.local_lane import LaneEstimate

    lane = LaneEstimate(valid=True, reason="tracking", left_rows=32, right_rows=weak_rows,
                        residual_m=.015, extent_m=10.,
                        left_continuous_m=7.75 if side == "左" else 1.75,
                        right_continuous_m=1.75 if side == "左" else 7.75)
    guidance = RoadGuidanceOutput(valid=True, source="painted_lane")
    detector = SideOpening()
    results = [detector.update(mask, .4, t, guidance, lane=lane) for t in (0., .228, .456)]
    assert results == ["", "", side]


def test_stopped_junction_painted_lane_cannot_clear_a_latched_opening():
    from ruralav.perception.local_lane import LaneEstimate
    from ruralav.types import Obstacle
    d = SideOpening()
    lane = LaneEstimate(valid=True, reason="tracking", left_rows=32, right_rows=12,
                        residual_m=.02, extent_m=10., left_continuous_m=7.75)
    painted = RoadGuidanceOutput(valid=True, source="painted_lane")
    for t in (0., .1, .2):
        d.update(OPENING, .4, t, RoadGuidanceOutput())
    assert d.confirmed == "左"
    for t in (.3, .4, .5, .6):
        assert d.update(OPENING, .4, t, painted, lane=lane) == "左"
    car = Obstacle(7, "car", .9, (0., 170., 260., 350.))
    for t, mask, obs in ((.7, STRAIGHT, []), (.7, STRAIGHT, []), (.65, STRAIGHT, []),
                         (.8, None, []), (.9, STRAIGHT, []), (1., STRAIGHT, [car]),
                         (1.1, STRAIGHT, []), (1.2, STRAIGHT, [])):
        assert d.update(mask, .4, t, painted, obs, lane=lane) == "左"
    for i in range(1, 9):
        assert d.update(STRAIGHT, .4, 1.2 + i * .1, painted, lane=lane) == "左"
    visible = RoadGuidanceOutput(valid=True, source="visible_road_guidance")
    for i in range(3):
        result = d.update(STRAIGHT, .4, 2.1 + i * .1, visible, lane=lane)
    assert result == ""


def test_six_frame_opening_mask_dropout_does_not_clear_painted_lane_latch():
    from ruralav.perception.local_lane import LaneEstimate

    detector = SideOpening()
    for t in (0., .1, .2):
        detector.update(OPENING, .4, t, RoadGuidanceOutput())
    assert detector.confirmed == "左"

    # This is the support pattern captured while the CARLA camera was stopped
    # at the junction. The weak opposite boundary only flickers the mask clear.
    lane = LaneEstimate(valid=True, reason="tracking", left_rows=32, right_rows=11,
                        residual_m=.012, extent_m=10.,
                        left_continuous_m=7.75, right_continuous_m=1.5)
    painted = RoadGuidanceOutput(valid=True, source="painted_lane")
    for t in (.3, .4, .5, .6, .7, .8):
        assert detector.update(STRAIGHT, .4, t, painted, lane=lane) == "左"
    assert detector.update(OPENING, .4, .9, painted, lane=lane) == "左"
