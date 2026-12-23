"""A new lateral opening vote needs evidence inside the current preview."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import PROJECT_ROOT
from ruralav.perception.local_lane import LaneEstimate, LaneCamera
from ruralav.perception.side_opening import SideOpening
from ruralav.types import Obstacle, RoadGuidanceOutput, TrafficLamp, TrafficSignal
from test_marked_lane import CAM
from test_side_opening import OPENING


def approach(sign, defect="", *, adjacent=False):
    image = np.full((480, 640, 3), 105, np.uint8)
    for i in ((1.62, 1.88) if adjacent else (5.12, 5.38)):
        if defect == "single" and i > (1.75 if adjacent else 5.25):
            continue
        for row in range(274, 319):
            if defect == "gap" and 282 <= row <= 286:
                continue
            x = round(CAM.cx + sign*i*(row-CAM.cy)/1.35)
            radius = max(1, round(.05*(row-CAM.cy)/1.35))
            image[row, x-radius:x+radius+1] = (60, 166, 192)
    if defect == "painted_panel":
        image[:] = (60, 166, 192)
    return image


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("defect", ["", "gap", "single", "painted_panel", "short", "pedestrian",
                                    "yellow", "stale", "latched", "missing", "pavement"])
def test_sparse_dash_requires_continuous_adjacent_divider(sign, defect):
    detector = SideOpening()
    side = "左" if sign < 0 else "右"
    if defect == "latched":
        detector.confirmed = side
    mask = (OPENING if sign < 0 else OPENING[:, ::-1]).copy()
    if defect == "pavement":
        mask[290:300] = 0
    image = None if defect == "missing" else approach(sign, defect, adjacent=True)
    left, right = (32, 8) if sign < 0 else (8, 32)
    lane = LaneEstimate(True, "tracking", left_rows=left, right_rows=right, residual_m=.009,
                        extent_m=8. if defect == "short" else 10.,
                        left_continuous_m=(left-1)/4, right_continuous_m=(right-1)/4)
    g = RoadGuidanceOutput(valid=True, source="painted_lane", speed_mps=2.4,
                           observation_age_s=.1 if defect == "stale" else 0.)
    signal = TrafficSignal(state="none", raw_state="yellow" if defect == "yellow" else "none")
    obs = [Obstacle(None, "person", .9, (280, 200, 330, 320))] if defect == "pedestrian" else []
    for t in (0., .15, .3, .45):
        result = detector.update(mask, .4, t, g, obstacles=obs, lane=lane, image=image,
                                 camera=CAM, signal=signal)
    assert result == (side if defect else "")


def greens():
    lamps = [TrafficLamp((x-2, 194, x+2, 204), .54, "green", "round", True)
             for x in (299, 329)]
    return TrafficSignal(state="green", raw_state="green", lamps=lamps)


def feed(detector, sign, defect="", image=None, lane=None, start=0.):
    mask = (OPENING if sign == -1 else OPENING[:, ::-1]).copy()
    if defect == "pavement":
        mask[290:300, :] = 0
    if image is None:
        image = approach(sign, defect)
    g = RoadGuidanceOutput(valid=True, source="painted_lane", speed_mps=1.,
                           center_ground=np.array([[x, 0.] for x in range(3, 8)]))
    if lane is None:
        left, right = ((9, 32) if sign == -1 else (32, 9))
        lane = LaneEstimate(True, "tracking", left_rows=left, right_rows=right, residual_m=.009,
                            extent_m=10., left_continuous_m=(left-1)/4, right_continuous_m=(right-1)/4)
    signal = greens()
    obstacles = []
    if defect == "obsolete":
        signal.observation_age_s = .1
    if defect == "red":
        signal.raw_state = "red"
    if defect == "single_green":
        signal.lamps.pop()
    if defect == "nearby_yellow":
        signal.lamps.append(TrafficLamp((286., 194., 294., 204.), .25, "yellow", "unknown", True))
    if defect == "unrelated_yellow":
        signal.lamps.append(TrafficLamp((340., 194., 348., 204.), .25, "yellow", "unknown", True))
    if defect == "turn":
        signal.turning = True
    if defect == "pedestrian":
        obstacles.append(Obstacle(None, "person", .73, (302., 211., 331., 301.)))
    if defect == "fast":
        g.speed_mps = 6.
    if defect == "partial":
        g.partially_visible = True
    if defect == "fit":
        lane = replace(lane, residual_m=.09)
    if defect == "short":
        lane = replace(lane, extent_m=8.)
    if defect == "faint":
        lane = replace(lane, left_rows=6, right_rows=6)
    return [detector.update(mask, .4, start+.17*k, g, obstacles=obstacles, lane=lane,
                            camera=CAM, image=image, signal=signal) for k in range(3)]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("defect", ["", "gap", "single", "painted_panel", "pavement", "red",
                                    "obsolete", "turn", "single_green", "pedestrian", "fast",
                                    "partial", "fit", "faint", "short"])
def test_only_a_current_parallel_divider_beyond_a_dashed_lane_can_exclude_a_distant_opening(sign, defect):
    side = "左" if sign == -1 else "右"
    assert feed(SideOpening(), sign, defect) == ["", "", side if defect else ""]


def test_an_existing_stop_is_never_cleared_by_a_green_pair_or_paint():
    detector = SideOpening()
    assert feed(detector, -1, "gap")[-1] == "左"
    assert feed(detector, -1, start=.5) == ["左"]*3


@pytest.mark.parametrize("defect", ["", "latched", "stationary", "lost", "late", "unpaired",
                                    "paint", "conflict", "pedestrian", "stale_lane"])
def test_current_green_pair_during_motion_can_interrupt_only_a_new_opening_vote(defect):
    reader = SideOpening()
    if defect == "latched":
        assert feed(reader, -1, "gap", start=-1.)[-1] == "左"
    lane = LaneEstimate(True, "tracking", left_rows=8, right_rows=32, residual_m=.007,
                        extent_m=10., left_continuous_m=1.75, right_continuous_m=7.75)
    guidance = RoadGuidanceOutput(valid=True, source="painted_lane",
                                  speed_mps=0. if defect == "stationary" else 1.3,
                                  observation_age_s=.2 if defect == "stale_lane" else 0.)
    image = approach(-1, "gap" if defect == "paint" else "")
    obs = [Obstacle(1, "person", .9, (300, 200, 328, 340))] if defect == "pedestrian" else []
    for i, age in enumerate((.189, .445, .649)):
        signal = greens()
        signal.observation_age_s = age if defect != "late" else age + .3
        signal.green_pair_frames = i if defect != "unpaired" else 0
        if i == 0 or defect == "conflict":
            signal.raw_state = "yellow"
        if defect == "lost":
            signal.lamps.pop()
        result = reader.update(OPENING, .4, age, guidance, lane=lane, image=image,
                               camera=CAM, obstacles=obs, signal=signal)
    assert result == ("左" if defect else "")
    assert reader.verified_frames == 0


@pytest.mark.parametrize("speed,gap,expected", [(0., False, ""), (0., True, "左"), (1., False, "左")])
def test_at_rest_reconfirmation_cannot_create_a_permanent_stop_on_a_verified_divider(speed, gap, expected):
    detector = SideOpening()
    lane = LaneEstimate(True, "tracking", left_rows=9, right_rows=32, residual_m=.01,
                        extent_m=10., left_continuous_m=2., right_continuous_m=7.75)
    waiting = RoadGuidanceOutput(valid=False)
    for i in range(4):
        result = detector.update(OPENING, .4, i*.15, waiting, camera=CAM, signal=greens(),
                                 image=approach(-1, "gap" if gap else ""),
                                 reacquiring=(lane, speed))
    assert result == expected
    assert not waiting.valid
    assert detector.verified_frames == 0


@pytest.mark.parametrize("defect,expected", [("nearby_yellow", ""), ("unrelated_yellow", "左")])
def test_only_a_nearby_small_amber_box_can_be_ignored_for_independent_divider_evidence(defect, expected):
    assert feed(SideOpening(), -1, defect) == ["", "", expected]


def test_recorded_restart_beside_a_dashed_left_boundary():
    path = PROJECT_ROOT / "outputs/carla_check/rgb/live-c21b_light_pairI/0000005498.jpg"
    if not path.is_file():
        pytest.skip("Local CARLA image not installed")
    image = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    lane = LaneCamera(CAM).estimate(image)
    assert lane.valid and lane.left_continuous_m < 3. and lane.right_continuous_m > 7.
    assert feed(SideOpening(), -1, image=image, lane=lane) == [""]*3
