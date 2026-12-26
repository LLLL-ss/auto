"""Use only evidence present at the camera and the measured speed."""
from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, VisualStop
from ruralav.types import StopTarget, TrafficLamp, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_hazard_detector import _detector
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import ok_road


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("case", ["left", "right", "straight", "inside", "second", "stale", "stopped",
                                  "blocked", "paint", "close", "turn", "no_path", "mixed", "duplicate"])
def test_side_arrow_during_a_single_missed_red_exposure(path, case):
    tracker, fsm = VisualApproach(), AdvisoryFSM(profile(path))
    image, lane, red = _approach_fixture()
    image.fill(117)
    red.lamps = [replace(lamp, shape="round") for lamp in red.lamps]
    red.light_distance_m = 25.3 if case == "close" else 45.
    tracker.update(image, CAM, lane, red, 1., 1.8, True, False)
    red.stop = tracker.current
    assert fsm.update(ok_road(), [], 1., True, red, 1.8, corridor_verified=True).state == "SLOW"
    x = {"inside": 330, "left": 225}.get(case, 407)
    arrow = TrafficLamp((x, 210, x+5, 220), .34, "yellow",
                        {"straight": "round", "right": "arrow_right"}.get(case, "arrow_left"), True, 9.)
    signal = TrafficSignal(state="red", raw_state="yellow", lamps=[arrow], turning=case == "turn",
                           observation_age_s=.41 if case == "stale" else .18, light_distance_m=5.75)
    if case == "mixed":
        signal.lamps.append(replace(arrow, shape="round", color="green"))
    if case == "paint":
        image[310:316] = 245
    speed = 0. if case == "stopped" else 1.8
    t = 1. if case == "duplicate" else 1.18
    tracker.update(image, CAM, lane, signal, t, speed, True, False)
    if case == "second":
        t += .15
        tracker.update(image, CAM, lane, signal, t, speed, True, False)
    stop = StopTarget("lead_vehicle", 3.) if case == "blocked" else StopTarget()
    signal.stop = tracker.current.reconcile(stop, CAM) if tracker.current else stop
    result = fsm.update(ok_road(), [], t, True, signal, speed, corridor_verified=case != "no_path")
    if case in ("left", "right"):
        assert result.state == "SLOW"
        assert math.isfinite(signal.stop.coast_range_m) and signal.stop.coast_range_m < 45.
        assert signal.state == "red" and signal.raw_state == "yellow"
        assert fsm.update(ok_road(), [], 1.4, True, signal, 0., corridor_verified=True).state == "WAIT"
    else:
        assert result.state == "WAIT"


@pytest.mark.parametrize("case", ["rising", "pixel", "flat", "miss", "changed", "duplicate", "instant", "wrong"])
def test_compact_mixed_confidence_uses_three_distinct_current_crops(case):
    detector = _detector()
    pattern = np.full((6, 13), 88, np.uint8)
    pattern[1:4, 3:10] = 236
    pattern[3:5, 5:11] = 195
    widths = (13, 13 if case == "pixel" else 15, 18)
    if case == "flat":
        widths = (13, 13, 13)
    sequence = []
    for i, width in enumerate(widths):
        img = np.full((480, 640, 3), 88, np.uint8)
        x, y, h = 290+2*i, 305+7*i, (6, 8 if case == "instant" else 7, 9)[i]
        patch = 255-pattern if i == 2 and case == "changed" else pattern
        img[y:y+h, x:x+width] = cv2.resize(patch, (width, h))[:, :, None]
        score = (.18, .78 if case == "instant" else .36, .17)[i]
        detector.model.rows = [[x, y, x+width, y+h, score, int(i == 2 and case == "wrong")]]
        if case == "miss" and i == 1:
            detector.model.rows = []
        sequence.append(detector.detect(img, .16 if case == "duplicate" and i == 2 else .16*i))
    if case == "instant":
        assert len(sequence[1]) == len(sequence[2]) == 1
        assert sequence[1][0].track_id == sequence[2][0].track_id
    elif case in ("rising", "pixel"):
        assert sequence[:2] == [[], []]
        item, = sequence[2]
        assert item.score == pytest.approx(.17) and item.box == (294., 319., 312., 328.)
        assert len(detector.tracks) == 1
    else:
        assert sequence == [[], [], []]


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("case", ["clear", "near", "rest", "noise", "lost", "stale", "no_row", "braked"])
def test_slow_rolling_does_not_latch_a_distant_painted_target(path, case):
    fsm = AdvisoryFSM(profile(path))
    red = TrafficSignal(state="red", raw_state="red", light_distance_m=36.)
    for i, (kind, speed) in enumerate([("none", 1.75), ("stop_line", .83),
                                       ("crosswalk", .47), ("stop_line", .39), ("crosswalk", .33)]):
        stop = VisualStop(kind, 17.3 if kind == "crosswalk" else 14.9, approach=True,
                          row_v=260., segment_px=(290., 260., 350., 260.) if kind == "stop_line" else None)
        if i == 3:
            if case == "near":
                stop.distance_m = 3.
            elif case == "no_row":
                stop.row_v = math.nan
            elif case == "rest":
                speed = 0.
            elif case == "noise":
                speed = .2
            elif case == "braked":
                stop.reached = True
            elif case == "stale":
                red.observation_age_s = .15
        red.stop = stop
        advice = fsm.update(ok_road(), [], i*.2, True, red, speed,
                            corridor_verified=not (case == "lost" and i == 3))
        assert advice.state == ("SLOW" if i < 3 or case == "clear" else "WAIT")
