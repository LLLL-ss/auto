"""Shared camera stop-line positioning, using distance from the bumper."""
from dataclasses import replace
import math

import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach, VisualStop
from ruralav.types import RoadGeometry, StopTarget
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM


@pytest.mark.parametrize("path", PROFILES)
def test_one_pixel_sampling_difference_keeps_the_nearer_tracked_bar(path):
    cfg = profile(path)
    tracker = VisualApproach()
    recognizer = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    for t, gap in ((.1, 3.64), (.3, 3.40)):
        image, lane, signal = _approach_fixture(gap)
        # A 2.2 m wide parallel edge is visible behind the full-width line.
        # The two detectors sample the near edge on pixel and ground grids.
        row = round(CAM.cy + CAM.fy * CAM.height_m / (gap + 2.84))
        half = int(1.1 * CAM.fx / (gap + 2.84))
        image[row-2:row+1, :320-half] = 122
        image[row-2:row+1, 320+half:] = 122
        tracker.update(image, CAM, lane, signal, t, 1.2, True, False)
        recognizer.locate_stop(signal, image, CAM, [], t, offset_m=.84)

    assert signal.stop_measured and signal.stop.distance_m == pytest.approx(3.38, abs=.02)
    assert tracker.current.distance_m == pytest.approx(3.43, abs=.02)
    signal.stop = tracker.current.reconcile(signal.stop, CAM, measured=signal.stop_measured)
    assert isinstance(signal.stop, VisualStop) and signal.stop.approach
    assert signal.stop.distance_m == pytest.approx(3.38, abs=.02)
    road = RoadGeometry(status="ok", confidence=.9)
    advice = AdvisoryFSM(cfg).update(road, [], t, True, signal, 1.2, corridor_verified=True)
    assert advice.state == "SLOW"


@pytest.mark.parametrize("case", ["cached", "wrong_row", "wrong_offset", "nearer_line", "reached",
                                  "queue", "crosswalk", "braking", "inconsistent_projection"])
def test_nearer_or_uncertain_target_vetoes_a_tracked_approach(case):
    bar = VisualStop("stop_line", 3.425, row_v=325., approach=True)
    kind = {"queue": "lead_vehicle", "crosswalk": "crosswalk"}.get(case, "stop_line")
    gap = {"nearer_line": 1.9, "inconsistent_projection": 3.20}.get(case, 3.38)
    target = StopTarget(kind, gap, row_v=319. if case == "wrong_row" else 325.97,
                        reached=case == "reached")
    if case == "braking":
        bar = VisualStop("stop_line", 2.68, row_v=343., approach=True)
        target = StopTarget("stop_line", 2.64, row_v=343.95)
    stop = bar.reconcile(target, CAM, .5 if case == "wrong_offset" else .84, measured=case != "cached")
    assert stop is target


@pytest.mark.parametrize("case", ["fresh", "cached", "wrong_distance", "wrong_offset", "uncalibrated",
                                  "near", "reached", "no_distance", "queue", "crosswalk"])
def test_pending_pair_requires_current_matching_metric_evidence(case):
    pending = VisualStop("none", approach=True)
    # The calibrated camera puts row 275 at 9.52 m from the front bumper.
    kind = {"queue": "lead_vehicle", "crosswalk": "crosswalk"}.get(case, "stop_line")
    gap = {"wrong_distance": 5.2, "no_distance": math.nan, "near": 3.}.get(case, 9.50)
    target = StopTarget(kind, gap, row_v=334. if case == "near" else 275., reached=case == "reached")
    cam = replace(CAM, calibrated=False) if case == "uncalibrated" else CAM
    stop = pending.reconcile(target, cam, .25 if case == "wrong_offset" else .84, measured=case != "cached")
    if case == "fresh":
        assert stop.approach and stop.distance_m == pytest.approx(9.50)
    else:
        assert stop is target
