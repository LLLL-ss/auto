"""Check that the camera picks the bar in front of a distant zebra."""
from dataclasses import replace

import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach
from ruralav.types import StopTarget
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_red_stop_position import painted_intersection
from test_traffic_light import ok_road


def observe(fault=None):
    _, lane, signal = _approach_fixture()
    signal.lamps = [replace(lamp, shape="round") for lamp in signal.lamps]
    signal.light_distance_m = 40.
    tracker = VisualApproach()
    for i in range(3):
        image = painted_intersection(16., bar=not (fault == 'missing' and i == 2))
        t = i*.18
        speed = 1.6
        if i == 2:
            if fault == "turn":
                signal.turning = True
            if fault == "duplicate":
                t = .18
            if fault == "lost":
                signal.raw_state = "none"
            if fault == "stopped":
                speed = 0.
            if fault == "other_pair":
                signal.lamps = [replace(l, box=(x, 185, x+6, 201)) for l, x in zip(signal.lamps, (280, 320))]
            if fault == "one_side":
                lane = replace(lane, left_rows=1)
        tracker.update(image, CAM, lane, signal, t, speed, True, False)
        if i == 1:
            assert tracker.current.kind == 'crosswalk'
    signal.stop = tracker.current
    return signal


@pytest.mark.parametrize('path', PROFILES)
def test_distant_repeated_bar_is_the_stop_position_before_the_crosswalk(path):
    signal = observe()
    assert signal.stop.kind == 'stop_line'
    assert signal.stop.distance_m == pytest.approx(15.64, abs=.08)
    assert signal.stop.segment_px is not None
    fsm = AdvisoryFSM(profile(path))
    assert fsm.update(ok_road(), [], .36, True, signal, 1.6, corridor_verified=True).state == 'SLOW'
    assert fsm.update(ok_road(), [], .54, True, signal, 0., corridor_verified=True).state == 'WAIT'


@pytest.mark.parametrize("fault", ["turn", "duplicate", "lost", "stopped", "other_pair", "one_side", "missing"])
def test_no_distant_bar_from_a_single_or_stale_exposure(fault):
    signal = observe(fault)
    assert signal.stop is None or signal.stop.kind != "stop_line" or not signal.stop.approach


@pytest.mark.parametrize("kind", ["lead_vehicle", "stop_line", "crosswalk"])
def test_nearer_queue_or_marking_remains_the_limit(kind):
    signal = observe()
    near = StopTarget(kind, 2., observation_age_s=0.)
    assert signal.stop.reconcile(near, CAM) is near
