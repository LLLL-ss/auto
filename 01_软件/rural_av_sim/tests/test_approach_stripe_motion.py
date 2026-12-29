"""A distant one-row crosswalk needs the current lane, light and measured motion."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.advisory import can_approach_stop
from ruralav.planning.visual_stop import VisualApproach, zebra_edge
from ruralav.types import StopTarget
from test_live_flank import _approach_fixture
from test_marked_lane import CAM


def striped_row(row, shift=0.):
    frame = np.full((CAM.height, CAM.width, 3), 110, np.uint8)
    z = CAM.height_m * CAM.fy / (row - CAM.cy)
    y = (np.arange(CAM.width)-CAM.cx)*z/CAM.fx - shift
    frame[row, np.abs(y-np.rint(y)) < .25] = 195
    assert zebra_edge(frame, CAM, .84)[2] is False
    return frame


def approach(phase='red', fault=''):
    _, lane, signal = _approach_fixture(color=phase)
    tracker = VisualApproach()
    for index, row in enumerate((255, 255, 256)):
        t, speed, straight, shift = index*.25, 2.6, True, 0.
        if index == 2:
            if fault == 'stale':
                signal.observation_age_s = .1
            if fault == 'conflict':
                signal.lamps[0].color = 'green'
            if fault == 'shift':
                shift = .5
            if fault == 'missing':
                signal.raw_state = 'unknown'
            if fault == 'stopped':
                speed = 0.
            if fault == 'turn':
                straight = False
            if fault == 'old':
                t = .25
            if fault == 'gap':
                t = 1.
            if fault == 'frozen':
                row = 255
            if fault == 'jump':
                row = 260
            if fault == 'wrong_way':
                row = 254
            if fault == 'no_lane':
                lane = replace(lane, right_rows=0)
        tracker.update(striped_row(row, shift), CAM, lane, signal, t, speed, straight, False)
        if index < 2:
            assert tracker.current is None or not math.isfinite(tracker.current.coast_range_m)
    signal.stop = tracker.current
    return signal


def coasting(signal, speed=2.6, path=True):
    return can_approach_stop(signal, speed, verified_path=path, moving=.8, reaction=.7,
                             decel=2., signal_near=8.)


@pytest.mark.parametrize('phase', ['red', 'yellow'])
def test_single_row_only_allows_rolling_on_a_fresh_verified_path(phase):
    signal = approach(phase)
    stop = signal.stop
    assert stop.kind == 'crosswalk' and 11. < stop.coast_range_m < stop.distance_m-3.6
    assert coasting(signal)
    assert not coasting(signal, speed=0.) and not coasting(signal, path=False)
    assert not coasting(replace(signal, raw_state='unknown'))
    for kind in ('stop_line', 'lead_vehicle'):
        near = StopTarget(kind, 1.4, observation_age_s=0.)
        assert stop.reconcile(near, CAM) is near


@pytest.mark.parametrize('fault', ['stale', 'conflict', 'shift', 'missing', 'stopped', 'turn', 'old',
                                   'gap', 'frozen', 'jump', 'wrong_way', 'no_lane'])
def test_reject_missing_evidence_or_implausible_range_change(fault):
    assert not coasting(approach(fault=fault))
