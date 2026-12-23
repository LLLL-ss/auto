"""Exact output checks for the CPU road scan and overlapping contour windows."""

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception import preview_verge
from ruralav.perception.road_extract import RoadExtractor


@pytest.mark.parametrize('n', [29, 30, 59, 60, 97, 258])
def test_overlapping_windows_keep_their_own_arc_origin_and_rounding(n):
    # Diagonal pixels accumulate fractional distances. Subtracting two global
    # arc values would change the spline parameters by a few ulps.
    u = np.arange(n, dtype=float)
    uv = np.column_stack((u * 1.5, (u % 9) * 1.25))
    windows = list(preview_verge._window_arcs(uv))
    spans = [(0, n)] if n >= 30 else []
    if n >= 60:
        for size in [round(n * (2 / 3)), round(n * .5)]:
            spans.extend((start, start + size) for start in [0, (n - size) // 2, n - size])
    assert len(windows) == len(spans)
    for (points, arc), (start, end) in zip(windows, spans):
        observed = uv[start:end]
        np.testing.assert_array_equal(points, observed)
        lengths = np.linalg.norm(np.diff(observed, axis=0), axis=1)
        np.testing.assert_array_equal(arc, np.r_[0., np.cumsum(lengths)])


@pytest.mark.parametrize('nonfinite', [False, True])
def test_road_scan_keeps_an_independent_probability_snapshot(nonfinite):
    prob = np.zeros((120, 160), dtype=np.float32)
    prob[65:, 40:120] = .9
    if nonfinite:
        prob[80, 70:73] = [np.nan, np.inf, -np.inf]
    original = prob.copy()
    expected = np.nan_to_num(prob, nan=0., posinf=1., neginf=0.)
    scan = RoadExtractor(load_config(), 160, 120, 160, 120).extract(prob, 60.)
    assert scan.ok
    np.testing.assert_array_equal(prob, original)
    prob[:] = 0
    np.testing.assert_array_equal(scan.prob_map, expected)
