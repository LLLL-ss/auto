"""Matching previous-frame edges on a road wider than the field of view."""
import numpy as np

from ruralav.config import load_config
from ruralav.perception.road_extract import RoadExtractor


def test_prior_both_edges_are_interpolated_together_and_clipped_per_row(monkeypatch):
    width, height = 160, 120
    tracker = RoadExtractor(load_config(), width, height, width, height)
    rows = np.arange(110, 50, -5)
    left = np.zeros(len(rows))
    right = np.full(len(rows), width-1., float)
    left[8:], right[8:] = 45., 115.
    observed = left > 0
    # Previous midpoints are 20 at row 75 and 160 at row 110. The inferred
    # center must stay between 56 and 104 when neither verge is visible.
    tracker.prev_edges = (np.array([75, 110]), np.array([0., 140.]), np.array([40., 180.]))
    road = np.ones((height, width), np.uint8)
    original = np.interp
    lookups = []

    def observe(x, *args, **kwargs):
        lookups.append(np.size(x))
        return original(x, *args, **kwargs)

    monkeypatch.setattr(np, 'interp', observe)
    result = tracker._reconstruct(rows, left, right, observed, observed, road, road, 40, 54, 111)
    assert result.ok
    np.testing.assert_array_equal(result.mid_u[:8], [104., 104., 104., 100., 80., 60., 56., 56.])
    np.testing.assert_array_equal(result.weight[:8], np.full(8, .25))
    assert len(lookups) <= 2


def test_clipped_rows_preserve_pixel_precision_at_float_threshold():
    cfg = load_config(overrides={'segmentation': {'prob_threshold': .7}})
    tracker = RoadExtractor(cfg, 160, 120, 160, 120)
    rows = np.arange(110, 50, -5)
    left, right = np.zeros(len(rows)), np.full(len(rows), 159.)
    left[8:], right[8:] = 45., 115.
    observed = left > 0
    road = np.ones((120, 160), np.uint8)
    probability = np.full_like(road, .7, dtype=np.float32)
    result = tracker._reconstruct(rows, left, right, observed, observed, road, probability, 40, 54, 111)
    assert result.ok
    expected = .25 if np.float32(.7) >= .7 else 0.
    np.testing.assert_array_equal(result.weight[:8], np.full(8, expected))


def test_failed_scan_owns_current_probability_even_when_history_resets():
    tracker = RoadExtractor(load_config(), 160, 120, 160, 120)
    tracker.reset_frames = 1
    prob = np.full((120, 160), .15, np.float32)
    prob[3, :3] = [np.nan, np.inf, -np.inf]
    scan = tracker.extract(prob, 50.)
    assert not scan.ok and tracker.missed == 0
    expected = np.nan_to_num(prob, nan=0., posinf=1., neginf=0.)
    prob.fill(.7)
    newer = tracker.extract(prob, 119.)
    assert not newer.ok
    np.testing.assert_array_equal(scan.prob_map, expected)
    np.testing.assert_array_equal(newer.prob_map, prob)
    assert not np.shares_memory(newer.prob_map, prob)
