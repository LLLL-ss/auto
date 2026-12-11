"""Pavement gating at sparse evidence, horizon and resize boundaries."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.perception.surface import PavedSurfaceRecovery


@pytest.mark.parametrize("seed", [3, 27, 491])
@pytest.mark.parametrize("horizon", [0., 340., 690., 900.])
def test_sparse_sidewalk_evidence_preserves_observed_road(seed, horizon):
    rng = np.random.default_rng(seed)
    # Random road confidence, with sidewalk occupying less than 28% of
    # every central row. High lateral sidewalk confidence must not widen it.
    road = rng.uniform(.01, .99, (360, 640)).astype(np.float32)
    sidewalk = np.zeros_like(road)
    sidewalk[:, :180] = .98
    sidewalk[:, 480:] = .98
    sidewalk[:, 250:270] = .98
    image = np.full((720, 1280, 3), 115, np.uint8)
    tracker = PavedSurfaceRecovery(load_config())
    tracker.last_fraction = .5
    before = road.copy()
    result = tracker.refine(road, sidewalk, image, horizon)
    assert result is road
    assert np.array_equal(road, before)
    assert tracker.last_fraction == 0.


def test_resized_lateral_semantics_cannot_create_central_pavement():
    road = np.zeros((360, 640), np.float32)
    road[180:, 220:420] = .98
    sidewalk = np.zeros((90, 160), np.float32)
    sidewalk[45:, :48] = .98
    sidewalk[45:, 112:] = .98
    image = np.full((720, 1280, 3), 115, np.uint8)
    tracker = PavedSurfaceRecovery(load_config())
    result = tracker.refine(road, sidewalk, image, 340.)
    assert result is road
    assert tracker.last_fraction == 0.


@pytest.mark.parametrize("disabled,missing", [(True, False), (False, True)])
def test_disabled_or_missing_semantics_clears_previous_recovery(disabled, missing):
    cfg = load_config(overrides={"road": {"paved_surface": {"enabled": not disabled}}})
    tracker = PavedSurfaceRecovery(cfg)
    tracker.last_fraction = .4
    road = np.full((72, 128), .02, np.float32)
    sidewalk = None if missing else np.full_like(road, .98)
    image = np.full((144, 256, 3), 115, np.uint8)
    assert tracker.refine(road, sidewalk, image, 60.) is road
    assert tracker.last_fraction == 0.
