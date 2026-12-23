"""Seeded generated checks for blade localization and frozen-reference bugs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ruralav.perception.wiper import WiperOcclusion


HEIGHT, WIDTH = 180, 320


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.indices((HEIGHT, WIDTH))
    gray = 142. + 24. * x / WIDTH + 13. * y / HEIGHT
    gray += rng.normal(0., 2.5, (HEIGHT, WIDTH))
    return np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def _blade(image: np.ndarray, center: float, slope: float, thickness: int):
    y, x = np.indices(image.shape[:2])
    truth = np.abs(y - (center + slope * (x - (WIDTH - 1) / 2))) <= thickness / 2
    current = image.copy()
    current[truth] = (8, 10, 12)
    return current, truth


def _detector():
    return WiperOcclusion({"wiper": {"work_width": 320}}, WIDTH, HEIGHT)


@pytest.mark.parametrize("seed", range(8))
def test_generated_blades_are_masked_locally_and_clear_on_the_next_clear_frame(seed):
    """v0.15.0: mask just each real new blade across offsets/slopes/thicknesses."""
    rng = np.random.default_rng(seed + 441)
    background = _scene(seed)
    center = float(rng.uniform(78, 112))
    slope = float(rng.choice([-0.30, -0.15, 0.0, 0.15, 0.30]))
    thickness = int(rng.choice([12, 16, 20]))
    current, truth = _blade(background, center, slope, thickness)
    before = current.copy()
    detector = _detector()
    assert not detector.update(background, 0.).active
    found = detector.update(current, 1 / 16)
    assert found.active
    assert np.count_nonzero(found.mask[truth]) / np.count_nonzero(truth) >= .90
    assert found.coverage <= .30
    assert np.array_equal(current, before)
    cleared = detector.update(background, 2 / 16)
    assert not cleared.active and not np.any(cleared.mask)


@pytest.mark.parametrize("seed", range(6))
def test_generated_shifted_dark_forest_never_forms_a_fictional_blade(seed):
    """v0.15.0: dark texture and motion cannot combine as a long smooth strip."""
    rng = np.random.default_rng(seed + 75)
    forest = rng.integers(2, 52, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    detector = _detector()
    for frame in range(7):
        image = np.roll(forest, int(rng.integers(-12, 13)), axis=1)
        assert not detector.update(image, frame / 16).active


@pytest.mark.parametrize("seed", range(5))
def test_paused_generated_blade_expires_and_a_new_position_remains_detectable(seed):
    """v0.15.1: a dark blade cannot renew its old bright reference indefinitely."""
    rng = np.random.default_rng(seed + 902)
    background = _scene(seed + 100)
    first_center = float(rng.uniform(58, 117))
    second_center = 140.0 - first_center + 58.0
    thickness = int(rng.choice([12, 18, 22]))
    first, _ = _blade(background, first_center, 0., thickness)
    detector = _detector()
    detector.update(background, 0.)
    assert detector.update(first, 1 / 16).active
    paused = [detector.update(first, k / 16) for k in range(2, 25)]
    assert all(row.active for row in paused[:2])
    assert not any(row.active for row in paused[2:])
    moved, truth = _blade(background, second_center, 0., thickness)
    fresh = detector.update(moved, 25 / 16)
    assert fresh.active
    assert np.count_nonzero(fresh.mask[truth]) / np.count_nonzero(truth) >= .90


def test_generated_nonmonotone_and_expired_timestamps_never_reuse_old_reference():
    background = _scene(1001)
    current, _ = _blade(background, 90, .15, 16)
    detector = _detector()
    detector.update(background, 3.)
    assert detector.update(current, 3.0625).active
    assert not detector.update(current, 3.25).active
    detector.update(background, 5.)
    assert detector.update(current, 5.0625).active
    assert not detector.update(current, 4.9).active
    assert not detector.update(current, math.nan).active
