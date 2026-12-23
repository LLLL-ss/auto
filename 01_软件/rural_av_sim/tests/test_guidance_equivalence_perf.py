"""Equivalence of dense road-guidance samples, clipping and candidate order."""

import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.planning import road_guidance


@pytest.mark.parametrize('clip', [False, True])
@pytest.mark.parametrize('shifts', [1, 37])
def test_section_samples_match_individual_pixel_checks(clip, shifts):
    camera = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
    tracker = VisibleRoadGuidance({'road_guidance': {'allow_side_clipping': clip}}, camera)
    mask = np.ones((11, 13), np.float32)
    mask[3, 5:8] = [np.nan, .49, .5]
    shape = (8, shifts, 17)
    u = np.broadcast_to(np.linspace(.5, 11.5, 17), shape).copy()
    v = np.full(shape, 3.)
    v[0] = 0.
    u[2, :, :8] = -1.
    v[2] = 4.
    u[3, :, -1] = np.inf
    u[4, :, 8] = np.nan
    v[5, :, -1] = 10.5
    v[6] = 4.
    u[6, :, -1] = 12.5
    v[7] = -np.inf
    for last in [1, 8]:
        dims = (last, shifts, 17)
        actual = np.zeros(dims, bool)
        accepted = np.zeros(dims, bool)
        for index in np.ndindex(dims):
            x, y = u[index], v[index]
            if np.isfinite(x) and 0. <= y < 10.5:
                if 0. <= x < 12.5:
                    actual[index] = accepted[index] = mask[round(y), round(x)] >= .5
                elif clip:
                    accepted[index] = True
        expected = accepted.all(axis=-1) & (actual.sum(axis=-1) >= 9) & actual[..., 8]
        valid, observed = tracker._section_support_uv(u[:last].ravel(), v[:last].ravel(), mask, dims)
        np.testing.assert_array_equal(valid, expected)
        np.testing.assert_array_equal(observed, actual)


@pytest.mark.parametrize('shifts', [1, 37])
def test_first_usable_interval_respects_offset_order_and_exact_minimum_length(shifts):
    rng = np.random.default_rng(153)
    samples = np.arange(126) * .2
    for _ in range(12):
        ok = rng.random((len(samples), shifts)) > .12
        # Two short fragments then two eligible intervals. Pick the first.
        ok[:, 0] = False
        ok[0:2, 0] = ok[3:18, 0] = ok[20:36, 0] = ok[45:, 0] = True
        expected = []
        for col in range(shifts):
            first = None
            for row, available in enumerate([*ok[:, col], False]):
                if available and first is None:
                    first = row
                if not available and first is not None:
                    length = float(samples[row-1] - samples[first])
                    if row-first >= 3 and length >= 3.:
                        expected.append((first, row, col, length))
                        break
                    first = None
        assert expected[0] == (20, 36, 0, 3.)
        assert road_guidance._first_supported_runs(ok, samples, 3.) == expected


@pytest.mark.parametrize('shape', [(0, 13), (11, 0)])
def test_empty_support_image_never_supplies_a_section(shape):
    tracker = VisibleRoadGuidance({}, None)
    valid, seen = tracker._section_support(np.zeros((17, 2)), np.empty(shape), (1, 17))
    assert not valid.any() and not seen.any()
