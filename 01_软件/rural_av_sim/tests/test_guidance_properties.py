"""Generated checks for full-width visible-pavement support and side clipping."""
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav.planning import road_guidance
from ruralav.planning.road_guidance import VisibleRoadGuidance


def test_generated_finite_candidate_residual_medians_match_numpy():
    """Fast candidate scoring must retain ordinary median semantics for odd and even overlap."""
    rng = np.random.default_rng(18183)
    median_value = getattr(road_guidance, "_median_value", lambda values: float("nan"))
    for size in range(1, 258):
        residual = rng.normal(0., 3., size=size)
        for values in (residual, residual[::-1], rng.permutation(residual)):
            assert median_value(values) == np.median(values)


@pytest.mark.parametrize("allow_clipping", [False, True])
def test_generated_cross_sections_require_observed_center_and_contiguous_visible_width(allow_clipping):
    """A camera crop may excuse only out-of-view side samples, never image holes."""
    rng = np.random.default_rng(20261214)
    mask = rng.integers(0, 2, size=(9, 13), dtype=np.uint8)
    pixels = np.empty((512, 17, 2), dtype=np.float64)
    pixels[..., 0] = rng.uniform(-10., 22., size=(512, 17))
    pixels[..., 1] = rng.uniform(-2., 11., size=(512, 17))
    pixels[0, :, :] = np.column_stack((np.linspace(-8., 8., 17), np.full(17, 4.)))
    pixels[1, :, :] = np.column_stack((np.linspace(-8., 8., 17), np.full(17, 3.)))
    pixels[2, :, :] = np.column_stack((np.linspace(0., 16., 17), np.full(17, 4.)))
    pixels[3, :, :] = np.column_stack((np.linspace(0., 12., 17), np.full(17, 3.)))
    pixels[4, :, :] = np.column_stack((np.linspace(0., 12., 17), np.full(17, -1.)))
    pixels[5, 8, 0] = np.nan
    mask[4, :].fill(1)
    mask[3, :].fill(1)
    mask[3, 4] = 0

    estimator = VisibleRoadGuidance(
        {"road_guidance": {"allow_side_clipping": allow_clipping}}, SimpleNamespace())
    valid, actual = estimator._section_support(pixels.reshape(-1, 2), mask, (512, 17))

    expected = np.zeros(512, dtype=bool)
    for row, section in enumerate(pixels):
        inside = []
        center_is_observed = False
        rejected = False
        for index, (u, v) in enumerate(section):
            vertical = np.isfinite((u, v)).all() and 0. <= v < mask.shape[0] - .5
            in_image = vertical and 0. <= u < mask.shape[1] - .5
            observed = bool(mask[int(np.rint(v)), int(np.rint(u))] >= .5) if in_image else False
            if index == 8:
                center_is_observed = observed
            if in_image:
                inside.append(observed)
                rejected |= not observed
            elif not (allow_clipping and vertical):
                rejected = True
        expected[row] = (not rejected and len(inside) >= 9 and center_is_observed)

    np.testing.assert_array_equal(valid, expected)
    expected_actual = np.zeros((512, 17), dtype=bool)
    for row, section in enumerate(pixels):
        for index, (u, v) in enumerate(section):
            if (np.isfinite((u, v)).all() and 0. <= v < mask.shape[0] - .5
                    and 0. <= u < mask.shape[1] - .5):
                expected_actual[row, index] = mask[int(np.rint(v)), int(np.rint(u))] >= .5
    np.testing.assert_array_equal(actual, expected_actual)
    if allow_clipping:
        assert valid[0]
        assert valid[2]
    else:
        assert not valid[0]
        assert not valid[2]
    assert not valid[1]
    assert not valid[3]
    assert not valid[4]
    assert not valid[5]
