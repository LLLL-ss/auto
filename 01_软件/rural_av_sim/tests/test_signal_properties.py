"""Generated regression checks for the optimized stop-marking percentile."""
import warnings

import numpy as np
import pytest

from ruralav.perception.traffic_light import _nanpercentile_rows


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rowwise_percentile_matches_numpy_for_varied_missingness_and_infinities(dtype):
    """Changing the paint-background order statistic must preserve NumPy's linear quantile."""
    rng = np.random.default_rng(25012)
    samples = rng.normal(110, 35, size=(257, 64)).astype(dtype)
    samples[rng.random(samples.shape) < .23] = np.nan
    samples[2] = np.nan
    samples[7, 4] = -np.inf
    samples[11, 57] = np.inf
    for percentile in (0., 3., 30., 50., 86.5, 100.):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.nanpercentile(samples, percentile, axis=1)
        actual = _nanpercentile_rows(samples, percentile)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seed", range(8))
def test_generated_shaded_stop_lines_remain_visible_in_local_road_texture(seed):
    """Sunny and shaded patches must not turn road brightness into a painted stop line."""
    import cv2

    from ruralav.geometry.camera import CameraModel
    from ruralav.perception.traffic_light import find_stop_marking

    width, height = 960, 540
    camera = CameraModel(width, height, 900., 900., width/2, height/2, 0., 0., 1.4, True)
    rng = np.random.default_rng(seed)
    rows = np.linspace(55 + seed * 3, 125 + seed * 2, height, dtype=np.float32)
    image = np.repeat(rows[:, None, None], width, axis=1)
    image = np.repeat(image, 3, axis=2)
    image += rng.normal(0., 3., image.shape).astype(np.float32)
    image = np.clip(image, 0, 255).astype(np.uint8)

    distance = float(rng.uniform(9., 15.))
    thickness = float(rng.uniform(.22, .38))
    x, y = camera.ground_to_image([distance, distance, distance+thickness, distance+thickness],
                                  [-3.5, 3.5, 3.5, -3.5])
    polygon = np.rint(np.column_stack((x, y))).astype(np.int32)
    cv2.fillPoly(image, [polygon], (232, 235, 230))

    found = find_stop_marking(image, camera, [])
    assert found is not None and found.kind == "stop_line", seed
    assert abs(found.distance_m - distance) <= .4, (seed, distance, found.distance_m)

