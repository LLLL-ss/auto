"""Cross-section support must remain connected to the observed reference."""
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.visible_verge import normal_corridor
from ruralav.types import RoadGeometry


def orthographic_road(curve=0.):
    # A known, invertible ground homography makes support pixel locations
    # independent of perspective and allows exact gap/vehicle-width checks.
    cam = CameraModel(200, 200, 100., 100., 100., 100., 0., 0.,
                      calibrated=True,
                      H=np.array([[0., -.5, 50.], [-.5, 0., 50.], [0., 0., 1.]]))
    x = np.linspace(20., 40., 41)
    y = curve * (x - 30.) ** 2
    points = np.c_[x, y]
    tangent = np.c_[np.ones(len(x)), 2 * curve * (x - 30.)]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    road = RoadGeometry(status="ok", confidence=.9, path_model="polyline", width=10.,
                        ref_ground=points, left_ground=points + 5 * normal,
                        right_ground=points - 5 * normal,
                        support_mask=np.ones((200, 200), np.uint8))
    return load_config(), cam, road


def test_supported_vehicle_corridor_has_the_calibrated_width():
    cfg, cam, road = orthographic_road()
    polygon, indices = normal_corridor(road, cam, cfg, {"width_m": 1.4}, True)
    assert np.array_equal(indices, np.arange(len(road.ref_ground)))
    # Width 1.4m plus configured 0.3m margin on each side = 2m total.
    assert np.array_equal(polygon[:len(indices), 0], np.full(len(indices), 98.))
    assert np.array_equal(polygon[len(indices):, 0], np.full(len(indices), 102.))


def test_support_beyond_a_lateral_gap_cannot_widen_the_corridor():
    cfg, cam, road = orthographic_road()
    road.support_mask[:, 97:99] = 0
    polygon = normal_corridor(road, cam, cfg)
    assert polygon is not None
    # The far side of the gap remains fully supported; it must not be used.
    assert np.all(road.support_mask[:, 94:97] == 1)
    assert polygon[:, 0].min() >= 98.5
    assert polygon[:, 0].max() > 100.


def test_missing_reference_support_rejects_nearby_supported_strips():
    cfg, cam, road = orthographic_road()
    road.support_mask[:, 100] = 0
    assert normal_corridor(road, cam, cfg) is None
    polygon, indices = normal_corridor(road, cam, cfg, return_indices=True)
    assert polygon is None and indices is None


@pytest.mark.parametrize("curve", [-.003, 0., .003])
def test_longitudinal_gap_is_never_bridged_even_on_a_curve(curve):
    cfg, cam, road = orthographic_road(curve)
    road.support_mask[38:43] = 0
    polygon, indices = normal_corridor(road, cam, cfg, return_indices=True)
    assert polygon is not None
    assert np.all(np.diff(indices) == 1)
    assert polygon[:, 1].max() < 38. or polygon[:, 1].min() >= 43.


def test_completely_unsupported_road_has_no_corridor():
    cfg, cam, road = orthographic_road()
    road.support_mask[:] = 0
    assert normal_corridor(road, cam, cfg) is None
