"""Reuse fully checked geometry within one update only."""
import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import RoadGeometry


def camera():
    return CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)


@pytest.mark.parametrize('dtype', [np.uint8, np.float32, bool])
def test_section_support_tracks_a_reused_mask_buffer(dtype):
    cam = camera()
    tracker = VisibleRoadGuidance({}, cam)
    mask = np.ones((480, 640), dtype)
    points = np.column_stack((np.linspace(3., 22., 96), np.zeros(96)))
    assert tracker._checked_band(points, 1.15, cam, 1., mask, check_sections=True) is not None
    # A single missing corner is tolerated by the area threshold. The exact
    # cross-section endpoint must still fail immediately and then recover.
    u, v = cam.ground_to_image(3., 1.15)
    i, j = round(v[0]), round(u[0])
    mask[i, j] = 0
    assert tracker._checked_band(points, 1.15, cam, 1., mask) is not None
    assert tracker._checked_band(points, 1.15, cam, 1., mask, check_sections=True) is None
    mask[i, j] = 1
    assert tracker._checked_band(points, 1.15, cam, 1., mask, check_sections=True) is not None


def test_unchanged_straight_band_is_rasterized_once_per_frame():
    checked = []

    class ObserveBands(VisibleRoadGuidance):
        def _checked_band(self, points, *args, **kwargs):
            result = super()._checked_band(points, *args, **kwargs)
            if result is not None and kwargs.get('check_sections'):
                checked.append(points.copy())
            return result

    mask = np.ones((480, 640), np.uint8)
    road = RoadGeometry(status='ok', confidence=.9, unit='m', width=8., path_model='polyline',
                        ref_ground=np.array([[2., 0.], [9., 0.], [27., 0.]]), support_mask=mask)
    tracker = ObserveBands({'road_guidance': {'max_lateral_adjustment_m': 0.}}, camera())
    result = tracker.update(road, 0., 10.)
    assert result.distance_m == pytest.approx(25.)
    assert len(checked) == 1
    np.testing.assert_array_equal(checked[0], result.center_ground)
    mask[310:315, :] = 0
    next_frame = tracker.update(road, .2, 10.)
    assert next_frame.distance_m < result.distance_m
