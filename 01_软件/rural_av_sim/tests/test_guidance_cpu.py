"""The dense steering search must preserve every sample and its pixel rounding."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import RoadGeometry


def camera():
    return CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)


def test_integer_vertices_allow_fractional_tangents():
    points = np.array([[3, 0], [5, 1], [6, 1]], np.int32)
    cam = camera()
    tracker = VisibleRoadGuidance({}, cam)
    mask = np.ones((480, 640), np.uint8)
    polygon, _ = tracker._checked_band(points, 1., cam, 1., mask)
    np.testing.assert_array_equal(polygon[1], points[1]+np.array([-.5, 1.5])/np.sqrt(2.5))


def test_dense_search_bounds_temporary_vectors_without_changing_sample_order():
    batches = []

    class ObserveSearch(VisibleRoadGuidance):
        def _section_support_uv(self, u, v, mask, shape):
            if len(shape) == 3:
                batches.append((u.copy(), v.copy()))
            return super()._section_support_uv(u, v, mask, shape)

    cam = camera()
    road = RoadGeometry(status='ok', confidence=.9, unit='m', width=8., path_model='polyline',
                        ref_ground=np.array([[2., 0.], [9., 0.], [27., 0.]]),
                        support_mask=np.ones((480, 640), np.uint8))
    result = ObserveSearch({}, cam).update(road, 0., 10.)
    assert result.distance_m == pytest.approx(25.)
    x = 2. + np.linspace(0., 25., 126)[:, None, None]
    y = np.linspace(-1.8, 1.8, 37)[:, None] + np.linspace(-1.15, 1.15, 17)
    expected = cam.ground_to_image(*np.broadcast_arrays(x, y))
    for component, values in zip(zip(*batches), expected):
        np.testing.assert_array_equal(np.concatenate(component), values)
    # Each double-precision coordinate vector stays within 256 KiB, even on
    # the longest permitted 25 m search with all 37 lateral offsets.
    assert batches and max(u.nbytes for u, _ in batches) <= 256 * 1024


@pytest.mark.parametrize('model', ['level', 'rotated', 'distorted', 'homography', 'custom'])
def test_band_pixels_match_camera_with_metric_scaling_and_nonstandard_models(model):
    cam = camera()
    if model == 'rotated':
        cam = replace(cam, pitch=.08, yaw=-.14)
    elif model == 'distorted':
        cam = replace(cam, dist=np.array([.01, .02, 0., .002, .001]))
    elif model == 'homography':
        cam = replace(cam, H=np.linalg.inv([[320., -268.511, 0.], [240., 0., 362.49], [1., 0., 0.]]))
    elif model == 'custom':
        class OffsetCamera(CameraModel):
            def ground_to_image(self, x, y):
                u, v = super().ground_to_image(x, y)
                return u + 3., v - 2.
        cam = OffsetCamera(**vars(cam))
    x = np.linspace(4., 24., 111)
    points = np.column_stack((x, .005*x*x))
    support = np.ones((480, 640), np.uint8)
    band = VisibleRoadGuidance({}, cam)._checked_band(points, 1.15, cam, 1.35, support, check_sections=True)
    assert band is not None
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    polygon = np.vstack((points+1.15*normal, (points-1.15*normal)[::-1]))
    np.testing.assert_array_equal(band[0], polygon)
    np.testing.assert_array_equal(band[1], np.column_stack(cam.ground_to_image(*(polygon/1.35).T)))


@pytest.mark.parametrize('value', [1, 2, 255])
def test_integer_mask_allows_one_boundary_pixel_but_rejects_even_one_interior_hole(value):
    cam = camera()
    tracker = VisibleRoadGuidance({}, cam)
    points = np.column_stack((np.linspace(3., 22., 96), np.zeros(96)))
    mask = np.full((480, 640), value, np.uint8)
    _, px = tracker._checked_band(points, 1.15, cam, 1., mask)
    raster = np.zeros_like(mask)
    cv2.fillPoly(raster, [np.rint(px).astype(np.int32)], 1)
    interior = cv2.erode(raster, np.ones((3, 3), np.uint8))
    for region, accepted in [(raster-interior, True), (interior, False)]:
        row, col = np.argwhere(region)[0]
        broken = mask.copy()
        broken[row, col] = 0
        assert (tracker._checked_band(points, 1.15, cam, 1., broken) is not None) == accepted
