"""CARLA display-only surface geometry and temporal stability regressions."""
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav.carla_surface import CarlaSurfaceFilter
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput, VehicleTurn


class RouteImage(np.ndarray):
    pass


def make_frame(mask, *, frame=1, t=0.0, obstacles=(), speed=0.0):
    return FrameResult(frame, t, RoadGeometry(status="ok"), SteeringOutput(),
                       obstacles=list(obstacles), road_mask=mask,
                       steering_wheel_turn=VehicleTurn(speed_mps=speed))


def _edges_at(result, image_y, *, left):
    edge = result.road.visible_edge_px
    assert edge is not None
    side = edge[:, 0] < 80. if left else edge[:, 0] > 80.
    return edge[side & np.isfinite(edge).all(axis=1) & np.isclose(edge[:, 1], image_y)]


def test_surface_edge_is_hidden_where_a_vehicle_occludes_the_road_boundary():
    image = np.zeros((120, 160, 3), np.uint8)
    mask = np.zeros((60, 80), np.uint8)
    mask[30:, 10:70] = 1
    car = Obstacle(4, "car", .95, (8., 76., 72., 96.))

    shown = CarlaSurfaceFilter().update(image, make_frame(mask, obstacles=(car,)))

    assert shown.road_mask[40, 40] == 1 and shown.road_mask[40, 35] == 0
    assert len(_edges_at(shown, 80., left=True)) == 0
    np.testing.assert_allclose(_edges_at(shown, 80., left=False)[0, 0], 138.)


def test_surface_edge_omits_the_boundary_created_only_by_route_clipping():
    image = np.zeros((120, 160, 3), np.uint8).view(RouteImage)
    image.carla_path = SimpleNamespace(guidance=SimpleNamespace(
        polygon_px=np.array([[40., 119.], [50., 10.], [110., 10.], [120., 119.]])))
    mask = np.ones((60, 80), np.uint8)
    frame = make_frame(mask)

    shown = CarlaSurfaceFilter().update(image, frame)

    assert shown.road_mask[40, 22] == 1
    assert frame.road_mask.all()
    assert not np.isfinite(shown.road.visible_edge_px).any()


@pytest.mark.parametrize(("speed", "dt"), ((0., .1), (5., .1), (5., .2)))
def test_small_alternating_segmentation_noise_does_not_toggle_display_mask(speed, dt):
    image = np.zeros((120, 160, 3), np.uint8)
    mask = np.zeros((60, 80), np.uint8)
    mask[30:, 10:70] = 1
    flicker = mask.copy()
    flicker[30:, 10:16] = 0
    filt = CarlaSurfaceFilter()
    shown_masks = []

    for index in range(24):
        current = mask if index % 2 == 0 else flicker
        shown_masks.append(filt.update(
            image, make_frame(current, frame=index + 1, t=index * dt, speed=speed)).road_mask.copy())

    assert all(frame[40, 11] == 1 for frame in shown_masks)

    # Real small width loss which persists must still make it through display smoothing.
    for index in range(24, 38):
        output = filt.update(
            image, make_frame(flicker, frame=index + 1, t=index * dt, speed=speed))
    assert output.road_mask[40, 11] == 0



