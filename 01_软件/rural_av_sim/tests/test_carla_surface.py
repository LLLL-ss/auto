from dataclasses import replace
import numpy as np

from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VehicleTurn, Obstacle


def test_parked_road_flicker_and_fresh_obstacle_holes():
    from ruralav.carla_surface import CarlaSurfaceFilter
    filt = CarlaSurfaceFilter()
    image = np.zeros((120, 160, 3), np.uint8)
    mask = np.zeros((60, 80), np.uint8)
    mask[30:, 10:70] = 1
    result = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), road_mask=mask,
                         steering_wheel_turn=VehicleTurn(speed_mps=0.))
    filt.update(image, result)
    noisy = mask.copy()
    noisy[30:, :16] = 0
    current = replace(result, frame_idx=2, t_s=.09, road_mask=noisy,
                      obstacles=[Obstacle(1, 'car', .9, (50, 70, 90, 110))])
    shown = filt.update(image, current)
    assert shown.road_mask[40, 11] and not shown.road_mask[45, 35]
    assert noisy[45, 35] and not noisy[40, 11]
    assert shown.road is not current.road
    assert np.isnan(shown.road.visible_edge_px).any()
    assert np.array_equal(filt.update(image, current).road_mask, shown.road_mask)
    assert not filt.update(image, replace(current, frame_idx=3, t_s=1.1)).road_mask[40, 11]


def test_current_road_loss_is_not_filled_from_history():
    from ruralav.carla_surface import CarlaSurfaceFilter
    filt = CarlaSurfaceFilter()
    image = np.zeros((120, 160, 3), np.uint8)
    start = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), road_mask=np.ones((60, 80), np.uint8))
    filt.update(image, start)
    lost = replace(start, frame_idx=2, t_s=.09, road_mask=np.zeros_like(start.road_mask))
    assert not filt.update(image, lost).road_mask.any()


def test_navigation_surface_paint_is_clipped_to_map_corridor_only():
    from types import SimpleNamespace as NS
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.carla_surface import CarlaSurfaceFilter
    image = np.zeros((80, 120, 3), np.uint8).view(_CarlaFrame)
    image.carla_path = NS(guidance=NS(polygon_px=np.array(
        [[30., 79.], [36., 10.], [84., 10.], [90., 79.]])))
    mask = np.ones((40, 60), np.uint8)
    road = RoadGeometry(status='ok', support_mask=np.ones_like(mask))
    result = FrameResult(1, 0., road, SteeringOutput(), road_mask=mask)

    shown = CarlaSurfaceFilter().update(image, result)

    assert shown.road_mask[20, 30] == 1
    assert shown.road_mask[20, 5] == 0 and shown.road_mask[20, 55] == 0
    assert shown.road.support_mask is road.support_mask
    assert shown.road_mask is not result.road_mask
    assert result.road_mask.all()


def test_navigation_surface_cutouts_remain_current_inside_map_corridor():
    from types import SimpleNamespace as NS
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.carla_surface import CarlaSurfaceFilter
    image = np.zeros((80, 120, 3), np.uint8).view(_CarlaFrame)
    image.carla_path = NS(guidance=NS(polygon_px=np.array(
        [[20., 79.], [24., 10.], [96., 10.], [100., 79.]])))
    mask = np.ones((40, 60), np.uint8)
    result = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), road_mask=mask,
                         obstacles=[Obstacle(1, 'car', 1., (50., 32., 70., 60.))])

    shown = CarlaSurfaceFilter().update(image, result)

    assert shown.road_mask[20, 29] == 0
    assert shown.road_mask[20, 20] == 1


def test_live_jpeg_route_packet_clips_only_the_display_mask():
    import struct
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.carla_path import decode_path
    from ruralav.carla_surface import CarlaSurfaceFilter
    points = np.array([[x, 0., -1.4] for x in range(2, 40)], dtype='>f4')
    packet = memoryview(struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 2.)
                        + points.tobytes())
    image = np.zeros((480, 640, 3), np.uint8).view(_CarlaFrame)
    image.carla_path = decode_path(packet, 640, 480)
    assert image.carla_path is not None
    mask = np.ones((240, 320), np.uint8)
    road = RoadGeometry(status='ok', support_mask=mask.copy())
    result = FrameResult(1, 0., road, SteeringOutput(), road_mask=mask)

    shown = CarlaSurfaceFilter().update(image, result)

    assert shown.road_mask[180, 5] == 0 and shown.road_mask[180, 160] == 1
    assert shown.road.support_mask.all() and result.road_mask.all()


def test_invalid_or_missing_navigation_surface_keeps_fresh_vision_mask():
    from types import SimpleNamespace as NS
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.carla_surface import CarlaSurfaceFilter
    image = np.zeros((80, 120, 3), np.uint8)
    mask = np.ones((40, 60), np.uint8)
    result = FrameResult(1, 0., RoadGeometry(status='ok'), SteeringOutput(), road_mask=mask)
    assert CarlaSurfaceFilter().update(image, result).road_mask.all()
    malformed = image.view(_CarlaFrame)
    malformed.carla_path = NS(guidance=NS(polygon_px=np.full((4, 2), np.nan)))
    assert CarlaSurfaceFilter().update(malformed, result).road_mask.all()
