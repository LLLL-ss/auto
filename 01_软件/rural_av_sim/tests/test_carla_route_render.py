"""CARLA navigation overlay, camera coordinates, compositing and source labels."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.types import FrameResult, Obstacle, RoadGeometry, RoadGuidanceOutput, SteeringOutput, VehicleTurn
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


def route(sign=1):
    # The projected centre deliberately differs from the midpoint of the edges on the bend.
    t = np.linspace(0., 1., 121)
    center = np.column_stack((320 + sign * 120 * t**2, 460 - 195 * t))
    left = center - np.column_stack((105 - 86 * t, np.zeros_like(t)))
    right = center + np.column_stack((105 - 60 * t, np.zeros_like(t)))
    guidance = RoadGuidanceOutput(source='carla_route', valid=True, reason='CARLA 地图导航',
                                  display_group='pavement', pavement_unverified=True,
                                  center_ground=np.column_stack((2 + 20*t, sign * 8*t**2)),
                                  polygon_px=np.vstack((left, right[::-1])), distance_m=21.3, width_m=2.)
    road = RoadGeometry(status='fail', center_px=None, display_center_px=center)
    wheel = VehicleTurn(source='carla_front_wheel', valid=True, confidence=1., angle_deg=0., direction='straight')
    return FrameResult(1, .2, road, SteeringOutput(), road_guidance=guidance, steering_wheel_turn=wheel)


def draw(result, *, corridor=False, centerline=False, aspect=None):
    source = np.full((480, 640, 3), 90, np.uint8)
    renderer = Renderer(load_config())
    labels = []
    renderer.tp.panel = lambda img, rect, lines, **kw: labels.extend(row[2] for row in lines)
    layers = dict.fromkeys(DEFAULT_LAYERS, False)
    layers.update(corridor=corridor, centerline=centerline)
    return renderer.draw(source, result, layers, view_aspect=aspect), ' '.join(labels)


@pytest.mark.parametrize('sign', (-1, 1))
def test_projected_dashes_follow_bends_independent_of_failed_visual_center_and_corridor_switch(sign):
    result = route(sign)
    blank, _ = draw(result)
    assert (blank == 90).all()
    dashed, text = draw(result, centerline=True)
    rows, cols = np.nonzero(np.any(dashed != blank, axis=2))
    assert len(rows) > 60 and np.count_nonzero(np.diff(np.unique(rows)) > 1) >= 3
    np.testing.assert_allclose(cols, 320 + sign * 120 * ((460 - rows) / 195)**2, atol=5)
    assert 'CARLA' in text and '路线' in text and '21.3 m' in text
    band, _ = draw(result, corridor=True)
    both, _ = draw(result, centerline=True, corridor=True)
    assert np.any(both != band)
    # No heavy transverse stroke across the near or far end of the route.
    assert np.max(np.abs(band[[265, 460], [320+sign*120, 320]].astype(int) - 90)) < 40
    assert np.max(band[348:351]) > 175


@pytest.mark.parametrize('aspect', (16 / 9, 1.))
def test_route_tracks_live_crop_and_stays_behind_foreground_objects_and_blades(aspect):
    result = route()
    result.obstacles = [Obstacle(7, 'car', .95, (300., 310., 452., 340.))]
    result.wiper_mask = np.zeros((480, 640), np.uint8)
    result.wiper_mask[370:390] = 1
    native, text = draw(result, corridor=True, centerline=True)
    assert (native[310:341, 300:453] == 90).all() and (native[370:390] == 90).all()
    assert '路面确认' not in text and '实测运动趋势' not in text
    live, _ = draw(result, corridor=True, centerline=True, aspect=aspect)
    crop = native[60:420] if aspect > 1 else native[:, 80:560]
    expected = cv2.resize(crop, (1280, round(1280 / aspect)))
    np.testing.assert_array_equal(live, expected)


def test_panel_identifies_map_preview_without_visual_confirmation_or_stale_metadata():
    from ruralav import pipeline  # noqa: F401  Load torch DLLs before Qt on Windows.
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.panel import InfoPanel

    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    result = route()
    packet = dict(result=result, proc_ms=1., fps=5., bev=QImage(8, 8, QImage.Format_RGB32))
    try:
        panel.update_result(packet)
        field = panel.vals['path']
        assert 'CARLA' in field.text() and '21.3 m' in field.text()
        assert '路线' in field.text() and '地图' in field.toolTip()
        assert '路面确认' not in field.text() and '道路观测置信度' not in field.toolTip()
        result.road_guidance.valid = False
        panel.update_result(packet)
        assert '21.3' not in field.text() and '暂不可用' in field.text()
        pixels, _ = draw(result, corridor=True, centerline=True)
        assert (pixels == 90).all()
        result.road_guidance = RoadGuidanceOutput(valid=True, source='visible_road_guidance', distance_m=8.)
        panel.update_result(packet)
        assert '路面确认走廊' in field.text() and 'CARLA' not in field.text()
    finally:
        panel.close()
        app.processEvents()


def test_route_preview_hides_current_projected_vehicle_even_between_analyses():
    import struct
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.carla_path import apply_path, decode_path
    from ruralav.carla_surface import CarlaSurfaceFilter
    from ruralav.carla_traffic import Projection, Traffic
    from ruralav.viz.render import _route_overlay

    image = np.full((480, 640, 3), 90, np.uint8).view(_CarlaFrame)
    points = np.array([(x, 0., -1.35) for x in range(2, 40)], dtype='>f4')
    comment = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 2.) + points.tobytes()
    image.carla_path = decode_path(comment, 640, 480)
    # The latest JPEG has an actor even when the slower detector has no result.
    actor = Projection((271, 232, 375, 316), 3.89, -.01, True, False)
    image.carla_traffic = Traffic(2872, 0., (actor,))
    empty = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), road_mask=np.ones((240, 320), np.uint8))
    projected = apply_path(image, empty)
    output = image.copy()
    layers = {'corridor': True, 'centerline': True}
    _route_overlay(output, projected, layers)
    assert np.all(output[232:317, 271:376] == 90)
    assert np.any(output[318:400, 290:350] != 90)
    surface = CarlaSurfaceFilter().update(image, empty)
    assert not surface.road_mask[116:159, 136:188].any()
    assert surface.road_mask[165, 160] and empty.road_mask.all()
    assert projected.obstacles is empty.obstacles and not empty.obstacles
    assert projected.advisory is empty.advisory and projected.steer is empty.steer

    image.carla_traffic = None
    cleared = image.copy()
    _route_overlay(cleared, apply_path(image, empty), layers)
    assert np.any(cleared[232:317, 271:376] != 90)
