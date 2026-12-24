"""Local-lane CARLA camera preview stays independent of analysis cadence."""
from threading import Event

import numpy as np

from test_live_mode_gui import FakePipe, app, fakes, live, until, window, worker_module
from ruralav.carla_session import CAMERA_URL
from ruralav.speed import SpeedSource
from ruralav.types import (FrameResult, Obstacle, RoadGeometry, RoadGuidanceOutput,
                           SteeringOutput)
from ruralav.viz.render import DEFAULT_LAYERS


def test_local_lane_keeps_matching_exposure_while_analysis_waits(
        app, fakes, window, monkeypatch):
    entered, release = Event(), Event()

    class SlowPipe(FakePipe):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            self.speed = SpeedSource(cfg)

        def process(self, idx, *args):
            if idx == 1:
                entered.set()
                release.wait(5.)
            return super().process(idx, *args)

    monkeypatch.setattr(worker_module, 'Pipeline', SlowPipe)
    window.cfg['vehicle']['carla_navigation'] = False
    window.cfg['vehicle']['carla_local_lane'] = True
    window._live_overrides.update(source=CAMERA_URL, record=False, pipelined=False)
    window._rebuild_live_options()
    controls = []
    monkeypatch.setattr(window.vehicle, 'on_frame',
                        lambda result, live: controls.append((result.frame_idx, live)))
    window.open_video(live.live_path(CAMERA_URL))
    rendered = []
    try:
        assert until(app, lambda: window.meta and not window._loading)
        preview = window._carla_preview
        assert preview is not None and not preview.navigation
        assert window.worker.preview_active
        paint = preview.draw

        def record(frame, layers, aspect, fresh):
            rendered.append((int(frame[0, 0, 0]), fresh))
            return paint(frame, layers, aspect, fresh)

        monkeypatch.setattr(preview, 'draw', record)
        window._send('toggle')
        assert until(app, lambda: entered.is_set() and preview.current is not None)
        # All CARLA camera profiles use the same newest-camera preview while
        # inference is busy. The displayed capture may already be newer than
        # the last finished analysis frame.
        assert preview.current[0] == 1 and preview.analysis_only
        assert window.view._fit_image and window.view.findChild(object, "analysisInset") is None
        assert not rendered  # no camera-only redraw over the annotated image
        assert controls == [(1, False)]
        assert preview.timer.isActive()
    finally:
        release.set()
        if window.worker and window.worker.playing:
            window._send('pause')


def test_local_lane_preview_ignores_stale_road_obstacle_and_map_route_layers(window):
    from ruralav.gui.carla_preview import CarlaPreview

    preview = CarlaPreview(window, navigation=False)
    image = np.zeros((480, 640, 3), np.uint8)
    old_result = FrameResult(
        7, .7, RoadGeometry(visible_edge_px=np.array([[200., 450.], [180., 300.]])),
        SteeringOutput(), obstacles=[Obstacle(3, 'car', .95, (30., 250., 90., 350.))],
        road_mask=np.ones((240, 320), np.uint8),
        road_guidance=RoadGuidanceOutput(
            source='carla_route', valid=True, distance_m=20.,
            polygon_px=np.array([[250., 460.], [280., 280.], [360., 280.], [390., 460.]]),
        ),
    )
    preview.analysis = (1., old_result, 200., 3.8)
    layers = dict(DEFAULT_LAYERS, edges=True, centerline=True, corridor=True, obstacles=True)
    try:
        shown = preview.draw(image, layers, 4 / 3, fresh=False)
        assert shown.shape == (960, 1280, 3)
        assert not shown.any()
        assert not image.any()
    finally:
        preview.close()
