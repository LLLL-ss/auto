"""The managed Qt mode selector must restart the matching CARLA client profile."""
from pathlib import Path

from ruralav import pipeline  # noqa: F401 Load PyTorch DLLs before Qt.
from ruralav import live
from ruralav.carla_session import CAMERA_URL, SESSION_ENV, MapSession
from test_live_mode_gui import FakePipe, app, fakes, until


def test_switching_route_to_camera_lane_sends_mode_and_reloads_lane_profile(
        app, fakes, tmp_path, monkeypatch):
    from ruralav.gui import main_window, worker as worker_module
    from ruralav.speed import SpeedSource

    class SpeedPipe(FakePipe):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            self.speed = SpeedSource(cfg)

    monkeypatch.setattr(worker_module, "Pipeline", SpeedPipe)
    monkeypatch.setenv(SESSION_ENV, str(tmp_path))
    session = MapSession(tmp_path)
    scene = dict(id="", map_name="Town10HD_Opt", maps=["Town10HD_Opt"],
                 local_lane=False, live_vision=False, ready=True, error="", vehicles=0, walkers=0)
    session.publish(**scene)
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    window = main_window.MainWindow(str(profile))
    monkeypatch.setattr(window.vehicle, "connect_link", lambda: None)
    window.resize(1152, 720)
    window.show()
    try:
        window._live_overrides.update(source=CAMERA_URL, record=False, pipelined=False)
        window._rebuild_live_options()
        window.open_video(live.live_path(CAMERA_URL))
        assert until(app, lambda: window.meta and not window._loading)
        bar = window.carla_maps
        assert bar.isVisible()
        assert window.cfg["vehicle"]["carla_navigation"] is True
        assert not window.cfg["vehicle"]["carla_local_lane"]
        center = window.layer_boxes["centerline"]
        assert center.text() == "中线识别" and center.isChecked()
        assert "相机" in center.toolTip() and "地图" not in center.toolTip()
        assert "视觉控制" in bar.mode.toolTip()
        assert "视觉控制" in window.windowTitle()

        bar.mode.setCurrentIndex(1)
        assert bar.apply.isEnabled()
        bar.apply.click()
        assert until(app, lambda: (tmp_path / "request.json").is_file())
        request = session.take_request()
        assert request["id"] and request["map_name"] == "Town10HD_Opt"
        assert request["local_lane"] is True
        assert request["live_vision"] is True
        assert window.worker is None

        session.publish(**dict(scene, id=request["id"], local_lane=True, live_vision=True))
        ready = until(app, lambda: window.worker is not None and window.meta and not window._loading)
        assert ready, {"loading": window._loading, "worker": window.worker,
                       "meta": window.meta, "status": window.statusBar().currentMessage()}
        assert window.cfg["vehicle"]["carla_navigation"] is False
        assert window.cfg["vehicle"]["carla_local_lane"] is True
        assert window._vision_preview is not None
        assert window._carla_preview is None
        assert window._live_preview.navigation is False
        assert not window.layer_boxes["centerline"].isChecked()
        assert window.layer_boxes["centerline"].text() == "中线识别"
        assert window.carla_maps.current == ("Town10HD_Opt", "vision")
    finally:
        window.close()
        assert until(app, lambda: window.worker is None and not window.isVisible())
