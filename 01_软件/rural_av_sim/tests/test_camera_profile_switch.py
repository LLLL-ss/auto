"""A simulator session must not change the next physical camera's calibration or speed."""
import pytest

from ruralav import config, live, pipeline  # noqa: F401  Load PyTorch before Qt on Windows.
from ruralav.carla_session import CAMERA_URL
from ruralav.gui import main_window
from test_live_mode_gui import FakeCamera, app, fakes, until, window
from test_shared_entry_decisions import CAMERA, LANE, ROUTE, SIM_REPLY, VISION, opened


def _choose_source(win, source, monkeypatch):
    def accept(dialog):
        dialog.source.setCurrentText(str(source))
        dialog.name.setText("test_camera")
        dialog.speed.setValue(7.)
        dialog.record.setChecked(False)
        return main_window.QDialog.Accepted

    monkeypatch.setattr(main_window.LiveDialog, "exec_", accept)
    win.choose_live()


@pytest.mark.parametrize("profile,source", [(VISION, CAMERA_URL), (LANE, CAMERA_URL), (ROUTE, CAMERA_URL),
                                            (CAMERA, CAMERA_URL), (None, "http://localhost:18080/video")])
def test_reopening_simulation_never_replaces_saved_camera_settings(profile, source, app, opened, monkeypatch):
    config.save_live_settings(dict(source=0, name="", speed_kmh=4., record=False))
    before = config.load_config(CAMERA)["live"]
    win, _ = opened(live.live_path(source), profile)
    old = win.worker
    _choose_source(win, source, monkeypatch)
    assert until(app, lambda: win.worker is not old and win.meta and not win._loading)
    assert win.worker.path == live.live_path(source)
    assert config.load_config(CAMERA)["live"] == before


def test_physical_camera_dialog_still_saves_the_selected_camera_settings(app, opened, monkeypatch):
    win, _ = opened("live:0", CAMERA)
    _choose_source(win, 1, monkeypatch)
    assert until(app, lambda: win.meta and not win._loading and win.worker.path == "live:1")
    saved = config.load_config(CAMERA)["live"]
    assert (saved["source"], saved["name"], saved["speed_kmh"], saved["record"]) == (1, "test_camera", 7., False)


def test_same_camera_config_reload_during_startup_uses_the_new_profile(app, window, monkeypatch):
    window._live_overrides.update(record=False, speed_kmh=11.)
    window._rebuild_live_options()
    window.open_video("live:0")
    window._start_pending_video()  # start the worker without handling queued Qt events yet
    old = window.worker
    assert old and window.meta is None
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *args: (str(CAMERA), ""))
    window.choose_config()
    assert until(app, lambda: window.meta and not window._loading and window.worker is not old, 3.)
    assert window.worker.path == "live:0" and window.worker.cfg["vehicle"]["live_camera"]
    assert window.worker.live_options["speed_kmh"] == 11.


@pytest.mark.parametrize("old_profile,new_profile", [(CAMERA, VISION), (ROUTE, CAMERA)])
def test_switching_camera_type_disarms_and_drops_old_stream_and_options(
        old_profile, new_profile, app, opened, monkeypatch):
    config.save_live_settings(dict(source=0, name="physical", speed_kmh=4., record=False))
    old_source = 0 if old_profile == CAMERA else CAMERA_URL
    win, link = opened(live.live_path(old_source), old_profile)
    win._live_overrides.update(source=old_source, name="old_session")
    win._rebuild_live_options()
    if old_profile == ROUTE:
        link._consume_reply(SIM_REPLY.replace("FRAME=81", "FRAME=82"), visible=False)
    win.vehicle.auto_button.click()
    win._send("play")
    assert link.snapshot()["engaged"] and until(app, lambda: link.target.mode == "cruise")
    old = win.worker
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *args: (str(new_profile), ""))
    win.choose_config()
    assert not link.snapshot()["engaged"] and link.target.mode == "hold"
    assert not win.vehicle.auto_button.isEnabled()
    expected = config.load_config(new_profile)["live"]
    assert win._live_options["name"] == expected["name"]
    assert win._live_options["speed_kmh"] == expected["speed_kmh"]
    assert win._live_options["source"] == (0 if new_profile == CAMERA else CAMERA_URL)
    old.frame_ready.emit({})  # a previously queued frame must never reach the new profile
    assert until(app, lambda: win.worker is None and not win._loading)
    assert win.meta is None and FakeCamera.opened == [old_source]
    assert not win.vehicle.auto_button.isEnabled()
