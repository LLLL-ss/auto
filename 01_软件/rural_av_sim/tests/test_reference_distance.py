"""Manual reference adjustment must stay reversible and separate from geometry."""
import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

import ruralav.config as configuration
from ruralav.config import ConfigError, load_config
from ruralav.export import ObstacleCSV
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def case(scale=.55, method="hybrid", verified=False):
    cam = CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), 0., 1.5, True)
    cfg = load_config(overrides={"obstacles": {"distance": {
        "reference_scale": scale, "method": method, "height_fallback": False}}})
    ranger = ObstacleRanger(cfg, cam, {"verified": verified})
    u, v = cam.ground_to_image([7.8], [0.])
    ob = Obstacle(1, "person", .95, (float(u[0] - 20), float(v[0] - 80), float(u[0] + 20), float(v[0])))
    ranger.update([ob], 0.)
    return cfg, ranger, ob


@pytest.mark.parametrize("method", ["hybrid", "ground"])
def test_requested_reference_78_to_43_retains_unadjusted_value(method):
    _, ranger, ob = case(method=method)
    assert ob.distance_m == pytest.approx(4.29)
    assert ob.distance_text == "约 4.3 m" and "人工校正" in ob.distance_note
    assert ob.distance_unadjusted_m == pytest.approx(7.8) and ob.distance_scale == .55
    assert math.isfinite(ob.distance_m) and math.isnan(ob.x_m)
    assert ranger.cam.calibrated and ranger.cam.height_m == 1.5


def test_live_adjustment_can_restore_verified_original_without_compounding():
    _, ranger, ob = case(verified=True)
    assert ob.distance_estimated and ob.distance_status == "estimated"
    assert ranger.describe()["estimated"]
    ranger.set_reference_scale(1., [ob])
    raw_std, raw_bounds = ob.distance_std_m, (ob.distance_lower_m, ob.distance_upper_m)
    assert not ob.distance_estimated and ob.distance_status == "measured"
    for scale in (.55, .8, .55):
        ranger.set_reference_scale(scale, [ob])
        assert ob.distance_m == pytest.approx(7.8 * scale)
        assert ob.distance_std_m == pytest.approx(raw_std * scale)
        assert (ob.distance_lower_m, ob.distance_upper_m) == pytest.approx(np.array(raw_bounds) * scale)
        assert ob.distance_ground_m == pytest.approx(7.8)
        assert ob.distance_note.count("人工校正比例") == 1
    history = ranger.hist[ob.track_id][1].copy()
    ranger.update([ob], .0625)
    assert ob.distance_m == pytest.approx(4.29) and np.allclose(ranger.hist[ob.track_id][1], history)


def test_partial_reference_range_is_reversible_and_missing_depth_stays_unavailable():
    _, ranger, ob = case()
    ob.box = (1033., 358., 1280., 678.)
    ranger.update([ob], .0625)
    assert ob.distance_status != "partial"  # Class is person, not a vehicle.
    ob.cls = "car"
    ranger.update([ob], .125)
    assert ob.distance_status == "partial" and ob.distance_valid
    raw = ob.distance_unadjusted_m
    ranger.set_reference_scale(.2, [ob])
    assert ob.distance_status == "partial" and ob.distance_m == pytest.approx(raw * .2)
    ob.box = (500., 350., 800., 719.)
    ranger.update([ob], .1875)
    assert ob.distance_status == "near" and not ob.distance_valid


def test_csv_includes_adjusted_value_original_and_scale(tmp_path):
    _, _, ob = case()
    path = tmp_path / "obstacles.csv"
    writer = ObstacleCSV(path)
    writer.write(FrameResult(1, 0., RoadGeometry(), SteeringOutput(), [ob]))
    writer.close()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["distance_m"]) == pytest.approx(4.29)
    assert float(row["distance_unadjusted_m"]) == pytest.approx(7.8)
    assert float(row["distance_scale"]) == .55 and "人工校正" in row["distance_note"]


@pytest.mark.parametrize("value", [0, -1, .1, 2.01, float("nan"), float("inf"), "bad"])
def test_invalid_reference_proportions_are_rejected(value):
    with pytest.raises(ConfigError):
        case(value)


def test_saved_preference_is_loaded_for_all_modes_and_explicit_override_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(configuration, "PROJECT_ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    configuration.save_reference_scale(.8)
    assert load_config()["obstacles"]["distance"]["reference_scale"] == .8
    for mode in ("fast", "cpu"):
        path = configuration.DEFAULT_CONFIG.with_name(f"{mode}.yaml")
        assert load_config(path)["obstacles"]["distance"]["reference_scale"] == .8
    assert load_config(overrides={"obstacles": {"distance": {"reference_scale": 1.}}})["obstacles"]["distance"]["reference_scale"] == 1.


def test_gui_preference_saves_and_sends_live_update_without_reopening_video(monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui import main_window
    app = QApplication.instance() or QApplication([])
    win = main_window.MainWindow()
    sent, saved = [], []
    win.worker = SimpleNamespace(send=lambda *args: sent.append(args))
    monkeypatch.setattr(main_window.QInputDialog, "getDouble", lambda *args: (55., True))
    monkeypatch.setattr(main_window, "save_reference_scale", saved.append)
    win.choose_reference_scale()
    assert saved == [.55] and sent == [("reference_scale", .55)]
    assert win.cfg["obstacles"]["distance"]["reference_scale"] == .55
    win.worker = None
    win.close()
    app.processEvents()


def test_export_keeps_the_scale_at_start_when_gui_preference_changes():
    from ruralav.gui.export_dialog import ExportWorker
    cfg = load_config()
    worker = ExportWorker(cfg, "video.mp4", "out", 0., 1., False, {})
    initial = worker.args[0]["obstacles"]["distance"]["reference_scale"]
    cfg["obstacles"]["distance"]["reference_scale"] = 1.
    assert worker.args[0]["obstacles"]["distance"]["reference_scale"] == initial
