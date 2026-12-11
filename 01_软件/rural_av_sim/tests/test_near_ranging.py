"""Independent geometric cases for cropped vehicles and coherent near surfaces."""
import csv
import math
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.export import ObstacleCSV
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def camera():
    return CameraModel(1280, 720, 2314.65, 2314.65, 640., 360., .0084, -.01188)


def ranger(cam=None):
    return ObstacleRanger(load_config(overrides={"obstacles": {"distance": {"reference_scale": 1.}}}), cam or camera(),
                          selfcal={"accepted_focal": True, "cam_height_m": 1.471})


@pytest.mark.parametrize("box", [(1033., 358., 1280., 678.), (0., 358., 247., 678.),
                                  (1033., 358., 1274., 678.)])
def test_large_side_clipped_vehicle_retains_current_visible_surface_distance(box):
    cam = camera()
    ob = Obstacle(4, "car", .92, box)
    r = ranger(cam)
    r.update([ob], 1., np.full((720, 1280), 10., np.float32))
    assert ob.distance_valid and ob.distance_status == "partial"
    assert 10. < ob.distance_m < 11. and ob.distance_text.endswith(" m")
    assert "（" not in ob.distance_text and ob.distance_target == "visible_surface"
    assert math.isfinite(ob.distance_depth_m) and math.isfinite(ob.distance_ground_m)
    assert math.isnan(ob.distance_height_m) and 4 in r.hist
    assert math.isnan(ob.x_m) and math.isnan(ob.y_m) and not cam.calibrated
    assert "不代表整车净空" in ob.distance_note


def test_clipped_vehicle_can_use_current_visible_contact_without_stale_surface_depth():
    r = ranger()
    visible = Obstacle(1, "car", .95, (700., 300., 1000., 650.))
    r.update([visible], 0., np.full((720, 1280), 11., np.float32))
    assert visible.distance_valid and 1 in r.hist
    cropped = replace(visible, box=(1040., 358., 1280., 678.))
    r.update([cropped], .0625)
    assert cropped.distance_valid and cropped.distance_status == "partial"
    assert cropped.distance_source == "ground_selfcal" and math.isnan(cropped.distance_depth_m)
    current = cropped.distance_m
    r.reset()
    r.update([cropped], 5.)
    assert cropped.distance_m == pytest.approx(current)
    cropped.box = (1040., 358., 1280., 719.)
    r.update([cropped], 5.0625)
    assert not cropped.distance_valid and 1 not in r.hist


def test_small_far_side_clipped_vehicle_is_not_claimed_to_be_near():
    ob = Obstacle(1, "car", .9, (1220., 360., 1280., 420.))
    ranger().update([ob], 0., np.full((720, 1280), 40., np.float32))
    assert ob.distance_status != "partial" and ob.distance_valid


def test_depth_selects_supported_near_body_without_averaging_different_points():
    cam = CameraModel(1280, 720, 900., 900., 640., 360., 0., 0., 1.5, True)
    ob = Obstacle(1, "car", .95, (500., 250., 950., 650.))
    depth = np.full((720, 1280), 10., np.float32)
    depth[390:600, 800:925] = 5.
    depth[450:452, 640:642] = .1  # Isolated noise must not become a near surface.
    ranger(cam).update([ob], 0., depth)
    assert ob.distance_valid and ob.distance_target == "visible_surface"
    assert 5. < ob.distance_m < 5.5 and ob.distance_source == "metric3d"
    assert "近侧可见车身" in ob.distance_note and "（" not in ob.distance_text
    assert ob.distance_ground_m < 4.9  # Not averaged with the 5 m body surface.


def test_depth_does_not_select_a_tiny_near_tile_or_occluding_object():
    cam = CameraModel(1280, 720, 900., 900., 640., 360., 0., 0., 1.5, True)
    ob = Obstacle(1, "car", .95, (500., 250., 950., 650.))
    depth = np.full((720, 1280), 10., np.float32)
    depth[410:430, 600:620] = 1.
    front = Obstacle(2, "person", .95, (790., 350., 945., 690.))
    depth[350:690, 790:945] = 3.
    estimate = ranger(cam)._depth(ob, [ob, front], cam, depth)
    assert estimate is not None and 10. < estimate.distance < 11.


def test_narrow_visible_vehicle_strip_uses_its_own_depth_instead_of_foreground():
    cam = CameraModel(1280, 720, 900., 900., 640., 360., 0., 0., 1.5, True)
    ob = Obstacle(1, "car", .95, (500., 250., 950., 650.))
    front = Obstacle(2, "car", .95, (570., 200., 1000., 690.))
    depth = np.full((720, 1280), 10., np.float32)
    depth[200:690, 570:1000] = 3.
    ranger(cam).update([ob, front], 0., depth)
    assert ob.distance_valid and ob.distance_source == "metric3d"
    assert 10. < ob.distance_m < 10.5 and ob.distance_target == "visible_surface"
    assert math.isnan(ob.distance_ground_m) and ob.distance_confidence < .45
    assert "局部遮挡" in ob.distance_note


def test_switch_to_near_surface_does_not_smooth_from_another_observation_point():
    r = ranger()
    small = Obstacle(1, "car", .95, (500., 200., 600., 300.))
    r.update([small], 0., np.full((720, 1280), 30., np.float32))
    assert small.distance_source == "metric3d" and small.distance_target == "ground_contact"
    near = Obstacle(1, "car", .95, (500., 250., 950., 650.))
    depth = np.full((720, 1280), 5., np.float32)
    expected = r._depth(near, [near], r.cam, depth)
    r.update([near], .0625, depth)
    assert near.distance_valid and near.distance_target == "visible_surface"
    assert near.distance_m == pytest.approx(expected.distance)


def test_bottom_cropped_vehicle_uses_surface_depth_when_contact_is_unobservable():
    ob = Obstacle(1, "car", .9, (1030., 350., 1280., 719.))
    ranger().update([ob], 0., np.full((720, 1280), 10., np.float32))
    assert ob.distance_status == "partial" and ob.distance_valid
    assert ob.distance_target == "visible_surface" and ob.distance_source == "metric3d"
    assert 10. < ob.distance_m < 11. and math.isnan(ob.distance_ground_m)


@pytest.mark.parametrize("depth_value", [0., -1., np.nan, np.inf])
def test_bottom_cropped_object_without_valid_current_depth_clears_previous_range(depth_value):
    ob = Obstacle(1, "car", .9, (1030., 350., 1280., 719.))
    r = ranger()
    r.update([ob], 0., np.full((720, 1280), 6., np.float32))
    assert ob.distance_valid
    r.update([ob], .0625, np.full((720, 1280), depth_value, np.float32))
    assert not ob.distance_valid and ob.distance_status == "near"
    assert math.isnan(ob.distance_unadjusted_m) and 1 not in r.hist


@pytest.mark.parametrize("cls", ["person", "bicycle", "car"])
def test_bottom_cropped_classes_keep_observed_near_distance_below_old_cutoff(cls):
    cam = CameraModel(1280, 720, 900., 900., 640., 360., 0., 0., 1.5, True)
    ob = Obstacle(1, cls, .95, (500., 250., 780., 720.))
    ranger(cam).update([ob], 0., np.full((720, 1280), .2, np.float32))
    assert ob.distance_valid and ob.distance_m == pytest.approx(.2, abs=.003)
    assert ob.distance_text == "约 0.2 m" and "近距参考" in ob.distance_note


def test_partial_status_and_surface_definition_survive_csv(tmp_path):
    ob = Obstacle(1, "car", .9, (1033., 358., 1280., 678.))
    ranger().update([ob], 0., np.full((720, 1280), 10., np.float32))
    path = tmp_path / "obstacles.csv"
    writer = ObstacleCSV(path)
    writer.write(FrameResult(1, 0., RoadGeometry(), SteeringOutput(), [ob]))
    writer.close()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["distance_status"] == "partial" and float(row["distance_m"]) == pytest.approx(ob.distance_m, abs=.005)
    assert row["distance_target"] == "visible_surface" and row["distance_depth_m"]


def test_near_warning_remains_visible_with_more_than_four_numeric_targets():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.panel import InfoPanel

    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    targets = [Obstacle(i, "car", .9, (500., 400., 600., 500.), distance_m=10. + i)
               for i in range(6)]
    cropped = Obstacle(99, "car", .9, (1033., 358., 1280., 678.))
    ranger().update([cropped], 0.)
    result = FrameResult(1, 0., RoadGeometry(), SteeringOutput(), targets + [cropped])
    panel.update_result({"result": result, "proc_ms": 90., "fps": 8.,
                         "bev": QImage(100, 100, QImage.Format_RGB32)})
    assert "#99" in panel.vals["distances"].text().splitlines()[0]
    assert cropped.distance_text in panel.vals["distances"].text()
    assert "（" not in panel.vals["distances"].text()
    assert "不代表整车净空" in panel.vals["distances"].toolTip()
    panel.close()
    app.processEvents()


@pytest.mark.parametrize("option", [{"edge_margin_ratio": -.1}, {"edge_margin_ratio": .5},
                                   {"min_height_ratio": 0}, {"bottom_ratio": 2}])
def test_invalid_near_configuration_is_rejected(option):
    cfg = load_config(overrides={"obstacles": {"distance": {"near_vehicle": option}}})
    with pytest.raises(ConfigError):
        ObstacleRanger(cfg, camera())
