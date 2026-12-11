"""合成几何验证距离换算、质量标记和失效处理；不代表实测测距精度。"""
import csv
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.geometry.calibration import build_camera
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import GroundContactRanger as ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def camera(calibrated=False):
    return CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), 0.,
                       1.5 if calibrated else 1., calibrated)


def obstacle(cam, x=10., y=1.2, cls="person", track_id=3):
    u, v = cam.ground_to_image([x], [y])
    return Obstacle(track_id, cls, .9, (float(u[0] - 20), float(v[0] - 80), float(u[0] + 20), float(v[0])))


@pytest.mark.parametrize("cls", ["person", "car", "truck", "bicycle", "dog"])
def test_selfcal_distance_has_scale_and_estimate_label_without_calibrating_main_camera(cls):
    cam = camera()
    true_cam = camera(True)
    ob = obstacle(true_cam, cls=cls)
    ranger = ObstacleRanger(load_config(), cam, selfcal={"accepted_focal": True, "cam_height_m": 1.5})
    ranger.update([ob], 0.)
    assert ob.distance_m == pytest.approx(math.hypot(10., 1.2))
    assert ob.distance_forward_m == pytest.approx(10.)
    assert ob.distance_lateral_m == pytest.approx(1.2)
    assert ob.distance_source == "ground_selfcal" and ob.distance_estimated
    assert ob.distance_text == "约 10.1 m" and ob.distance_origin == "camera_ground"
    assert not cam.calibrated and cam.unit == "h" and cam.height_m == 1.
    assert math.isnan(ob.x_m) and math.isnan(ob.y_m)


def test_verified_homography_uses_vehicle_front_once():
    import cv2

    pin = camera(True)
    xs, ys = np.meshgrid([4., 8., 15., 25.], [-2., 0., 2.])
    u, v = pin.ground_to_image(xs.ravel(), ys.ravel())
    offset = 1.2
    h, _ = cv2.findHomography(np.c_[u, v], np.c_[xs.ravel() - offset, ys.ravel()])
    calib = {"image_size": [1280, 720], "verified": True,
             "extrinsics": {"camera_height_m": 1.5}, "ground_homography": h.tolist(),
             "vehicle": {"camera_to_front_m": offset}}
    cfg = load_config()
    cam = build_camera(cfg, 1280, 720, calib, None)
    ob = obstacle(pin)
    ObstacleRanger(cfg, cam, calib).update([ob], 0.)
    assert ob.distance_forward_m == pytest.approx(8.8, abs=1e-4)
    assert ob.distance_m == pytest.approx(math.hypot(8.8, 1.2), abs=1e-4)
    assert ob.distance_origin == "vehicle_front" and not ob.distance_estimated
    assert ob.distance_text == "8.9 m"


def test_unverified_calibration_is_still_marked_estimated():
    cam = camera(True)
    ob = obstacle(cam)
    ObstacleRanger(load_config(), cam, {"verified": False}).update([ob], 0.)
    assert ob.distance_valid and ob.distance_estimated and ob.distance_text.startswith("约 ")


def test_unknown_camera_does_not_assume_metric_height():
    cam = camera()
    ob = obstacle(cam)
    ObstacleRanger(load_config(), cam).update([ob], 0.)
    assert not ob.distance_valid and ob.distance_text == "距离未知"
    assert "缺少" in ob.distance_note


@pytest.mark.parametrize("box,reason", [
    ((500., 400., 560., 719.), "框底"),
    ((0., 400., 560., 500.), "侧边"),
    ((500., 100., 560., 230.), "地平线"),
    ((500., 400., 560., 405.), "过小"),
    ((500., 400., 490., 500.), "无效"),
    ((500., 400., math.nan, 500.), "无效"),
])
def test_invalid_contact_never_reuses_previous_distance(box, reason):
    cam = camera(True)
    ranger = ObstacleRanger(load_config(), cam)
    ob = obstacle(cam)
    ranger.update([ob], 0.)
    assert ob.distance_valid
    ob.box = box
    ranger.update([ob], .0625)
    assert not ob.distance_valid and reason in ob.distance_note
    assert ob.track_id not in ranger.hist


def test_hidden_contact_is_unknown_but_target_is_kept():
    cam = camera(True)
    far = obstacle(cam, x=15., y=0.)
    near = obstacle(cam, x=8., y=0., cls="car", track_id=4)
    near.box = (580., 200., 700., near.box[3])
    obs = [far, near]
    ObstacleRanger(load_config(), cam).update(obs, 0.)
    assert not far.distance_valid and "遮挡" in far.distance_note
    assert near.distance_valid and len(obs) == 2


def test_smoothing_reset_and_unobserved_gap():
    cam = camera(True)
    ranger = ObstacleRanger(load_config(), cam)
    ob = obstacle(cam, x=10., y=0.)
    ranger.update([ob], 0.)
    closer = obstacle(cam, x=8., y=0.)
    ranger.update([closer], .0625)
    assert 8. < closer.distance_m < 10.
    ranger.reset()
    ranger.update([closer], 1.)
    assert closer.distance_m == pytest.approx(8.)
    ranger.update([], 2.)
    assert ranger.hist == {}


def test_height_configuration_and_maximum_distance():
    cfg = load_config(overrides={"obstacles": {"distance": {"camera_height_m": 1.5, "max_m": 20.}}})
    ranger = ObstacleRanger(cfg, camera())
    near, far = obstacle(camera(True)), obstacle(camera(True), x=25., track_id=4)
    ranger.update([near], 0.)
    ranger.update([far], 0.)
    assert near.distance_valid and near.distance_source == "ground_height" and near.distance_estimated
    assert not far.distance_valid and "范围" in far.distance_note


@pytest.mark.parametrize("opts", [{"camera_height_m": float("nan")}, {"camera_height_m": -1.},
                                  {"max_m": .2}, {"smoothing_tau_s": -1.}])
def test_bad_distance_configuration_is_rejected(opts):
    cfg = load_config(overrides={"obstacles": {"distance": opts}})
    with pytest.raises(ConfigError):
        ObstacleRanger(cfg, camera())


def test_csv_preserves_estimate_and_unknown_without_filling_legacy_metric_fields(tmp_path):
    from ruralav.export import ObstacleCSV

    cfg, cam = load_config(), camera()
    good = obstacle(camera(True))
    bad = Obstacle(4, "car", .8, (600., 400., 800., 719.))
    ObstacleRanger(cfg, cam, selfcal={"accepted_focal": True, "cam_height_m": 1.5}).update([good, bad], 0.)
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), [good, bad])
    path = tmp_path / "obstacles.csv"
    writer = ObstacleCSV(path)
    writer.write(result)
    writer.close()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["distance_m"] == "10.07" and rows[0]["distance_estimated"] == "1"
    assert rows[0]["distance_source"] == "ground_selfcal" and rows[0]["x_m"] == ""
    assert rows[1]["distance_m"] == "" and rows[1]["distance_valid"] == "0"


def test_renderer_displays_estimated_distance_on_uncalibrated_video():
    from ruralav.viz.render import Renderer

    cfg, cam = load_config(), camera()
    ob = obstacle(camera(True))
    ObstacleRanger(cfg, cam, selfcal={"accepted_focal": True, "cam_height_m": 1.5}).update([ob], 0.)
    r = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), [ob])
    renderer = Renderer(cfg, cam)
    items = []
    renderer.tp.panel = lambda img, rect, lines, **kwargs: items.extend(lines)
    renderer._obstacles(np.zeros((720, 1280, 3), np.uint8), r)
    assert any("约 10.1 m" == line[2] for line in items)
    assert any("行人 #3" in line[2] for line in items)


def test_overlapping_targets_have_separate_distance_labels():
    from ruralav.viz.render import Renderer

    obs = [Obstacle(1, "car", .8, (990., 330., 1120., 420.), distance_m=50.),
           Obstacle(2, "person", .9, (1000., 333., 1040., 430.), distance_m=41.)]
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), obs)
    renderer = Renderer(load_config())
    rects = []
    renderer.tp.panel = lambda img, rect, lines, **kwargs: rects.append(rect)
    renderer._obstacles(np.zeros((720, 1280, 3), np.uint8), result)
    a, b = rects
    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
