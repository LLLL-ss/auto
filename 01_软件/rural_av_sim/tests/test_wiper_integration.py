"""Occlusion must not become a road measurement, distance or synthetic object."""
import csv
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.perception.occlusion_support import OcclusionSupport, mark_obstacles, filter_blade_detections
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.obstacles import assign_zones
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.export import FrameCSV, SteeringCSV, PredictionCSV, ObstacleCSV
from ruralav.viz.render import Renderer, DEFAULT_LAYERS
from test_centerline import W, H, WW, WH, camera, road_prob


def test_road_prior_requires_measured_time_aligned_motion_and_expires():
    support = OcclusionSupport(load_config())
    old = np.zeros((180, 320), np.float32)
    old[:, 100:220] = .9
    mask = np.zeros((360, 640), np.uint8)
    mask[160:200] = 255
    support.commit(old, 1., False)
    for transform, t, dt in [(None, 1.0625, .0625), (np.eye(3), 1.0625, .125),
                              (np.eye(3), 1.5, .5)]:
        assert not support.prior(old.shape, mask, transform, t, dt).any()
    prior = support.prior(old.shape, mask, np.eye(3), 1.0625, .0625)
    assert np.allclose(prior[80:100, 100:220], .9)
    protected = support.protect(np.zeros_like(old), mask, prior)
    assert protected[90, 150] == pytest.approx(.9)
    assert support.exclude(protected, mask)[90, 150] == 0.
    support.commit(np.ones_like(old), 1.0625, True)
    assert support.timestamp == 1.  # Inference cannot extend the observation deadline.


def test_wiper_rows_do_not_train_road_width_or_supply_current_midpoints():
    cfg, cam = load_config(), camera()
    probability = road_prob(cam, 0., 0., 0.)
    hidden = np.zeros((H, W), np.uint8)
    hidden[int(.60*H):int(.70*H)] = 255
    ex = RoadExtractor(cfg, W, H, WW, WH)
    scan = ex.extract(probability, cam.horizon_v(), occlusion_mask=hidden)
    assert scan.ok
    selected = (scan.rows_v >= .60*H) & (scan.rows_v < .70*H)
    assert selected.any()
    assert not scan.weight[selected].any()
    assert not scan.left_ok[selected].any() and not scan.right_ok[selected].any()
    clear = ex.extract(probability, cam.horizon_v())
    assert clear.weight[selected].max() > 0  # No stale mask in the next clear frame.


def test_mask_overlap_does_not_delete_a_small_real_pedestrian():
    mask = np.zeros((100, 200), np.uint8)
    mask[40:60] = 255
    # Blade-like false bus, fully occluded small person, partially visible car.
    rows = np.array([[0., 41., 200., 59., .9, 5.], [80., 42., 90., 58., .9, 0.],
                     [30., 30., 70., 70., .9, 2.]], np.float32)
    filtered = filter_blade_detections(rows, mask)
    assert np.array_equal(filtered, rows[1:])


def test_wiper_contact_does_not_supply_calibrated_coordinates_range_or_ttc():
    cam = camera()
    cam.calibrated = True
    cfg = load_config(overrides={"obstacles": {"distance": {"method": "ground"}}})
    mask = np.zeros((H, W), np.uint8)
    mask[490:515] = 255
    ob = Obstacle(1, "person", .9, (600., 400., 650., 510.), ttc_s=.5, x_m=1., y_m=0.)
    mark_obstacles([ob], mask)
    assert ob.wiper_contact_occluded and math.isinf(ob.ttc_s)
    assign_zones([ob], None, cam.horizon_v(), H, .3, .55, cam)
    assert math.isnan(ob.x_m) and math.isnan(ob.y_m)
    ranger = ObstacleRanger(cfg, cam)
    ranger.update([ob], 1.)
    assert not ob.distance_valid and "雨刷" in ob.distance_note


def test_occluded_foreground_pixels_are_not_painted_as_a_predicted_road():
    image = np.full((H, W, 3), 100, np.uint8)
    hidden = np.zeros((H, W), np.uint8)
    hidden[int(.55*H):int(.65*H)] = 255
    image[hidden > 0] = 8
    polygon = np.array([[W*.2, H*.9], [W*.4, H*.4], [W*.6, H*.4], [W*.8, H*.9]])
    result = FrameResult(1, 1., RoadGeometry(), SteeringOutput(),
                         road_mask=np.ones((WH, WW), np.uint8), corridor_px=polygon,
                         wiper_mask=hidden, wiper_active=True)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers.update(mask=True, corridor=True)
    rendered = Renderer(load_config()).draw(image, result, layers)
    # Existing HUD fallback is outside the checked band.
    assert np.array_equal(rendered[hidden > 0], image[hidden > 0])
    assert not np.array_equal(rendered[int(.75*H), W//2], image[int(.75*H), W//2])


def test_csv_preserves_current_wiper_diagnostics_without_column_mismatch(tmp_path):
    result = FrameResult(2512, 157., RoadGeometry(), SteeringOutput(),
                         wiper_active=True, wiper_coverage=.2, wiper_confidence=.9, wiper_note="雨刷遮挡")
    result.timing_ms["wiper_inferred_road_fraction"] = .05
    result.obstacles = [Obstacle(1, "car", .9, (0, 0, 10, 10),
                                 wiper_overlap=.3, wiper_contact_occluded=True)]
    for cls in (FrameCSV, SteeringCSV, PredictionCSV, ObstacleCSV):
        path = tmp_path/(cls.__name__+".csv")
        writer = cls(path, 12) if cls is FrameCSV else cls(path)
        writer.write(result, {}) if cls is FrameCSV else writer.write(result)
        writer.close()
        row = next(csv.DictReader(path.open(encoding="utf-8-sig")))
        assert None not in row
        if cls is ObstacleCSV:
            assert float(row["wiper_overlap"]) == .3 and row["wiper_contact_occluded"] == "1"
        else:
            assert row["wiper_active"] == "1"
            assert float(row["wiper_inferred_road_fraction"]) == .05


@pytest.mark.parametrize("options", [{"enabled": "yes"}, {"work_width": -10},
    {"max_gap_s": math.nan}, {"min_span_ratio": 2.}, {"road_prior_max_age_s": 10.}])
def test_invalid_wiper_configuration_is_rejected(options):
    with pytest.raises(ConfigError):
        load_config(overrides={"wiper": options})
