"""A spatial preview must never replace time-prediction or obstacle semantics."""
import csv
import json
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.export import FrameCSV, PredictionCSV
from ruralav.perception.obstacles import assign_zones
from ruralav.types import FrameResult, Obstacle, PredictionOutput, RoadGeometry, SteeringOutput
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


def preview_result():
    polygon = np.array([[300., 400.], [1000., 400.], [1100., 719.], [200., 719.]])
    pred = PredictionOutput(valid=True, source="constant_speed_yaw", horizon_s=3., speed_mps=1.4,
        confidence=.9, displacement_forward_m=4.2, displacement_left_m=.1,
        center_ground=np.array([[0., 0.], [4.2, .1]]), yaw_rate_std_deg_s=.05,
        corridor_preview_source="low_speed_curvature_preview", corridor_preview_reason="低速空间曲率预览，非3秒位移",
        corridor_preview_distance_m=8., corridor_preview_horizon_s=8./1.4,
        corridor_preview_ground=np.array([[0., 1.], [8., 1.], [8., -1.], [0., -1.]]),
        corridor_preview_px=polygon)
    return FrameResult(4814, 300.96, RoadGeometry(), SteeringOutput(), prediction=pred)


def test_spatial_preview_is_display_only_and_never_assigns_obstacle_corridor():
    result = preview_result()
    assert result.corridor_px is None
    assert result.displayed_corridor_px is result.prediction.corridor_preview_px
    assert result.displayed_corridor_source == "low_speed_curvature_preview"
    obstacle = Obstacle(1, "car", .9, (500., 500., 700., 700.))
    assign_zones([obstacle], result.corridor_px, 200., 720, .25, .55, parametric=True)
    assert not obstacle.in_corridor
    result.corridor_px = np.array([[100., 300.], [1100., 300.], [1100., 719.], [100., 719.]])
    assert result.displayed_corridor_px is result.corridor_px
    assert result.displayed_corridor_source == "constant_speed_yaw"
    result.corridor_px = None
    result.prediction.valid = False
    assert result.displayed_corridor_px is None


@pytest.mark.parametrize("writer_class", [FrameCSV, PredictionCSV])
def test_csv_keeps_three_second_displacement_separate_from_spatial_preview(tmp_path, writer_class):
    result = preview_result()
    path = tmp_path/(writer_class.__name__+".csv")
    writer = writer_class(path, 12) if writer_class is FrameCSV else writer_class(path)
    writer.write(result, {}) if writer_class is FrameCSV else writer.write(result)
    writer.close()
    row = next(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert None not in row
    assert float(row["prediction_horizon_s"]) == 3.
    assert float(row["prediction_forward_m"]) == 4.2
    assert row["prediction_polygon_px_json"] == ""
    assert row["corridor_display_source"] == "low_speed_curvature_preview"
    assert row["corridor_display_available"] == "1"
    assert float(row["corridor_preview_distance_m"]) == 8.
    assert float(row["corridor_preview_equivalent_horizon_s"]) > 3.
    assert json.loads(row["corridor_preview_polygon_px_json"]) == result.prediction.corridor_preview_px.tolist()
    assert float(row["prediction_yaw_rate_std_deg_s"]) == .05


def test_render_marks_spatial_preview_and_respects_foreground_and_wiper():
    result = preview_result()
    result.obstacles = [Obstacle(1, "car", .9, (500., 500., 650., 600.))]
    result.wiper_mask = np.zeros((720, 1280), np.uint8)
    result.wiper_mask[610:650] = 255
    image = np.full((720, 1280, 3), 100, np.uint8)
    renderer = Renderer(load_config())
    labels = []
    renderer.tp.panel = lambda image, rect, items, **kwargs: labels.extend(item[2] for item in items)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers["corridor"] = True
    output = renderer.draw(image, result, layers)
    assert any("低速曲率预览" in label and "非3秒位移" in label for label in labels)
    assert np.array_equal(output[550, 550], image[550, 550])
    assert np.array_equal(output[result.wiper_mask != 0], image[result.wiper_mask != 0])
    assert not np.array_equal(output[550, 800], image[550, 800])


@pytest.mark.parametrize("options", [
    {"low_speed": []}, {"low_speed": {"enabled": "yes"}},
    {"low_speed": {"min_speed_mps": True}}, {"low_speed": {"max_uncertainty_deg": math.nan}},
    {"low_speed": {"confirm_s": .5, "window_s": .1}}, {"low_speed": {"min_speed_mps": 2.}},
])
def test_invalid_low_speed_steering_configuration_is_rejected(options):
    with pytest.raises(ConfigError):
        load_config(overrides={"steering_wheel": {"corridor_control": options}})


@pytest.mark.parametrize("options", [
    [], {"enabled": "yes"}, {"max_distance_m": 100.}, {"max_equivalent_horizon_s": math.inf},
    {"min_speed_mps": 2., "max_speed_mps": 1.}, {"min_visible_height_ratio": True},
    {"max_yaw_std_deg_s": math.nan},
])
def test_invalid_low_speed_preview_configuration_is_rejected(options):
    with pytest.raises(ConfigError):
        load_config(overrides={"prediction": {"low_speed_preview": options}})
