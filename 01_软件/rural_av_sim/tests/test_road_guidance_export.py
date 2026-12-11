"""Road guidance stays distinct from the timed prediction on every surface."""
import csv
from dataclasses import replace
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

# Load torch DLLs before the Qt import on Windows.
from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV
from ruralav.config import load_config
from ruralav.types import (FrameResult, PredictionOutput, RoadGeometry,
                           RoadGuidanceOutput, SteeringOutput, VehicleTurn)
from ruralav.viz.render import DEFAULT_LAYERS, Renderer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication
from ruralav.gui.panel import InfoPanel


def guided_result():
    pixels = np.array([[300., 400.], [1000., 400.], [1100., 719.], [200., 719.]])
    guidance = RoadGuidanceOutput(
        valid=True, confidence=.9, speed_mps=1.4, reason="当前可见道路连续支持",
        center_ground=np.array([[6., .2], [12., 1.]]),
        polygon_ground=np.array([[6., 1.2], [12., 2.], [12., 0.], [6., -.8]]),
        polygon_px=pixels, target_x_m=12., target_y_m=1., lookahead_m=12.041595,
        distance_m=6.1, width_m=2.3)
    prediction = PredictionOutput(
        valid=True, source="constant_speed_yaw", horizon_s=3., speed_mps=1.4,
        confidence=.9, displacement_forward_m=4.2, displacement_left_m=-.1,
        center_ground=np.array([[0., 0.], [4.2, -.1]]),
        reason="当前运动外推", heading_change_deg=-1.)
    turn = VehicleTurn(
        valid=True, source="steering_wheel_corridor", corridor_source=guidance.source,
        measurement_kind="suggested", angle_deg=32.5, direction="left", confidence=.9,
        speed_mps=1.4, status="low_speed_tracking", wheelbase_m=2.7, steering_ratio=15.,
        corridor_target_x_m=12., corridor_target_y_m=1., corridor_lookahead_m=12.041595)
    return FrameResult(4789, 299.4, RoadGeometry(), SteeringOutput(),
                       prediction=prediction, road_guidance=guidance, steering_wheel_turn=turn)


@pytest.mark.parametrize("writer_class", [FrameCSV, PredictionCSV, SteeringCSV])
def test_csv_exports_independent_guidance_and_shared_target(tmp_path, writer_class):
    result = guided_result()
    path = tmp_path / (writer_class.__name__ + ".csv")
    writer = writer_class(path, 12) if writer_class is FrameCSV else writer_class(path)
    writer.write(result, {}) if writer_class is FrameCSV else writer.write(result)
    writer.close()
    with path.open(encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    assert None not in row
    assert row["road_guidance_valid"] == row["road_guidance_enabled"] == "1"
    assert row["road_guidance_source"] == "visible_road_guidance"
    assert row["road_guidance_reason"] == result.road_guidance.reason
    assert float(row["road_guidance_target_x_m"]) == 12.
    assert float(row["road_guidance_target_y_m"]) == 1.
    assert float(row["road_guidance_distance_m"]) == 6.1
    assert float(row["road_guidance_width_m"]) == 2.3
    assert row["road_guidance_partially_visible"] == "0"
    assert row["road_guidance_near_connected"] == "0"
    assert json.loads(row["road_guidance_polygon_px_json"]) == result.road_guidance.polygon_px.tolist()
    assert json.loads(row["road_guidance_center_ground_m_json"]) == result.road_guidance.center_ground.tolist()
    if writer_class is not SteeringCSV:
        assert row["corridor_display_source"] == "visible_road_guidance"
        assert row["corridor_display_available"] == "1"
        assert float(row["prediction_horizon_s"]) == 3.
        assert float(row["prediction_forward_m"]) == 4.2
        assert float(row["prediction_left_m"]) == -.1
        assert row["prediction_polygon_px_json"] == ""
    if writer_class is not PredictionCSV:
        assert row["steering_corridor_source"] == row["road_guidance_source"]
        assert row["steering_corridor_target_x_m"] == row["road_guidance_target_x_m"]
        assert row["steering_corridor_target_y_m"] == row["road_guidance_target_y_m"]
        assert float(row["steering_wheel_angle_deg"]) == 32.5


def test_rejected_guidance_does_not_draw_a_legacy_motion_band():
    result = guided_result()
    result.corridor_px = result.road_guidance.polygon_px.copy()
    result.road_guidance = replace(result.road_guidance, valid=False, polygon_px=None)
    assert result.displayed_corridor_px is None
    assert result.displayed_corridor_source == "unavailable"


@pytest.mark.parametrize("partial,connected", [(True, False), (False, True)])
def test_partial_view_and_junction_connection_are_explicit_in_panel_and_csv(tmp_path, partial, connected):
    app = QApplication.instance() or QApplication([])
    result = guided_result()
    result.road_guidance = replace(result.road_guidance, partially_visible=partial, near_connected=connected)
    panel = InfoPanel()
    image = QImage(200, 200, QImage.Format_RGB32)
    image.fill(0)
    try:
        panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        assert ("部分可见" in panel.vals["path"].text()) == partial
        assert ("路口近段连接" in panel.vals["path"].text()) == connected
        path = tmp_path / "preview.csv"
        writer = PredictionCSV(path)
        writer.write(result)
        writer.close()
        with path.open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        assert row["road_guidance_partially_visible"] == str(int(partial))
        assert row["road_guidance_near_connected"] == str(int(connected))
    finally:
        panel.close()
        app.processEvents()


def test_renderer_labels_road_guidance_even_when_time_prediction_is_unavailable():
    result = guided_result()
    result.prediction = PredictionOutput(reason="光流缺失")
    renderer = Renderer(load_config())
    labels = []
    renderer.tp.panel = lambda image, rect, items, **kwargs: labels.extend(item[2] for item in items)
    image = np.full((720, 1280, 3), 100, np.uint8)
    layers = {key: False for key in DEFAULT_LAYERS}
    layers["corridor"] = layers["hud"] = True
    rendered = renderer.draw(image, result, layers)
    assert any("路面确认走廊 6.1 m" in label and "非3秒位移" in label for label in labels)
    assert any("低速道路确认" in label for label in labels)
    assert not np.array_equal(rendered[550, 800], image[550, 800])


@pytest.mark.parametrize("prediction_valid", [False, True])
def test_panel_uses_road_guidance_reason_and_keeps_time_displacement_independent(prediction_valid):
    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    result = guided_result()
    result.prediction.valid = prediction_valid
    image = QImage(200, 200, QImage.Format_RGB32)
    image.fill(0)
    try:
        panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        assert panel.vals["turn"].text() == "+32.50°"
        assert "低速道路确认" in panel.vals["status"].text()
        assert "路面确认走廊 6.1 m" in panel.vals["path"].text()
        assert "非3秒位移" in panel.vals["path"].text()
        assert panel.vals["reason"].text() == result.road_guidance.reason
        assert "不是方向盘实测" in panel.vals["turn"].toolTip()
        assert "本帧可见道路引导" in panel.vals["turn"].toolTip()
        if prediction_valid:
            assert "4.20 m" in panel.vals["displacement"].text()
            assert "6.10 m" not in panel.vals["displacement"].text()
        else:
            assert panel.vals["displacement"].text() == "—"
    finally:
        panel.close()
    assert app is not None


@pytest.mark.parametrize("writer_class", [FrameCSV, PredictionCSV, SteeringCSV])
def test_wiper_guidance_exports_its_source_age_and_smoothing(tmp_path, writer_class):
    result = guided_result()
    result.road_guidance = replace(result.road_guidance, source="wiper_road_guidance",
                                   observation_age_s=.125, temporally_smoothed=True)
    result.steering_wheel_turn = replace(result.steering_wheel_turn, corridor_source="wiper_road_guidance")
    path = tmp_path / (writer_class.__name__ + "_wiper.csv")
    writer = writer_class(path, 12) if writer_class is FrameCSV else writer_class(path)
    writer.write(result, {}) if writer_class is FrameCSV else writer.write(result)
    writer.close()
    with path.open(encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    assert None not in row
    assert row["road_guidance_source"] == "wiper_road_guidance"
    assert float(row["road_guidance_observation_age_s"]) == .125
    assert row["road_guidance_temporally_smoothed"] == "1"
    assert result.vehicle_turn.definition == "wiper_transported_road_steering_wheel_suggestion"


def test_wiper_guidance_has_explicit_ui_labels_and_keeps_the_blade_visible():
    app = QApplication.instance() or QApplication([])
    result = guided_result()
    result.road_guidance = replace(result.road_guidance, source="wiper_road_guidance",
        confidence=.5, observation_age_s=.125, reason="雨刷短时道路跟踪，非新道路观测")
    result.steering_wheel_turn = replace(result.steering_wheel_turn, corridor_source="wiper_road_guidance",
                                       status="occlusion_guarded")
    result.wiper_mask = np.zeros((720, 1280), np.uint8)
    result.wiper_mask[500:510] = 1
    renderer = Renderer(load_config())
    labels = []
    renderer.tp.panel = lambda image, rect, items, **kwargs: labels.extend(item[2] for item in items)
    original = np.full((720, 1280, 3), 100, np.uint8)
    rendered = renderer.draw(original, result)
    assert any("雨刷短时道路推算" in label for label in labels)
    assert np.array_equal(rendered[505, 800], original[505, 800])
    panel = InfoPanel()
    image = QImage(200, 200, QImage.Format_RGB32)
    image.fill(0)
    try:
        panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        assert "雨刷短时道路推算" in panel.vals["path"].text()
        assert "0.125" in panel.vals["path"].toolTip()
        assert "非当帧完整道路观测" in panel.vals["turn"].toolTip()
    finally:
        panel.close()
    assert app is not None
