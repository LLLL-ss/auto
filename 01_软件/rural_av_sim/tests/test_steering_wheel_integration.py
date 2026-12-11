"""Angle meaning and persisted settings must survive display/export boundaries."""
import csv
import json
import math

import pytest

from ruralav import config
from ruralav.export import FrameCSV, SteeringCSV
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VehicleTurn, turn_label


@pytest.mark.parametrize("key,value", [
    ("wheelbase_m", 0.), ("steering_ratio", math.nan), ("min_speed_mps", -.1),
    ("sensor_sign", 0), ("sensor_sign", True), ("sensor_csv", 123),
    ("parameters_estimated", "false"), ("sensor_time_offset_s", math.inf),
    ("filter_max_cutoff_hz", .2), ("sensor_max_age_s", -1.),
    ("aggregation_window_s", 0.), ("filter_derivative_tau_s", math.nan),
    ("sensor_video_stem", 123), ("max_abs_angle_deg", math.nan),
    ("model_speed_tau_s", 0.), ("model_max_speed_accel_mps2", -1.),
    ("model_speed_jump_mps", math.nan), ("model_speed_confirm_s", math.inf),
    ("filter_quality_floor", 0.), ("model_rate_limit_deg_s", True),
    ("model_acceleration_limit_deg_s2", -1.), ("model_startup_window_s", math.nan),
    ("model_startup_window_s", -.01)])
def test_invalid_wheel_configuration_is_rejected(key, value):
    with pytest.raises(config.ConfigError):
        config.load_config(overrides={"steering_wheel": {key: value}})


def test_vehicle_settings_persist_without_changing_calibration(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    settings = {"wheelbase_m": 2.8, "steering_ratio": 16., "parameters_estimated": False,
                "sensor_csv": None, "sensor_sign": -1, "sensor_time_offset_s": .15}
    config.save_steering_wheel_settings(settings)
    path = tmp_path / "configs/steering_wheel_adjustment.json"
    assert json.loads(path.read_text(encoding="utf-8")) == settings
    assert config.load_config()["steering_wheel"]["wheelbase_m"] == 2.8
    assert config.load_config(overrides={"steering_wheel": {"wheelbase_m": 2.9}})["steering_wheel"]["wheelbase_m"] == 2.9
    assert not (tmp_path / "calib").exists()


@pytest.mark.parametrize("source,kind,definition,label", [
    ("steering_wheel_corridor", "suggested", "predicted_corridor_steering_wheel_suggestion", "方向盘建议转角"),
    ("steering_wheel_kinematic", "estimated", "kinematic_estimated_steering_wheel_angle", "方向盘转角估计"),
    ("steering_wheel_sensor", "measured", "sensor_measured_steering_wheel_angle", "方向盘转角（传感器）")])
@pytest.mark.parametrize("valid", [True, False])
def test_current_wheel_angle_has_priority_and_unambiguous_csv(tmp_path, source, kind, definition, label, valid):
    road = VehicleTurn(valid=True, angle_deg=48., source="road_preview_heading")
    wheel = VehicleTurn(valid=valid, angle_deg=-123.456789 if valid else math.nan,
                        source=source, measurement_kind=kind if valid else "unavailable",
                        direction="right" if valid else "unknown", uncertainty_deg=12.,
                        wheelbase_m=2.7, steering_ratio=15., filtered_speed_mps=8.5,
                        filter_target_deg=-125., angle_rate_deg_s=-20., angle_acceleration_deg_s2=80.,
                        corridor_curvature_1pm=-.05, corridor_lookahead_m=8.,
                        corridor_target_x_m=7.8, corridor_target_y_m=-1.5)
    result = FrameResult(544, 34., RoadGeometry(), SteeringOutput(), road_turn=road,
                         steering_wheel_turn=wheel)
    assert result.vehicle_turn is wheel
    assert turn_label(result) == label
    for writer_class in (FrameCSV, SteeringCSV):
        path = tmp_path / f"{writer_class.__name__}.csv"
        writer = writer_class(path, 12) if writer_class is FrameCSV else writer_class(path)
        writer.write(result, {}) if writer_class is FrameCSV else writer.write(result)
        writer.close()
        row = next(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
        assert None not in row
        assert row["turn_angle_definition"] == definition
        assert row["turn_angle_source"] == source
        assert row["steering_wheel_valid"] == str(int(valid))
        assert row["steering_wheel_measurement_kind"] == (kind if valid else "unavailable")
        assert row["road_preview_angle_deg"] == "48.0"
        assert row["road_preview_valid"] == "1"
        assert row["vehicle_turn_angle_deg"] == row["steering_wheel_angle_deg"]
        if valid:
            assert float(row["steering_wheel_angle_deg"]) == pytest.approx(-123.456789, abs=1e-6)
            assert float(row["steering_wheel_filtered_speed_mps"]) == 8.5
            assert float(row["steering_wheel_filter_target_deg"]) == -125.
            assert float(row["steering_wheel_rate_deg_s"]) == -20.
            assert float(row["steering_wheel_acceleration_deg_s2"]) == 80.
            assert float(row["steering_corridor_curvature_1pm"]) == -.05
            assert float(row["steering_corridor_target_y_m"]) == -1.5
        else:
            assert row["vehicle_turn_angle_deg"] == ""
            assert row["steering_wheel_filtered_speed_mps"] == ""
            assert row["steering_wheel_rate_deg_s"] == ""
