"""A matching display angle alone does not establish matching steering requests."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav import config, pipeline
from ruralav.types import (Advisory, FrameResult, RoadGeometry, RoadGuidanceOutput, SteeringOutput,
                           TrafficSignal, VehicleTurn)
from ruralav.vehicle.mapping import steer_basis, steer_units
from tools import benchmark_pipeline, compare_camera_profiles
from tools.build_ascend_kit import FILES


def _sample(turn, **guidance):
    return FrameResult(0, 0., RoadGeometry(), SteeringOutput(), steering_wheel_turn=turn,
                       signal=TrafficSignal(state="green"), advisory=Advisory("CRUISE"),
                       road_guidance=RoadGuidanceOutput(valid=True, **guidance),
                       timing_ms={"refinement_attempted": False})


@pytest.mark.parametrize("angle_mode,expected", [("filtered", [18., -12., None]), ("shown", [0., None, None])])
def test_profile_reports_the_vehicle_angle_even_during_a_display_changeover(monkeypatch, angle_mode, expected):
    cfg = config.load_config("configs/vehicle_ascend.yaml")
    cfg["vehicle"]["steering"].update(angle=angle_mode, accept=["suggested"], units_per_front_wheel_deg=1., invert=False)
    turn = VehicleTurn(valid=True, angle_deg=0., filter_target_deg=18., measurement_kind="suggested", steering_ratio=12.)
    samples = [_sample(turn, restart_path_verified=True),
               _sample(replace(turn, valid=False, vehicle_target_deg=-12.), restart_path_blocked=True),
               _sample(replace(turn, measurement_kind="estimated"), pavement_unverified=True)]
    # Only replace the model-backed pipeline. Both the report and vehicle conversion are real.
    fake = SimpleNamespace(roaming=None, speed=SimpleNamespace(live=False), metric_depth=None,
                           reset=lambda: None, close=lambda: None, process=lambda i, t, img: samples[i])
    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: fake)
    frames = [(i, i / 10., np.zeros((8, 12, 3), np.uint8)) for i in range(3)]
    rows = compare_camera_profiles.process(cfg, Path("recording.mp4"), frames, 10.)
    assert [r["control_angle_deg"] for r in rows] == expected
    assert [r["angle_deg"] for r in rows] == [0., None, 0.]
    assert [r["restart_path_blocked"] for r in rows] == [False, True, False]
    assert [r["restart_path_verified"] for r in rows] == [True, False, False]
    assert [r["pavement_unverified"] for r in rows] == [False, False, True]
    for result, angle in zip(samples, expected):
        basis = steer_basis(result, cfg["vehicle"], 15.)
        assert basis == (None if angle is None else (angle, 12.))
        assert steer_units(result, cfg["vehicle"], 15.) == (None if angle is None else angle / 12.)
    json.dumps(rows, allow_nan=False)


def _report(*extra):
    return dict(manifest="same", models={"model": "same"}, trace=[
        dict(frame=i, light="green", advice="CRUISE", guidance=True, steering_valid=True, objects=[], angle_deg=0., **row)
        for i, row in enumerate(extra)])


def test_comparison_identifies_opposite_controls_missing_angles_and_restart_vetoes():
    base = dict(control_angle_deg=18., restart_path_blocked=False, restart_path_verified=True, pavement_unverified=False)
    reference = _report(base, base, dict(base, control_angle_deg=None), base)
    current = _report(dict(base, control_angle_deg=-18., restart_path_blocked=True),
                      dict(base, control_angle_deg=None, restart_path_verified=False),
                      dict(base, control_angle_deg=None, pavement_unverified=True), base)
    result = benchmark_pipeline.compare(reference, current)
    assert result["max_angle_delta_deg"] == 0.
    assert result["control_angle_differences"] == [0, 1]
    assert result["common_control_angles"] == 2
    assert result["max_control_angle_delta_deg"] == 36.
    assert result["restart_path_blocked_differences"] == [0]
    assert result["restart_path_verified_differences"] == [1]
    assert result["pavement_unverified_differences"] == [2]


def test_accelerator_comparison_separates_measured_limits_from_missing_values():
    contact = dict(cls="object", blocker=False, corridor=True, low_profile_confirmed=True)
    a = dict(stop_distance_m=4., decision=dict(visible_braking_speed_mps=.5), obstacle_evidence=[contact])
    b = dict(stop_distance_m=3.875, decision=dict(visible_braking_speed_mps=.46875),
             obstacle_evidence=[dict(contact, low_profile_confirmed=False)])
    c = dict(stop_distance_m=None, decision=None, obstacle_evidence=[contact])
    result = benchmark_pipeline.compare(_report(a, a, c), _report(b, c, c))
    assert result["advice_differences"] == []
    assert result["low_profile_differences"] == [0]
    assert result["stop_distance_m_differences"] == result["visible_braking_speed_mps_differences"] == [0, 1]
    assert result["common_stop_distance_samples"] == result["common_visible_braking_speed_samples"] == 1
    assert result["max_stop_distance_delta_m"] == .125
    assert result["max_visible_braking_speed_delta_mps"] == .03125
    assert result["max_stop_distance_delta_frame"] == result["max_visible_braking_speed_delta_frame"] == 0
    missing = benchmark_pipeline.compare(_report(a), _report(c))
    assert missing["max_stop_distance_delta_m"] is missing["max_visible_braking_speed_delta_mps"] is None
    assert missing["stop_distance_m_differences"] == [0]


def test_legacy_references_cannot_report_unobserved_control_as_equal():
    legacy = _report({})
    new = _report(dict(control_angle_deg=None, restart_path_blocked=False))
    for a, b in ((legacy, new), (new, legacy)):
        result = benchmark_pipeline.compare(a, b)
        assert result["common_angles"] == 1
        assert set(result["unavailable_fields"]) == {"control_angle_deg", "restart_path_blocked"}
        assert "control_angle_differences" not in result and "restart_path_blocked_differences" not in result
    assert "unavailable_fields" not in benchmark_pipeline.compare(legacy, legacy)


def test_isolated_ascend_report_chooses_control_without_a_vehicle_implementation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in FILES:
        if name.endswith(".py"):
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
    check = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from tools.benchmark_pipeline import trace_frame
from ruralav.types import FrameResult, RoadGeometry, RoadGuidanceOutput, SteeringOutput, TrafficSignal, VehicleTurn
out = FrameResult(7, 0., RoadGeometry(), SteeringOutput(), signal=TrafficSignal(),
                  steering_wheel_turn=VehicleTurn(valid=False, vehicle_target_deg=-14.),
                  road_guidance=RoadGuidanceOutput(valid=True, restart_path_blocked=True),
                  timing_ms={"refinement_attempted": False})
cfg = {"vehicle": {"steering": {"angle": "filtered", "accept": ["suggested"]}}, "steering_wheel": {"steering_ratio": 15.}}
row = trace_frame("07.jpg", out, cfg)
assert row["frame"] == "07.jpg" and row["angle_deg"] is None and row["control_angle_deg"] == -14.
assert row["restart_path_blocked"]
assert all("ruralav.vehicle." + key not in sys.modules for key in ("mapping", "controller", "link", "transport"))
"""
    run = subprocess.run([sys.executable, "-I", "-B", "-c", check], cwd=tmp_path,
                         capture_output=True, text=True, errors="replace", timeout=30)
    assert run.returncode == 0, run.stderr
