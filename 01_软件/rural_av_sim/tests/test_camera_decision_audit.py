"""Parity must expose policy differences even when every frame says WAIT."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from ruralav import config
from ruralav.types import (Advisory, FrameResult, RoadGeometry, RoadGuidanceOutput,
                           SteeringOutput, StopTarget, TrafficSignal, VehicleTurn)
from tools import benchmark_pipeline as bench
from tools import compare_camera_profiles as audit


def test_normalizing_the_same_lens_keeps_a_divergent_road_policy(monkeypatch):
    original = config.load_config
    reference = original()

    def load(path, **kw):
        cfg = original(path, **kw)
        if path and Path(path).name == "client_lane.yaml":
            cfg["road"]["confidence"]["low"] = .001
        return cfg

    monkeypatch.setattr(config, "load_config", load)
    modes = dict(audit.profiles(reference, "cpu", 7.2))
    assert modes["lane"]["road"]["confidence"]["low"] == .001
    assert modes["vision"]["road"] == reference["road"]
    assert modes["lane"]["road"]["scan_rows"] == reference["road"]["scan_rows"]


def frame(kind, gap, measured, raw):
    result = FrameResult(5, .4, RoadGeometry(), SteeringOutput(), advisory=Advisory("WAIT"),
                         signal=TrafficSignal(state="red", raw_state=raw,
                                              stop=StopTarget(kind, gap), stop_measured=measured),
                         road_guidance=RoadGuidanceOutput(), steering_wheel_turn=VehicleTurn(),
                         timing_ms={"refinement_attempted": False})
    row = bench.trace_frame(5, result, config.load_config())
    json.dumps(row, allow_nan=False)
    return dict(manifest="same", models=[], trace=[row])


def test_same_advice_can_hide_a_different_stop_or_stale_lamp():
    base = frame("stop_line", 2., True, "red")
    change = frame("lead_vehicle", 7., False, "none")
    report = bench.compare(base, change)
    assert report["advice_differences"] == report["light_differences"] == []
    for key in ("raw_light", "stop_kind", "stop_distance_m", "stop_measured"):
        assert report[key + "_differences"] == [5]
    assert not audit.matches_reference(report)
    assert audit.matches_reference(bench.compare(base, base))
    old = frame("stop_line", 2., True, "red")
    del old["trace"][0]["stop_distance_m"]
    assert not audit.matches_reference(bench.compare(old, base))


@pytest.mark.parametrize("gap", [float("nan"), float("inf")])
def test_missing_distance_is_explicit_and_distinct_from_zero(gap):
    empty = frame("none", gap, False, "red")
    assert empty["trace"][0]["stop_distance_m"] is None
    zero = frame("none", 0., False, "red")
    assert not audit.matches_reference(bench.compare(empty, zero))


def test_strict_comparison_rejects_display_angle_drift_and_missing_values():
    a = frame("none", 0., False, "red")
    b = frame("none", 0., False, "red")
    a["trace"][0].update(angle_deg=2., steering_valid=True)
    b["trace"][0].update(angle_deg=2.1, steering_valid=True)
    assert not audit.matches_reference(bench.compare(a, b))
    b["trace"][0].update(angle_deg=None)
    assert not audit.matches_reference(bench.compare(a, b))


def test_offline_kit_and_local_comparison_share_only_lens_and_grid():
    reference = config.load_config("configs/carla_cuda.yaml")
    trial = config.load_config("configs/cloud_ascend.yaml")
    before = deepcopy(reference)
    trial["road"]["confidence"]["low"] = .002
    trial["camera"]["detect_side_opening"] = False
    bench.match_camera_geometry(trial, reference)
    assert trial["calibration"] == reference["calibration"]
    assert trial["road"]["roi_bottom_ratio"] == reference["road"]["roi_bottom_ratio"]
    assert trial["road"]["fit"]["x_max_h"] == reference["road"]["fit"]["x_max_h"]
    assert trial["road"]["confidence"]["low"] == .002
    assert not trial["camera"]["detect_side_opening"]
    trial["calibration"]["file"] = ""
    assert reference == before


def test_two_legacy_reports_cannot_certify_modern_camera_parity():
    legacy = frame("none", 0., False, "red")
    del legacy["trace"][0]["stop_kind"]
    assert not audit.matches_reference(bench.compare(legacy, legacy))


@pytest.mark.parametrize("profile", [
    None, config.LIVE_VEHICLE_CONFIG, "configs/cpu.yaml", "configs/fast.yaml", "configs/accurate.yaml",
    "configs/cloud_ascend.yaml", "configs/vehicle_ascend.yaml", "configs/carla_cuda.yaml",
    *(Path(__file__).resolve().parents[3] / "09_模拟软件" / "CARLA" / name
      for name in ("client_vision.yaml", "client_lane.yaml", "client_carla.yaml")),
])
def test_shipped_profiles_keep_the_same_planning_and_stop_policy(profile):
    base = config.load_config()
    actual = config.load_config(profile)
    bench.match_camera_geometry(actual, base)
    for section in ("road", "road_guidance", "steering", "steering_wheel", "reference_path",
                    "advisory", "prediction", "camera", "speed", "wiper", "motion_tracking"):
        assert actual[section] == base[section], section
    assert actual["obstacles"]["traffic_lights"] == base["obstacles"]["traffic_lights"]
    assert actual["vehicle"]["advisory_map"] == base["vehicle"]["advisory_map"]
    assert actual["vehicle"]["brake"] == base["vehicle"]["brake"]
