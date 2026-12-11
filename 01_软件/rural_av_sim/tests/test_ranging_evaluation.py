"""Independent truth matching and calibration leakage checks."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("ranging_eval", Path(__file__).resolve().parents[1] / "tools/evaluate_ranging.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def data():
    truth, predictions = [], []
    for i in range(22):
        split = "validation" if i < 20 else "test"
        truth.append({"frame": str(i), "track_id": "1", "distance_m": "10", "split": split,
                      "distance_origin": "camera_ground",
                      "route": split, "date": "2026-11-01" if split == "validation" else "2026-11-02",
                      "truth_source": "synthetic_test"})
        predictions.append({"frame": str(i), "track_id": "1", "distance_m": "11", "distance_std_m": "1",
                            "distance_origin": "camera_ground",
                            "distance_lower_m": "9", "distance_upper_m": "13", "distance_ground_m": "12"})
    return predictions, truth


def test_report_uses_independent_test_distances_and_validation_only_calibration():
    pred, truth = data()
    pred[-1]["distance_m"] = ""
    result = module.evaluate(pred, truth)
    assert result["calibration"]["sigma_multiplier"] == 1.
    assert result["test"]["hybrid"]["all"]["mae_m"] == 1.
    assert result["test"]["hybrid"]["all"]["availability"] == .5
    assert result["test"]["ground"]["all"]["mae_m"] == 2.
    pred[-2]["distance_m"] = "50"
    again = module.evaluate(pred, truth)
    assert again["calibration"] == result["calibration"]
    assert not result["independent_metric_accuracy"]


def test_frame_duplicates_and_route_leakage_are_rejected():
    pred, truth = data()
    with pytest.raises(ValueError, match="Duplicate"):
        module.evaluate(pred + [pred[0]], truth)
    truth[-1]["route"] = "validation"
    with pytest.raises(ValueError, match="overlap"):
        module.evaluate(pred, truth)


def test_sparse_validation_cannot_claim_finite_high_coverage_interval():
    pred, truth = data()
    result = module.evaluate(pred[-3:], truth[-3:])
    assert result["calibration"]["sigma_multiplier"] is None


def test_origin_and_video_mismatches_are_rejected():
    pred, truth = data()
    truth[0]["distance_origin"] = "vehicle_front"
    with pytest.raises(ValueError, match="origins"):
        module.evaluate(pred, truth)
    truth[0]["distance_origin"] = "camera_ground"
    truth[0]["video"] = "different_video"
    with pytest.raises(ValueError, match="--video"):
        module.evaluate(pred, truth)
