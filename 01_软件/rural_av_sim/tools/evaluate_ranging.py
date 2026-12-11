"""Evaluate real independently measured ranges, never pseudo-labels as truth.

Truth CSV: video,frame,track_id,distance_m,distance_origin,split,route,date,truth_source
split is validation or test; route/date must not overlap between them.
Supports prediction CSVs exported by v0.5.0; missing predictions count against
availability. Calibration uses only validation residuals and never test rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


METHODS = {"hybrid": "distance_m", "ground": "distance_ground_m", "depth": "distance_depth_m", "height": "distance_height_m"}


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _key(row):
    return row.get("video", ""), row["frame"], row["track_id"]


def evaluate(predictions, truth, alpha=.1):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    if len({_key(r) for r in predictions}) != len(predictions) or len({_key(r) for r in truth}) != len(truth):
        raise ValueError("Duplicate video/frame/track_id")
    for row in truth:
        for key in ("frame", "track_id", "distance_m", "distance_origin", "split", "route", "date", "truth_source"):
            if not row.get(key):
                raise ValueError(f"Missing truth field: {key}")
        if row["split"] not in ("validation", "test") or not number(row["distance_m"]) > 0:
            raise ValueError("Truth split must be validation/test and distances positive")
        if row["truth_source"] not in ("tape", "survey", "lidar", "kitti360_lidar", "coda_lidar", "synthetic_test"):
            raise ValueError("truth_source must identify independent ground truth")
        if row["distance_origin"] not in ("camera_ground", "vehicle_front"):
            raise ValueError("Unsupported distance origin")
    if any(r.get("video") for r in truth) and any(not r.get("video") for r in predictions):
        raise ValueError("Use --video to identify each prediction CSV when truth contains video IDs")
    validation = [r for r in truth if r["split"] == "validation"]
    test = [r for r in truth if r["split"] == "test"]
    for key in ("route", "date"):
        if {r[key] for r in validation} & {r[key] for r in test}:
            raise ValueError(f"Validation/test overlap in {key}; split by route and date")
    lookup = {_key(r): r for r in predictions}
    for row in truth:
        pred = lookup.get(_key(row))
        if pred and pred.get("distance_origin") != row["distance_origin"]:
            raise ValueError("Prediction/truth distance origins differ")
    calibration = []
    for row in validation:
        pred = lookup.get(_key(row), {})
        value, std = number(pred.get("distance_m")), number(pred.get("distance_std_m"))
        if math.isfinite(value) and std > 0:
            calibration.append(abs(value - float(row["distance_m"])) / std)
    multiplier = None
    if calibration:
        # Split conformal finite-sample rank. Too few validation observations
        # cannot produce a finite interval at the requested coverage level.
        rank = math.ceil((len(calibration) + 1) * (1 - alpha))
        if rank <= len(calibration):
            multiplier = float(np.sort(calibration)[rank - 1])
    report = {"truth_rows": len(truth), "test_rows": len(test), "validation_rows": len(validation),
              "independent_metric_accuracy": not any(r["truth_source"] == "synthetic_test" for r in truth),
              "calibration": {"alpha": alpha, "validation_scores": len(calibration), "sigma_multiplier": multiplier,
                              "assumption": "held-out route/date groups; correlated frames may violate exchangeability"},
              "test": {}}
    for name, field in METHODS.items():
        method = {}
        for label, lo, hi in [("0-10m", 0, 10), ("10-15m", 10, 15), ("15-20m", 15, 20), ("20m+", 20, math.inf), ("all", 0, math.inf)]:
            group = [r for r in test if lo < float(r["distance_m"]) <= hi]
            errors, relative, coverage, interval_width = [], [], [], []
            for row in group:
                pred = lookup.get(_key(row), {})
                value = number(pred.get(field))
                target = float(row["distance_m"])
                if not math.isfinite(value):
                    continue
                errors.append(value - target)
                relative.append(abs(value - target) / target)
                std = number(pred.get("distance_std_m"))
                if name == "hybrid" and multiplier is not None and std > 0:
                    # Union with the original disagreement interval so that
                    # conformal scaling cannot erase a detected conflict.
                    lower = min(value - multiplier * std, number(pred.get("distance_lower_m")))
                    upper = max(value + multiplier * std, number(pred.get("distance_upper_m")))
                    coverage.append(float(lower <= target <= upper))
                    interval_width.append(upper - max(0., lower))
            method[label] = {"total_truth": len(group), "numeric": len(errors),
                             "availability": len(errors) / len(group) if group else None,
                             "mae_m": float(np.mean(np.abs(errors))) if errors else None,
                             "rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                             "abs_rel": float(np.mean(relative)) if relative else None,
                             "p95_abs_error_m": float(np.percentile(np.abs(errors), 95)) if errors else None,
                             "calibrated_interval_coverage": float(np.mean(coverage)) if coverage else None,
                             "mean_interval_width_m": float(np.mean(interval_width)) if interval_width else None}
        report["test"][name] = method
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--video", nargs="+", help="One video ID for each prediction CSV")
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=.1)
    args = parser.parse_args()
    if args.video and len(args.video) != len(args.predictions):
        parser.error("--video must have one ID for each --predictions file")
    predictions = []
    for i, path in enumerate(args.predictions):
        rows = load_rows(path)
        if args.video:
            for row in rows:
                row["video"] = args.video[i]
        predictions.extend(rows)
    report = evaluate(predictions, load_rows(args.truth), args.alpha)
    report["input_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*args.predictions, args.truth]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
