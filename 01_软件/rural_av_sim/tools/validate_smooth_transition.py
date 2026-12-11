"""Compare the smooth display profile with the saved v0.13.0 release."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from ruralav.config import load_config
from ruralav.planning.steering_wheel import SteeringWheelEstimator
from compare_steering_wheel_robustness import (
    CASES, SOURCE, VIDEO_STEMS, compare, load_baseline, model_motion, real_inputs, replay, write_json,
)

RECORD = APP.parents[1] / "07_整理记录/方向盘平稳移动_v0.13.1_20261109"


def scenarios():
    result = {}
    fps = 16
    for name in ("sixty_to_thirty", "alternating_sixty_thirty", "return_to_center", "missing_recovery"):
        rows = []
        for k in range(8*fps):
            t = k/fps
            angle = 60.
            if name == "sixty_to_thirty" and t >= 2.:
                angle = 30.
            elif name == "alternating_sixty_thirty":
                angle = 60. if k % 2 else 30.
            elif name == "return_to_center" and t >= 2.:
                angle = 0.
            elif name == "missing_recovery":
                angle = max(-30., 60.-30.*max(0., t-2.))
            valid = not (name == "missing_recovery" and 48 <= k < 51)
            rows.append({"frame": k, "t_s": t, "speed_mps": 10., "speed_source": "sensor",
                         "speed_observation_key": k//8, "truth_deg": angle,
                         "motion": model_motion(angle, 10., 1/fps, valid=valid)})
        result[name] = rows
    return result


def transition_metrics(rows, name):
    after = [r for r in rows if r["t_s"] >= 2. and r["valid"]]
    result = {}
    if name in ("sixty_to_thirty", "return_to_center"):
        threshold = 33. if name == "sixty_to_thirty" else 6.
        reached = next((r["t_s"]-2. for r in after if abs(r["angle_deg"]) <= threshold), None)
        steps = [abs(b["angle_deg"]-a["angle_deg"]) for a, b in zip(rows, rows[1:])
                 if b["t_s"] >= 2. and a["valid"] and b["valid"]]
        result.update(response_90pct_s=reached, max_transition_step_deg=max(steps),
                      first_transition_angles_deg=[round(r["angle_deg"], 4) for r in after[:20]])
    if name == "alternating_sixty_thirty":
        stable = [r["angle_deg"] for r in rows if r["valid"] and r["t_s"] >= 4.]
        result.update(steady_mean_deg=float(np.mean(stable)), steady_std_deg=float(np.std(stable)))
    if name == "missing_recovery":
        result["recovery_step_deg"] = abs(rows[51]["angle_deg"]-rows[47]["angle_deg"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RECORD/"validation")
    args = parser.parse_args()
    baseline = RECORD/"修改前_v0.13.0"
    old_path = baseline/"ruralav/planning/steering_wheel.py"
    old = load_baseline(old_path)
    old_cfg = yaml.safe_load((baseline/"configs/default.yaml").read_text(encoding="utf-8"))
    new_cfg = load_config(overrides={"steering_wheel": {"sensor_csv": None}})
    old_cfg["steering_wheel"]["sensor_csv"] = None
    report = {"baseline": str(old_path), "baseline_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
              "current_sha256": hashlib.sha256((APP/"ruralav/planning/steering_wheel.py").read_bytes()).hexdigest(),
              "old_config": copy.deepcopy(old_cfg["steering_wheel"]),
              "new_config": copy.deepcopy(new_cfg["steering_wheel"]),
              "real": {}, "synthetic": {}, "inputs": {},
              "limitation": "Real-video continuity diagnostics have no measured steering ground truth. The smoother profile increases response delay."}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        observations = SOURCE/name/"observations.csv"
        rows = real_inputs(observations, new_cfg)
        previous_output = RECORD.parent/"方向盘稳健优化_v0.13.0_20261109/comparison/real"/name/"after.csv"
        with previous_output.open(encoding="utf-8-sig", newline="") as stream:
            saved_rows = list(csv.DictReader(stream))
        if len(rows) != len(saved_rows):
            raise ValueError(f"Baseline length differs for {name}")
        for row, saved in zip(rows, saved_rows):
            if row["frame"] != int(saved["frame"]):
                raise ValueError(f"Baseline frame differs for {name}")
            row["archived_wheel_angle_deg"] = float(saved["angle_deg"] or "nan")
            row["archived_wheel_valid"] = saved["valid"].lower() in ("true", "1")
        osd = APP/"outputs/osd"/f"{VIDEO_STEMS[name]}_osd.csv"
        report["inputs"][name] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (observations, previous_output, osd)}
        report["real"][name] = compare(name, rows, old, SteeringWheelEstimator,
                                         old_cfg, new_cfg, args.out/"real",
                                         baseline_label="v0.13.0", current_label="v0.13.1 smooth")
    for cfg in (old_cfg, new_cfg):
        cfg["steering_wheel"]["parameters_estimated"] = False
    report["synthetic_parameters_estimated"] = False
    for name, rows in scenarios().items():
        metrics = compare(name, rows, old, SteeringWheelEstimator, old_cfg, new_cfg, args.out/"synthetic",
                          baseline_label="v0.13.0", current_label="v0.13.1 smooth")
        for label in ("before", "after"):
            # The standard replay helper gives the same series used by compare.
            series, _ = replay(old if label == "before" else SteeringWheelEstimator,
                               old_cfg if label == "before" else new_cfg, rows)
            metrics[label].update(transition_metrics(series, name))
        report["synthetic"][name] = metrics
        write_json(args.out/"synthetic"/name/"metrics.json", metrics)
    write_json(args.out/"summary.json", report)
    print(json.dumps({"output": str(args.out), "real_step_p95": {
        key: [value["before"]["step_p95_deg"], value["after"]["step_p95_deg"]]
        for key, value in report["real"].items()}, "transitions": {
        key: {label: {k: v for k, v in value[label].items() if k in
                      ("response_90pct_s", "max_transition_step_deg", "steady_std_deg", "recovery_step_deg")}
              for label in ("before", "after")} for key, value in report["synthetic"].items()}}, indent=2))


if __name__ == "__main__":
    main()
