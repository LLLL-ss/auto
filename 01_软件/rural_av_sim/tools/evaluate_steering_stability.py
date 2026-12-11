"""Reproducible synthetic accuracy and shared-observation video reference evaluation."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ruralav.config import load_config
from ruralav.geometry.calibration import nominal_intrinsics
from ruralav.geometry.camera import CameraModel
from ruralav.planning.reference_filter import AngleReferenceFilter
from ruralav.planning.steering import SteeringEstimator
from ruralav.types import RoadGeometry

RECORD = PROJECT.parents[1] / "07_整理记录/转向稳定与论文依据_v0.8.0"


def baseline_class():
    path = RECORD/"修改前_v0.7.1/ruralav/planning/steering.py"
    spec = importlib.util.spec_from_file_location("ruralav.planning._v071_baseline", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.SteeringEstimator


def metrics(values, t, truth=None):
    values, t = np.asarray(values, float), np.asarray(t, float)
    good = np.isfinite(values)
    adjacent = good[1:] & good[:-1] & (np.diff(t) > 0) & (np.diff(t) <= .25)
    rates = np.diff(values)[adjacent] / np.diff(t)[adjacent]
    full_rates = np.full(len(values), np.nan)
    full_rates[1:][adjacent] = rates
    acc_good = np.isfinite(full_rates[1:]) & np.isfinite(full_rates[:-1]) & (np.diff(t) > 0)
    acc = np.diff(full_rates)[acc_good] / np.diff(t)[acc_good]
    out = {"frames": len(values), "valid_frames": int(good.sum()), "valid_ratio": float(good.mean()),
           "adjacent_pairs": int(adjacent.sum()),
           "absolute_rate_p95_deg_s": float(np.percentile(abs(rates), 95)) if len(rates) else None,
           "absolute_rate_max_deg_s": float(max(abs(rates))) if len(rates) else None,
           "absolute_acceleration_max_deg_s2": float(max(abs(acc))) if len(acc) else None}
    if truth is not None:
        truth = np.asarray(truth)
        error = values[good] - truth[good]
        straight = good & (truth == 0)
        out.update(rmse_deg=float(np.sqrt(np.mean(error**2))), mae_deg=float(np.mean(abs(error))),
            straight_rms_deg=float(np.sqrt(np.mean(values[straight]**2))),
            straight_over_3deg=int((abs(values[straight])>3).sum()))
    return out


def synthetic():
    cfg = load_config()
    f = nominal_intrinsics(1280, 720, 100.)
    camera = CameraModel(1280, 720, *f, math.radians(6), 0., 1.5, True)
    vehicle = {"wheelbase_m": 3., "rear_axle_to_camera_m": 1.5, "max_steer_deg": 35., "steering_ratio": 18.}
    rng = np.random.default_rng(20261107)
    estimators = {"v0.7.1": baseline_class()(cfg, camera, vehicle), "v0.8.0": SteeringEstimator(cfg, camera, vehicle)}
    no_adaptive = load_config(overrides={"steering": {"reference_filter": {"beta": 0.}}})
    no_acceleration = load_config(overrides={"steering": {"command_acceleration_limit_deg_s2": 1.e6}})
    estimators["v0.8.0_beta0"] = SteeringEstimator(no_adaptive, camera, vehicle)
    estimators["v0.8.0_no_acceleration"] = SteeringEstimator(no_acceleration, camera, vehicle)
    rows = []
    for k in range(640):
        t = k/16.
        true_angle = 0. if t < 6 or t >= 34 else 12.*math.sin((t-6)*math.pi/7.)**3
        # Independently specified lookahead circle: y = ld^2/(2L)*tan(delta).
        y = 6.*math.tan(math.radians(true_angle)) + rng.normal(0., .06)
        if k in [40, 79, 191, 301, 470, 577]: y += 4.5
        coef = np.array([y, 0., 0.])
        road = RoadGeometry(status="ok", confidence=.9, coef=coef, ref_coef=coef.copy(), x_near=1., x_far=40.)
        row = {"frame": k, "t_s": t, "truth_deg": true_angle}
        for name, estimator in estimators.items(): row[name] = estimator.update(road, 6., t).front_wheel_deg
        row["raw"] = math.degrees(math.atan(y/6.))
        rows.append(row)
    with (RECORD/"synthetic_frames.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = {name: metrics([r[name] for r in rows], [r["t_s"] for r in rows], [r["truth_deg"] for r in rows])
              for name in ["raw", *estimators]}
    # Latency to half of a sustained step, including the causal median.
    filt = AngleReferenceFilter()
    onset = None
    for k in range(64):
        t = k/16.; result = filt.update(0. if k<16 else 8., t)
        if k >= 16 and result.valid and result.value >= 4. and onset is None: onset = t-1.
    report["step_half_response_s"] = onset
    report["scope"] = "synthetic camera/vehicle/path only; not real vehicle accuracy; seed=20261107; 16fps"
    (RECORD/"synthetic_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def video():
    from ruralav.export import ReferenceCSV, SteeringCSV
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import cv2
    # Include all four source files; selection is diagnostic, not an IID test set.
    cases = [("云E29729_1", 120, 240), ("云E29415_1", 624, 144),
             ("云E29415_1", 8224, 176), ("云E29729_2", 3968, 128), ("云E29415_2", 4800, 128)]
    report = {"scope": "diagnostic windows; no independent steering or segmentation ground truth", "cases": []}
    for name, start, count in cases:
        path = PROJECT.parents[1]/f"02_原始数据/行车录像/{name}.mp4"
        source = VideoSource(path)
        cfg = load_config()
        pipe = Pipeline(cfg, path, source.width, source.height)
        dest = RECORD/f"video/{name}_{start}"
        dest.mkdir(parents=True, exist_ok=True)
        reference_csv, yaw_csv = ReferenceCSV(dest/"steering_reference.csv"), SteeringCSV(dest/"steering.csv")
        renderer = Renderer(pipe.cfg, pipe.cam)
        rows = []
        source.seek(start)
        for k in range(count):
            idx, image = source.read()
            if image is None: break
            result = pipe.process(idx, source.time_of(idx), image)
            reference_csv.write(result); yaw_csv.write(result)
            s = result.steer
            rows.append({"t_s": result.t_s, "raw": s.preview_bearing_deg, "filtered": s.path_reference_deg,
                         "valid": s.path_reference_valid, "status": s.reference_status,
                         "reason": s.reference_reason, "road_status": result.road.status,
                         "wheel_valid": s.front_wheel_reference_valid})
            if k in (count//2, count-1):
                cv2.imencode(".jpg", renderer.draw(image, result))[1].tofile(str(dest/f"frame_{idx}.jpg"))
        reference_csv.close(); yaw_csv.close(); source.close()
        # Evaluate both signals on exactly the new reference's valid frames.
        raw = [r["raw"] if r["valid"] else math.nan for r in rows]
        filtered = [r["filtered"] for r in rows]
        t = [r["t_s"] for r in rows]
        reasons = {key: sum(r["reason"]==key for r in rows) for key in sorted({r["reason"] for r in rows})}
        entry = {"video": name, "start": start, "frames": len(rows), "raw_common_valid": metrics(raw, t),
                 "filtered": metrics(filtered, t), "reference_reasons": reasons,
                 "front_wheel_valid_frames": sum(r["wheel_valid"] for r in rows)}
        report["cases"].append(entry)
        (dest/"pipeline.json").write_text(json.dumps(pipe.describe(), ensure_ascii=False, indent=2), encoding="utf-8")
        (RECORD/"video_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(entry, ensure_ascii=False), flush=True)


def holdout():
    """Filter-only scenario sweep with seeds absent from parameter development."""
    cases = []
    for fps in [10, 16, 30]:
        for sigma in [.3, .6, 1.2]:
            for seed in [11, 23, 47, 89, 131]:
                rng = np.random.default_rng(seed)
                t = np.arange(30*fps)/fps
                truth = np.where((t<5)|(t>=25), 0., 10*np.sin((t-5)*math.pi/5)**3)
                target = truth + rng.normal(0, sigma, len(t))
                for idx in rng.choice(np.arange(fps, len(t)-fps), size=5, replace=False): target[idx] += 25.
                old = baseline_class().__new__(baseline_class())
                old.command_tau, old.command_rate_limit = .15, 45.
                old._reset_command()
                new = AngleReferenceFilter(angle_limit=35.)
                a = np.array([old._smooth_command(float(x), float(tt)) for x, tt in zip(target,t)])
                b = np.array([new.update(float(x), float(tt)).value for x, tt in zip(target,t)])
                common = np.isfinite(a)&np.isfinite(b)
                a[~common] = np.nan; b[~common] = np.nan
                cases.append({"fps":fps,"noise_sigma_deg":sigma,"seed":seed,
                    "v0.7.1":metrics(a,t,truth),"v0.8.0":metrics(b,t,truth)})
    a = np.array([c["v0.7.1"]["rmse_deg"] for c in cases])
    b = np.array([c["v0.8.0"]["rmse_deg"] for c in cases])
    report = {"scope":"filter-only synthetic heldout scenarios, not road/vehicle accuracy; no further tuning",
              "cases":cases,"scenario_count":len(cases),"rmse_improved_scenarios":int((b<a).sum()),
              "rmse_mean_before_deg":float(a.mean()),"rmse_mean_after_deg":float(b.mean()),
              "rmse_worse_scenarios":int((b>a).sum())}
    (RECORD/"synthetic_holdout.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    video() if args.video else holdout() if args.holdout else synthetic()
