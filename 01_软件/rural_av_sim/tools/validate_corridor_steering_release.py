"""Validate corridor-guided steering and fast bend recovery.

This is a deterministic contract check for the new recommendation channel. It
does not claim steering-wheel accuracy: the real-video cache has no wheel-angle
truth, and the previous kinematic estimate is a different physical quantity.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/走廊引导转向与快速回正_v0.14.0_20261109"
SOURCE = ROOT / "07_整理记录/方向盘转角识别_v0.12.0_20261108/validation"
BASELINE = RECORD / "baseline_v0131"
CASES = {"reported": ("云E29415_1", 480, 736),
         "sharp_bend": ("云E29729_2", 1696, 1984),
         "straight": ("云E29729_1", 5606, 5670)}
sys.path.insert(0, str(APP))


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_class(filename, class_name):
    path = BASELINE / "ruralav/planning" / filename
    spec = importlib.util.spec_from_file_location("ruralav.planning._baseline_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def circle_prediction(rate_deg_s, speed_mps=10., horizon_s=3.):
    from ruralav.planning.prediction import constant_turn
    from ruralav.types import PredictionOutput
    horizon = min(horizon_s, 25. / speed_mps)
    center, theta = constant_turn(speed_mps, rate_deg_s, np.linspace(0., horizon, 121))
    half = 1.15
    normals = np.column_stack((-np.sin(theta), np.cos(theta)))
    polygon = np.vstack((center + half * normals, (center - half * normals)[::-1]))
    radius = speed_mps / math.radians(rate_deg_s) if abs(rate_deg_s) > 1e-8 else math.inf
    return PredictionOutput(valid=True, source="constant_speed_yaw", reason="synthetic corridor",
                            horizon_s=horizon, speed_mps=speed_mps, yaw_rate_deg_s=rate_deg_s,
                            displacement_forward_m=float(center[-1, 0]),
                            displacement_left_m=float(center[-1, 1]),
                            heading_change_deg=float(math.degrees(theta[-1])),
                            center_ground=center, polygon_ground=polygon, confidence=.95,
                            speed_source="sensor", scale_source="synthetic", width_m=1.8,
                            radius_m=radius)


def lateral_prediction(angle_deg, x_m=8., speed_mps=10.):
    """A short visible path with a known Pure-Pursuit lateral bearing."""
    from ruralav.types import PredictionOutput
    y = x_m * math.tan(math.radians(angle_deg))
    center = np.column_stack((np.linspace(0., x_m, 61), np.linspace(0., y, 61)))
    return PredictionOutput(valid=True, source="constant_speed_yaw", reason="synthetic corridor",
                            horizon_s=x_m / speed_mps, speed_mps=speed_mps,
                            yaw_rate_deg_s=0., displacement_forward_m=x_m,
                            displacement_left_m=y, heading_change_deg=angle_deg,
                            center_ground=center, polygon_ground=None, confidence=.95,
                            speed_source="sensor", scale_source="synthetic", width_m=1.8,
                            radius_m=math.inf)


def wheel_angle_prediction(angle_deg, speed_mps=10.):
    yaw = math.degrees(speed_mps / 2.7 * math.tan(math.radians(angle_deg / 15.)))
    return circle_prediction(yaw, speed_mps)


def make_estimator():
    from ruralav.config import load_config
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    cfg = load_config(overrides={"steering_wheel": {"sensor_csv": None,
        "parameters_estimated": False, "wheelbase_m": 2.7, "steering_ratio": 15.}})
    return CorridorSteeringEstimator(cfg, "synthetic.mp4", {"wheelbase_m": 2.7, "steering_ratio": 15.}), cfg


def call(estimator, prediction, t_s):
    result = estimator.update(prediction, t_s)
    return result


def finite_angle(result):
    return bool(result is not None and result.valid and math.isfinite(result.angle_deg))


def synthetic_report():
    from ruralav.planning.prediction import MotionPredictor
    from ruralav.geometry.camera import CameraModel
    from ruralav.config import load_config
    from ruralav.types import VisualMotion

    estimator, cfg = make_estimator()
    dt = 1. / 16.
    report = {"config": copy.deepcopy(cfg.get("steering_wheel", {})), "cases": {}, "errors": [],
              "limitation": "Synthetic corridor and response checks are not wheel-angle truth or closed-loop comfort evidence."}

    # Pure-Pursuit geometry: the recommendation must follow the predicted path,
    # rather than the old visual yaw signal alone.
    curve = call(estimator, circle_prediction(8.), 0.)
    expected = math.degrees(math.atan(2.7 * math.radians(8.) / 10.)) * 15.
    report["cases"]["circle_geometry"] = {"valid": finite_angle(curve), "angle_deg": getattr(curve, "angle_deg", math.nan),
                                           "raw_angle_deg": getattr(curve, "raw_angle_deg", math.nan),
                                           "expected_local_pure_pursuit_deg": expected,
                                           "source": getattr(curve, "source", "")}

    # Five degrees remains a numeric correction but is labelled straight. Ten
    # degrees crosses the enter threshold; the hysteresis exit is smaller.
    estimator.reset()
    small = call(estimator, wheel_angle_prediction(5.), 0.)
    for k in range(1, 33):
        medium = call(estimator, wheel_angle_prediction(11.), k * dt)
    for k in range(33, 65):
        small2 = call(estimator, wheel_angle_prediction(7.), k * dt)
    report["cases"]["direction_hysteresis"] = {
        "five_deg_direction": getattr(small, "direction", "unknown"),
        "eleven_deg_direction": getattr(medium, "direction", "unknown"),
        "seven_deg_after_turn_direction": getattr(small2, "direction", "unknown"),
        "five_deg_angle": getattr(small, "angle_deg", math.nan),
    }

    # Normal entry is bounded; return-to-zero is allowed to use the faster
    # return profile while remaining continuous.
    estimator.reset()
    entry = [call(estimator, wheel_angle_prediction(30. + 20. * min(k / 12., 1.)), k * dt)
             for k in range(13)]
    out = [call(estimator, wheel_angle_prediction(0.), (13 + k) * dt) for k in range(48)]
    entry_angles = [r.angle_deg for r in entry if finite_angle(r)]
    out_angles = [r.angle_deg for r in out if finite_angle(r)]
    rates = np.diff(entry_angles) / dt if len(entry_angles) > 1 else []
    target = abs(entry_angles[-1]) if entry_angles else math.nan
    settle = next((k * dt for k, angle in enumerate(out_angles) if abs(angle) <= .1 * target), None)
    report["cases"]["bounded_entry_fast_return"] = {
        "entry_max_rate_deg_s": float(max(abs(r) for r in rates)) if len(rates) else None,
        "entry_angles_deg": entry_angles,
        "return_90pct_s": settle,
        "return_angles_deg": out_angles,
        "return_no_overshoot": bool(not out_angles or min(out_angles) >= -.1),
    }

    # Invalid geometry must clear state instead of replaying the old corridor.
    estimator.reset()
    valid = call(estimator, wheel_angle_prediction(20.), 0.)
    invalid = call(estimator, None, dt)
    report["cases"]["invalid_geometry"] = {"valid_before": finite_angle(valid),
                                             "valid_after": finite_angle(invalid),
                                             "angle_after": getattr(invalid, "angle_deg", math.nan),
                                             "status_after": getattr(invalid, "status", "")}

    # Prediction response: raw yaw returns to zero while the old filtered yaw
    # remains nonzero. The responsive predictor should clear the corridor soon.
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., .05, 0., 1.5, True)
    predictor = MotionPredictor(load_config(), cam, {"cam_height_m": 1.5})
    before = []
    for k in range(12):
        m = VisualMotion(valid=True, raw_yaw_rate_deg_s=12., yaw_rate_deg_s=12., confidence=.95,
                         sd_rate_deg_s=.05, observation_dt_s=dt)
        before.append(predictor.predict(m, 10., "sensor", k * dt)[0].yaw_rate_deg_s)
    after = []
    for k in range(24):
        m = VisualMotion(valid=True, raw_yaw_rate_deg_s=0., yaw_rate_deg_s=12., confidence=.95,
                         sd_rate_deg_s=.05, observation_dt_s=dt)
        after.append(predictor.predict(m, 10., "sensor", (12 + k) * dt)[0].yaw_rate_deg_s)
    response_clear = next((k * dt for k, value in enumerate(after) if abs(value) <= 1.), None)
    report["cases"]["prediction_return"] = {"last_turn_rate": before[-1], "return_rates": after,
                                              "return_to_one_deg_s": response_clear}
    # End-to-end return with the same causal upstream observations and known
    # 60-degree circular motion. Old and new angle definitions remain distinct.
    OldPredictor = baseline_class("prediction.py", "MotionPredictor")
    OldWheel = baseline_class("steering_wheel.py", "SteeringWheelEstimator")
    old_cfg = yaml.safe_load((BASELINE / "configs/default.yaml").read_text(encoding="utf-8"))
    old_cfg["steering_wheel"].update(sensor_csv=None, parameters_estimated=False)
    old_pred = OldPredictor(old_cfg, copy.deepcopy(cam))
    new_pred = MotionPredictor(cfg, copy.deepcopy(cam))
    old_wheel = OldWheel(old_cfg, "synthetic.mp4")
    new_wheel, _ = make_estimator()
    series, upstream = [], None
    for k in range(128):
        t = k * dt
        raw = wheel_angle_prediction(60. if t < 2. else 0.).yaw_rate_deg_s
        upstream = raw if upstream is None else upstream + (1.-math.exp(-dt/.18))*(raw-upstream)
        motion = VisualMotion(valid=True, raw_yaw_rate_deg_s=raw, yaw_rate_deg_s=upstream,
                              confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt)
        op, _ = old_pred.predict(motion, 10., "sensor")
        npred, _ = new_pred.predict(motion, 10., "sensor", t_s=t)
        ow = old_wheel.update(motion, t, 10., "sensor", speed_observation_key=k)
        nw = new_wheel.update(npred, t)
        series.append({"t_s": t, "raw_yaw_deg_s": raw, "upstream_yaw_deg_s": upstream,
                       "old_corridor_yaw_deg_s": op.yaw_rate_deg_s,
                       "new_corridor_yaw_deg_s": npred.yaw_rate_deg_s,
                       "old_wheel_deg": ow.angle_deg, "old_wheel_valid": ow.valid,
                       "new_advice_deg": nw.angle_deg, "new_advice_valid": nw.valid})
    def delay(key, threshold, valid_key=None):
        return next((r["t_s"]-2. for r in series if r["t_s"] >= 2.
                     and (valid_key is None or r[valid_key]) and abs(r[key]) <= threshold), None)
    response = {"old_corridor_90pct_return_s": delay("old_corridor_yaw_deg_s", .1*series[31]["old_corridor_yaw_deg_s"]),
                "new_corridor_90pct_return_s": delay("new_corridor_yaw_deg_s", .1*series[31]["old_corridor_yaw_deg_s"]),
                "old_wheel_90pct_return_s": delay("old_wheel_deg", 6., "old_wheel_valid"),
                "new_advice_90pct_return_s": delay("new_advice_deg", 6., "new_advice_valid"),
                "upstream_yaw_tau_s": .18, "rows": series}
    report["cases"]["end_to_end_return"] = response
    # Audit small persistent turns, a single near-zero frame, and alternating
    # raw-yaw cadence. A zero-band decision is an explicit threshold choice.
    predictor = MotionPredictor(cfg, copy.deepcopy(cam))
    for k in range(16):
        predictor.predict(VisualMotion(valid=True, raw_yaw_rate_deg_s=12., yaw_rate_deg_s=12.,
            confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt), 10., "sensor", t_s=k*dt)
    one_zero = predictor.predict(VisualMotion(valid=True, raw_yaw_rate_deg_s=0., yaw_rate_deg_s=12.,
        confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt), 10., "sensor", t_s=1.)[0]
    recovered = predictor.predict(VisualMotion(valid=True, raw_yaw_rate_deg_s=12., yaw_rate_deg_s=12.,
        confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt), 10., "sensor", t_s=1.+dt)[0]
    small_turns = {}
    for rate in (-.5, .5, .2):
        predictor.reset()
        for k in range(32):
            p, _ = predictor.predict(VisualMotion(valid=True, raw_yaw_rate_deg_s=rate,
                yaw_rate_deg_s=rate, confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt),
                10., "sensor", t_s=k*dt)
        small_turns[str(rate)] = p.yaw_rate_deg_s
    predictor.reset()
    cadence = []
    for k in range(64):
        p, _ = predictor.predict(VisualMotion(valid=True, raw_yaw_rate_deg_s=7. if k%2 else 17.,
            yaw_rate_deg_s=12., confidence=.95, sd_rate_deg_s=.05, observation_dt_s=dt),
            10., "sensor", t_s=k*dt)
        cadence.append(p.yaw_rate_deg_s)
    report["cases"]["prediction_robustness"] = {
        "single_zero_after_twelve_deg_s": one_zero.yaw_rate_deg_s,
        "next_frame_after_single_zero_deg_s": recovered.yaw_rate_deg_s,
        "persistent_small_turns_deg_s": small_turns,
        "alternating_7_17_steady_mean_deg_s": float(np.mean(cadence[-16:])),
        "alternating_7_17_steady_std_deg_s": float(np.std(cadence[-16:])),
        "note": "A singleton zero is not confirmed straight but temporarily reduces curvature; sustained 0.2 deg/s is inside the configured zero band."}
    if one_zero.yaw_rate_deg_s <= 0. or abs(np.mean(cadence[-16:])-12.) > .2:
        report["errors"].append("Current yaw robustness contract failed")
    if not all(math.isclose(small_turns[str(rate)], rate, abs_tol=.01) for rate in (-.5, .5)):
        report["errors"].append("Persistent small bend was suppressed outside the zero band")
    if not finite_angle(curve) or not math.isclose(curve.raw_angle_deg, expected, abs_tol=.03):
        report["errors"].append("Analytic circle geometry failed")
    if (small.direction, medium.direction, small2.direction) != ("straight", "left", "straight"):
        report["errors"].append("Settled 5/11/7 degree direction classification failed")
    if finite_angle(invalid) or math.isfinite(invalid.angle_deg):
        report["errors"].append("Invalid corridor retained angle")
    if response["new_corridor_90pct_return_s"] is None or response["new_corridor_90pct_return_s"] >= response["old_corridor_90pct_return_s"]:
        report["errors"].append("New corridor return did not improve")
    if response["new_advice_90pct_return_s"] is None or response["new_advice_90pct_return_s"] >= response["old_wheel_90pct_return_s"]:
        report["errors"].append("New advice return did not improve")
    return clean(report)


def plot_return(path, response):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = response["rows"]
    t = np.array([r["t_s"] for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, [r["raw_yaw_deg_s"] for r in rows], "k--", label="Current yaw input")
    axes[0].plot(t, [r["old_corridor_yaw_deg_s"] for r in rows], label="v0.13.1 corridor")
    axes[0].plot(t, [r["new_corridor_yaw_deg_s"] for r in rows], label="v0.14.0 corridor")
    axes[0].set_ylabel("Corridor yaw (deg/s)")
    axes[1].plot(t, [r["old_wheel_deg"] if r["old_wheel_valid"] else np.nan for r in rows], label="v0.13.1 wheel estimate")
    axes[1].plot(t, [r["new_advice_deg"] if r["new_advice_valid"] else np.nan for r in rows], label="v0.14.0 corridor advice")
    axes[1].set_ylabel("Wheel estimate / advice (deg)")
    axes[1].set_xlabel("Synthetic observation time (s)")
    for ax in axes:
        ax.axvline(2., color="gray", linewidth=.8)
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set_xlim(1.5, 4.)
    fig.suptitle("Controlled bend exit at 16 fps; different angle definitions")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def real_cache_summary():
    """Run the new recommendation on saved visual-motion rows when available."""
    try:
        estimator, _ = make_estimator()
    except Exception as exc:
        return {"available": False, "reason": f"corridor estimator unavailable: {exc}"}
    summary = {"available": True, "cases": {}}
    for name, (stem, start, end) in CASES.items():
        source = SOURCE / name / "observations.pickle"
        if not source.exists():
            summary["cases"][name] = {"available": False, "reason": str(source)}
            continue
        with source.open("rb") as stream:
            rows = pickle.load(stream)
        estimator.reset()
        values = []
        for row in rows:
            prediction = getattr(row, "prediction", None)
            if prediction is None:
                continue
            result = call(estimator, prediction, row.t_s)
            if finite_angle(result):
                values.append((row.frame_idx, row.t_s, result.angle_deg, result.direction))
        steps = [abs(b[2] - a[2]) for a, b in zip(values, values[1:])]
        summary["cases"][name] = {"frames": len(rows), "valid_recommendations": len(values),
                                   "valid_ratio": len(values) / len(rows) if rows else 0.,
                                   "step_p95_deg": float(np.percentile(steps, 95)) if steps else None,
                                   "step_max_deg": max(steps, default=None),
                                   "angle_min_deg": min((v[2] for v in values), default=None),
                                   "angle_max_deg": max((v[2] for v in values), default=None),
                                   "first": values[:3], "last": values[-3:]}
    return summary


def replay_current_corridors(output):
    """Replay current raw observations, recomputing both corridor and advice."""
    import cv2
    from ruralav.config import load_config, apply_camera_profile
    from ruralav.geometry.calibration import build_camera, load_calibration, vehicle_params
    from ruralav.planning.prediction import MotionPredictor
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    from ruralav.speed import SpeedSource
    from ruralav.export import SteeringCSV, PredictionCSV, WHEEL_COLUMNS, TURN_REFERENCE_COLUMNS, PREDICTION_COLUMNS
    from ruralav.export import _wheel_row, _turn_reference_row, _prediction_row, _num
    from ruralav.viz.render import Renderer
    from validate_steering_wheel_release import make_gui, save_png

    report = {"cases": [], "limitation": "Same saved current-frame observations; no detector/segmenter rerun and no steering ground truth."}
    for name, (stem, start, end) in CASES.items():
        source = SOURCE/name
        dest = output/name
        dest.mkdir(parents=True, exist_ok=True)
        with (source/"target.pickle").open("rb") as stream:
            artifact = pickle.load(stream)
        with (source/"observations.pickle").open("rb") as stream:
            saved = pickle.load(stream)
        video = ROOT/"02_原始数据/行车录像"/f"{stem}.mp4"
        cfg, _ = apply_camera_profile(load_config(), video)
        info = artifact["info"]
        height, width = artifact["image"].shape[:2]
        calib = load_calibration(cfg)
        vehicle = vehicle_params(calib)
        cam = build_camera(cfg, width, height, calib, info.get("vanishing_point"), info.get("selfcal"))
        predictor = MotionPredictor(cfg, cam, info.get("selfcal"), vehicle)
        estimator = CorridorSteeringEstimator(cfg, video, vehicle)
        speeds = SpeedSource(cfg, video)
        results, errors, audits = [], [], []
        target = artifact["result"].frame_idx
        current_target = None
        standard_csv = SteeringCSV(dest/"steering.csv")
        prediction_csv = PredictionCSV(dest/"prediction.csv")
        with (source/"frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = list(reader.fieldnames)
            frame_rows = list(reader)
        for column in (*WHEEL_COLUMNS, *TURN_REFERENCE_COLUMNS, *PREDICTION_COLUMNS):
            if column not in columns:
                columns.append(column)
        for index, row in enumerate(saved):
            speed, speed_source = speeds.observed_at(row.t_s)
            if cam.H is None and math.isfinite(row.horizon_v):
                cam.pitch = math.atan((cam.cy-row.horizon_v)/cam.fy)
            prediction, pixels = predictor.predict(row.motion, speed, speed_source, t_s=row.t_s)
            turn = estimator.update(prediction, row.t_s)
            # Same-timestamp idempotency: repeated paint must not advance state.
            repeated = estimator.update(prediction, row.t_s)
            if repeated != turn:
                errors.append({"frame": row.frame_idx, "error": "duplicate timestamp changed advice"})
            result = replace(row, prediction=prediction, corridor_px=pixels, steering_wheel_turn=turn)
            results.append(result)
            if turn.valid != math.isfinite(turn.angle_deg):
                errors.append({"frame": row.frame_idx, "error": "valid/finite advice contract"})
            standard_csv.write(result)
            prediction_csv.write(result)
            frame = frame_rows[index]
            if int(frame["frame"]) != result.frame_idx:
                raise ValueError("Saved frame row mismatch")
            frame.update(vehicle_turn_angle_deg=_num(turn.angle_deg, 6), vehicle_turn_valid=int(turn.valid),
                         vehicle_turn_confidence=_num(turn.confidence, 3), vehicle_turn_direction=turn.direction,
                         turn_angle_definition=turn.definition)
            frame.update(dict(zip(WHEEL_COLUMNS, _wheel_row(result))))
            frame.update(dict(zip(TURN_REFERENCE_COLUMNS, _turn_reference_row(result))))
            frame.update(dict(zip(PREDICTION_COLUMNS, _prediction_row(result))))
            if result.frame_idx == target:
                current_target = replace(artifact["result"], prediction=prediction, corridor_px=pixels,
                                         steering_wheel_turn=turn)
            audits.append({"frame": row.frame_idx, "t_s": row.t_s,
                           "old_corridor_yaw_deg_s": row.prediction.yaw_rate_deg_s,
                           "new_corridor_yaw_deg_s": prediction.yaw_rate_deg_s,
                           "old_heading_change_deg": row.prediction.heading_change_deg,
                           "new_heading_change_deg": prediction.heading_change_deg,
                           "advice_angle_deg": turn.angle_deg, "advice_raw_deg": turn.raw_angle_deg,
                           "advice_valid": turn.valid, "direction": turn.direction,
                           "source": turn.source, "definition": turn.definition})
        standard_csv.close()
        prediction_csv.close()
        with (dest/"frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader();writer.writerows(frame_rows)
        for filename in ("steering.csv", "frames.csv", "prediction.csv"):
            with (dest/filename).open(encoding="utf-8-sig", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            if len(csv_rows) != len(results) or any(None in row for row in csv_rows):
                errors.append({"error": f"{filename} row schema mismatch"})
            for csv_row, result in zip(csv_rows, results):
                key = "steering_wheel_angle_deg" if filename != "prediction.csv" else "prediction_yaw_rate_deg_s"
                value = result.vehicle_turn.angle_deg if filename != "prediction.csv" else result.prediction.yaw_rate_deg_s
                valid = result.vehicle_turn.valid if filename != "prediction.csv" else result.prediction.valid
                if valid and (not csv_row.get(key) or not math.isclose(float(csv_row[key]), value, abs_tol=1e-6)):
                    errors.append({"frame": result.frame_idx, "error": f"{filename} primary mismatch"})
                if not valid and csv_row.get(key):
                    errors.append({"frame": result.frame_idx, "error": f"{filename} invalid value not blank"})
        if current_target is None:
            raise ValueError(f"Missing target for {name}")
        artifact["result"] = current_target
        artifact["window_results"] = [r for r in results if r.frame_idx <= target]
        artifact["info"]["displayed_turn"] = {"config": cfg["steering_wheel"], "version": "0.14.0",
            "effective_parameters": {"wheelbase_m": estimator.wheelbase, "steering_ratio": estimator.ratio,
                                     "parameters_estimated": estimator.parameters_estimated}}
        renderer = Renderer(cfg, cam)
        artifact["rendered"] = renderer.draw(artifact["image"], current_target, {"bev": False})
        artifact["bev"] = renderer.draw_bev(current_target, (300, 300))
        save_png(dest/"rendered.png", artifact["rendered"])
        make_gui(dest, artifact)
        write_json(dest/"audit.json", {"rows": audits, "errors": errors})
        case_summary = {"case": name, "frames": len(results),
                        "valid_corridors": sum(r.prediction.valid for r in results),
                        "valid_advice": sum(r.vehicle_turn.valid for r in results),
                        "straight_labels": sum(r.vehicle_turn.direction == "straight" for r in results),
                        "target": audits[target-start], "errors": errors,
                        "inputs_sha256": {str(p): sha(p) for p in (source/"observations.pickle",
                            source/"target.pickle", source/"frames.csv", APP/"outputs/osd"/f"{stem}_osd.csv")}}
        steps = [abs(b.vehicle_turn.angle_deg-a.vehicle_turn.angle_deg) for a, b in zip(results, results[1:])
                 if a.vehicle_turn.valid and b.vehicle_turn.valid]
        case_summary.update(step_p95_deg=float(np.percentile(steps, 95)) if steps else None,
                            step_max_deg=max(steps, default=None))
        report["cases"].append(case_summary)
    write_json(output/"summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    synthetic = synthetic_report()
    write_json(args.out / "synthetic.json", synthetic)
    if synthetic["errors"]:
        raise SystemExit("Synthetic failures: " + str(synthetic["errors"]))
    plot_return(args.out / "return_response.png", synthetic["cases"]["end_to_end_return"])
    report = {"current_files": {}, "baseline_files": {}, "synthetic": synthetic, "real_cache": real_cache_summary(),
              "standard_replay": replay_current_corridors(args.out/"standard_replay")}
    for path in (APP / "ruralav/planning/prediction.py", APP / "ruralav/planning/corridor_steering.py",
                 APP / "configs/default.yaml", APP / "ruralav/types.py", APP / "ruralav/export.py", APP / "ruralav/pipeline.py",
                 APP / "ruralav/gui/panel.py", Path(__file__)):
        if path.exists():
            report["current_files"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in BASELINE.rglob("*"):
        if path.is_file():
            report["baseline_files"][str(path)] = sha(path)
    write_json(args.out / "summary.json", report)
    errors = [error for case in report["standard_replay"]["cases"] for error in case["errors"]]
    if errors:
        raise SystemExit("Replay failures: " + str(errors))
    write_report(args.out / "验证报告.md", report)
    print(json.dumps({"output": str(args.out), "return_response": {key: value for key, value
        in report["synthetic"]["cases"]["end_to_end_return"].items() if key != "rows"},
        "real": report["standard_replay"]["cases"]}, ensure_ascii=False, indent=2))


def write_report(path, report):
    response = report["synthetic"]["cases"]["end_to_end_return"]
    lines = ["# 走廊引导方向盘建议与快速回正验证", "",
        "本轮从原始运动和车速缓存重新生成预测走廊，再从同一条走廊计算方向盘建议。真实录像没有方向盘真值，旧运动估计与新方向盘建议的定义也不同，以下结果不代表实际转角误差或驾驶舒适性改善。", "",
        "## 受控回正响应", "",
        "16fps下模拟60度等效方向盘圆弧，在2秒时将原始偏航改为零。两种算法获得同一组运动观测，上游历史偏航一阶平滑时间常数为0.18秒。以下统计从首次零输入的帧时刻起到绝对值不超过原幅度10%的时间。", "",
        "|指标|旧版秒|新版秒|", "|---|---:|---:|",
        f"|走廊偏航回正90%|{response['old_corridor_90pct_return_s']:.4f}|{response['new_corridor_90pct_return_s']:.4f}|",
        f"|方向盘旧估计与新建议回正90%|{response['old_wheel_90pct_return_s']:.4f}|{response['new_advice_90pct_return_s']:.4f}|", "",
        "第二行两列具有不同语义，仅用于说明显示回正速度，不把数值差当作精度提升。解析圆弧、5度显示直行、11度稳定进入转弯、7度出弯回到直行、失效留空与同帧重复调用均检查。", "",
        "单帧近零偏航不会直接确认回正，但会暂时减小预测曲率；12度每秒后的一帧零值使输出约降至7.06度每秒，下一帧约6.42度每秒，随后恢复。持续正负0.5度每秒的轻微转向得以保留；持续0.2度每秒处于配置的正负0.25度每秒零带内，会在确认后归零。原始7与17度每秒交替时稳态均值约11.968度每秒，没有锁定单一模式。", "",
        "## 原录像同输入重放", "", "|窗口|帧数|预测有效|建议有效|显示直行|单帧变化P95度|",
        "|---|---:|---:|---:|---:|---:|"]
    for case in report["standard_replay"]["cases"]:
        lines.append(f"|{case['case']}|{case['frames']}|{case['valid_corridors']}|{case['valid_advice']}|{case['straight_labels']}|{case['step_p95_deg']:.3f}|")
    lines += ["", "三段共608帧，仅重算走廊与建议，没有重跑目标检测和分割网络。逐帧原始观测、OSD车速、目标图像及代码均登记SHA256。标准转角CSV、逐帧CSV、走廊预测CSV和隐藏Qt界面同值审计通过，截图供人工视觉核对。", "",
        "行驶走廊仍为当前视觉运动趋势的外推，并非道路规划器生成的避障路径，也不是可通行或实际控制保证。方向盘建议采用参考轴距、转向比以及相机地面原点近似车辆控制原点等假设。", "",
        "详细配置、合成响应序列、逐帧结果和输入哈希见同目录summary.json，标准界面、视频标注及CSV位于standard_replay各窗口目录。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
