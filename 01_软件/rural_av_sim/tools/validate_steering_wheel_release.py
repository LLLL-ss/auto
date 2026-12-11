"""Verify the steering-wheel model and replay the reported bend and holdouts.

The real-video values use the configured vehicle parameters. The shipped
2.7 m wheelbase / 15:1 ratio are explicitly passenger-car assumptions, not
measurements of the recorded vehicles. Availability and smoothness do not
establish physical steering-wheel accuracy. No CAN/steering ground truth is
available for these clips. The old road heading has a different definition.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
import gc
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.types import VisualMotion

ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/方向盘转角识别_v0.12.0_20261108"
CASES = {
    "reported": ("云E29415_1", 480, 736, 544),
    "sharp_bend": ("云E29729_2", 1696, 1984, 1840),
    "straight": ("云E29729_1", 5606, 5670, 5669),
}
LIMITATION = (
    "No measured steering-wheel/CAN/IMU ground truth. Real-video steering-wheel "
    "angles use passenger-car parameter assumptions (not the recorded vehicle's "
    "measured calibration). Availability/jitter are engineering diagnostics; "
    "old road-preview heading and new steering-wheel angle are different physical "
    "quantities and their numerical difference is not an accuracy metric."
)


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def motion(rate, valid=True):
    return VisualMotion(valid=valid, direction="left" if rate > 0 else "right" if rate < 0 else "straight",
                        yaw_rate_deg_s=rate, raw_yaw_rate_deg_s=rate,
                        sd_rate_deg_s=.05, confidence=.95, n_tracks=150,
                        n_inliers=120, observation_dt_s=1. / 16.)


def synthetic_checks(estimator_class):
    """Known synthetic inputs test the inverse bicycle equation, not a car."""
    cfg = load_config(overrides={"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
        "sensor_csv": None, "model_startup_window_s": 0.}})
    cases = []
    for speed in (5., 10., 15.):
        for target in (0., -180., -90., -45., -10., 10., 45., 90., 180.):
            rate = math.degrees(speed / 2.7 * math.tan(math.radians(target / 15.)))
            estimator = estimator_class(cfg, "synthetic.mp4")
            values = [estimator.update(motion(rate), k / 16., speed, "sensor")
                      for k in range(32)]
            last = values[-1]
            raw_error = abs(last.raw_angle_deg - target) if last.valid else math.inf
            error = abs(last.angle_deg - target) if last.valid else math.inf
            cases.append({"speed_mps": speed, "known_angle_deg": target,
                          "known_yaw_rate_deg_s": rate, "valid": last.valid,
                          "raw_error_deg": raw_error, "filtered_error_deg": error})
    default_missing = estimator_class({"steering_wheel": {
        "wheelbase_m": None, "steering_ratio": None}}, "synthetic.mp4")
    missing = default_missing.update(motion(5.), 0., 10., "sensor")
    est = estimator_class(cfg, "synthetic.mp4")
    initial = est.update(motion(5.), 0., 10., "sensor")
    invalid = est.update(motion(5., valid=False), 1. / 16., 10., "sensor")
    recovered = est.update(motion(5.), 2. / 16., 10., "sensor")
    low_speed = est.update(motion(5.), 3. / 16., 0., "sensor")
    no_speed = est.update(motion(5.), 4. / 16., math.nan, "unavailable")
    errors = []
    if any(not c["valid"] or c["raw_error_deg"] > 1e-6 or c["filtered_error_deg"] > .05
           for c in cases):
        errors.append("Known constant synthetic steering angles do not match the bicycle equation")
    if missing.valid or math.isfinite(missing.angle_deg):
        errors.append("Missing vehicle parameters must leave the angle empty")
    if not initial.valid or invalid.valid or math.isfinite(invalid.angle_deg) or not recovered.valid:
        errors.append("Motion dropout/recovery contract failed")
    if low_speed.valid or no_speed.valid:
        errors.append("Stationary/unknown-speed inverse steering must be unavailable")
    return {"scope": "Analytic inverse-bicycle checks with known synthetic vehicle parameters; startup disabled explicitly to isolate the equation and immediate dropout contract. Default startup is evaluated separately by robustness comparison and unit tests.",
            "cases": cases, "missing_parameters": asdict(missing),
            "dropout_valid": invalid.valid, "immediate_recovery_valid": recovered.valid,
            "low_speed_valid": low_speed.valid, "missing_speed_valid": no_speed.valid,
            "errors": errors}


def angle_summary(rows, prefix):
    key = f"{prefix}_angle_deg"
    valid = [r for r in rows if r[f"{prefix}_valid"] and math.isfinite(r[key])]
    changes = [abs(b[key] - a[key]) for a, b in zip(rows, rows[1:])
               if a[f"{prefix}_valid"] and b[f"{prefix}_valid"]]
    longest = current = 0
    for row in rows:
        current = 0 if row[f"{prefix}_valid"] else current + 1
        longest = max(longest, current)
    angles = [r[key] for r in valid]
    return {"valid_frames": len(valid), "valid_ratio": len(valid) / max(1, len(rows)),
            "angle_min_deg": min(angles, default=None), "angle_max_deg": max(angles, default=None),
            "adjacent_step_p95_deg": float(np.percentile(changes, 95)) if changes else None,
            "max_adjacent_step_deg": max(changes, default=None),
            "longest_unavailable_run_frames": longest,
            "status_counts": dict(Counter(r[f"{prefix}_status"] for r in rows))}


def observation(result, turn, old, speed, speed_source):
    return {"frame": result.frame_idx, "t_s": result.t_s,
            "wheel_valid": turn.valid, "wheel_angle_deg": turn.angle_deg,
            "wheel_raw_angle_deg": turn.raw_angle_deg,
            "wheel_source": turn.source, "wheel_status": turn.status,
            "wheel_definition": turn.definition, "wheel_note": turn.note,
            "wheel_confidence": turn.confidence,
            "uncertainty_deg": getattr(turn, "uncertainty_deg", math.nan),
            "road_valid": old.valid, "road_angle_deg": old.angle_deg,
            "road_raw_angle_deg": old.raw_angle_deg, "road_status": old.status,
            "road_source": old.source, "road_definition": old.definition,
            "motion_valid": result.motion.valid,
            "motion_confidence": result.motion.confidence,
            "motion_tracks": result.motion.n_tracks,
            "motion_inliers": result.motion.n_inliers,
            "observation_dt_s": result.motion.observation_dt_s,
            "raw_yaw_rate_deg_s": result.motion.raw_yaw_rate_deg_s,
            "filtered_yaw_rate_deg_s": result.motion.yaw_rate_deg_s,
            "sd_yaw_rate_deg_s": result.motion.sd_rate_deg_s,
            "speed_mps": speed, "speed_source": speed_source,
            "road_geometry_status": result.road.status,
            "pipeline_ms": result.timing_ms.get("pipeline")}


def save_observations(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{key: "" if isinstance(value, float) and not math.isfinite(value) else value
                          for key, value in row.items()} for row in rows])


def audit_exports(case_dir, rows):
    errors = []
    for filename, angle_key, valid_key in (
            ("frames.csv", "vehicle_turn_angle_deg", "vehicle_turn_valid"),
            ("steering.csv", "vehicle_turn_angle_deg", "valid")):
        with (case_dir / filename).open(encoding="utf-8-sig", newline="") as stream:
            exported = list(csv.DictReader(stream))
        if len(exported) != len(rows):
            errors.append({"file": filename, "problem": "row count differs from observations"})
        for record, observed in zip(exported, rows):
            same = int(record["frame"]) == observed["frame"]
            same &= int(record[valid_key]) == int(observed["wheel_valid"])
            same &= record["turn_angle_definition"] == observed["wheel_definition"]
            same &= record["turn_angle_source"] == observed["wheel_source"]
            if observed["wheel_valid"]:
                same &= abs(float(record[angle_key]) - observed["wheel_angle_deg"]) <= 1e-6
                same &= abs(float(record["steering_wheel_angle_deg"]) - observed["wheel_angle_deg"]) <= 1e-6
            else:
                same &= record[angle_key] == record["steering_wheel_angle_deg"] == ""
            if not same:
                errors.append({"file": filename, "frame": observed["frame"],
                               "problem": "primary angle/source/validity differs from observations"})
    write_json(case_dir / "export_audit.json", {"frames": len(rows), "errors": errors})
    return errors


def summarize(name, rows, cfg, fps, elapsed, errors):
    stem, start, end, target = CASES[name]
    raw_steps = [abs(b["wheel_raw_angle_deg"] - a["wheel_raw_angle_deg"])
                 for a, b in zip(rows, rows[1:])
                 if a["wheel_valid"] and b["wheel_valid"]]
    summary = {"case": name, "video": stem, "start_frame": start, "end_frame_exclusive": end,
               "frames": len(rows), "fps": fps,
               "parameters": clean(cfg.get("steering_wheel", {})),
               "wheel_model": angle_summary(rows, "wheel"),
               "old_road_heading": angle_summary(rows, "road"),
               "motion_valid_frames": sum(r["motion_valid"] for r in rows),
               "raw_model_adjacent_step_p95_deg": float(np.percentile(raw_steps, 95)) if raw_steps else None,
               "target": next((r for r in rows if r["frame"] == target), None),
               "contract_errors": errors, "elapsed_s": elapsed, "limitation": LIMITATION}
    raw_p95 = summary["raw_model_adjacent_step_p95_deg"]
    smooth_p95 = summary["wheel_model"]["adjacent_step_p95_deg"]
    summary["adjacent_step_p95_reduction_fraction"] = (
        1. - smooth_p95 / raw_p95 if raw_p95 and smooth_p95 is not None else None)
    return summary


def make_gui(case_dir, artifact):
    """Capture the real panel and graph using the same saved frame result."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFontDatabase
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow
    from ruralav.gui.worker import to_qimage

    app = QApplication.instance() or QApplication([])
    # Headless Qt on this host may expose no system font families. Register
    # the same installed font explicitly for review screenshots only.
    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1600, 1000)
    result = artifact["result"]
    try:
        window.setWindowTitle(f"{artifact['video_name']} · 方向盘转角验证（家用车参数假设）")
        window.panel.set_info(artifact["info"])
        window.view.set_image(to_qimage(artifact["rendered"]))
        window.panel.update_result({"result": result, "bev": to_qimage(artifact["bev"]),
                                   "proc_ms": result.timing_ms.get("pipeline", 0.),
                                   "fps": artifact["fps"]})
        window.plot.fps = artifact["fps"]
        for sample in artifact["window_results"]:
            window.plot.add(sample)
        window.slider.setRange(0, artifact["frame_count"] - 1)
        window.slider.setValue(result.frame_idx)
        seconds, duration = int(result.t_s), int(artifact["frame_count"] / artifact["fps"])
        window.time_label.setText(f"{seconds//60:02d}:{seconds%60:02d} / "
                                 f"{duration//60:02d}:{duration%60:02d}  帧 {result.frame_idx}")
        window.show()
        for _ in range(4):
            app.processEvents()
        if not window.grab().save(str(case_dir / "gui.png")):
            raise IOError("Cannot save hidden Qt window screenshot")
        audit = {"frame": result.frame_idx, "primary_label": window.panel.labels["turn"].text(),
                 "primary_text": window.panel.vals["turn"].text(),
                 "dial_angle_deg": window.panel.dial.angle,
                 "direction_text": window.panel.dir_label.text(),
                 "status_text": window.panel.vals["status"].text(),
                 "curve_label": window.plot.SERIES[0][1],
                 "curve_target": window.plot.data[result.frame_idx],
                 "curve_current_frame": window.plot.cur,
                 "future_samples_in_curve": sum(index > result.frame_idx for index in window.plot.data),
                 "registered_font_families": QFontDatabase.applicationFontFamilies(font_id),
                 "limitation": LIMITATION}
        assert window.plot.cur == result.frame_idx
        assert audit["future_samples_in_curve"] == 0
        assert window.panel.vals["turn"].text() == (
            f"{result.vehicle_turn.angle_deg:+.2f}°" if result.vehicle_turn.valid else "—")
        write_json(case_dir / "gui_audit.json", audit)
    finally:
        window.close()
        app.processEvents()


def replay_case(name, output, estimator_class, gui=True):
    # Imported after the synthetic checks so a failed contract does not start models.
    from ruralav.export import FrameCSV, SteeringCSV
    from ruralav.pipeline import Pipeline
    from ruralav.planning.road_preview import RoadPreviewEstimator
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer

    stem, start, end, target = CASES[name]
    video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
    case_dir = output / name
    case_dir.mkdir(parents=True, exist_ok=True)
    source = VideoSource(video)
    pipe = Pipeline(load_config(), video, source.width, source.height)
    estimator = estimator_class(pipe.cfg, video, pipe.vehicle)
    old_estimator = RoadPreviewEstimator(pipe.cfg, pipe.cam, pipe.selfcal)
    renderer = Renderer(pipe.cfg, pipe.cam)
    rows, errors, results = [], [], []
    fcsv, scsv = FrameCSV(case_dir / "frames.csv", 12), SteeringCSV(case_dir / "steering.csv")
    started = time.perf_counter()
    source.seek(start)
    artifact = None
    try:
        while source.next_idx < end:
            idx, image = source.read()
            if image is None:
                break
            result = pipe.process(idx, source.time_of(idx), image)
            speed, speed_source = pipe.speed.observed_at(result.t_s)
            turn = estimator.update(result.motion, result.t_s, speed, speed_source,
                                    speed_observation_key=pipe.speed.observation_key_at(result.t_s))
            # Both estimates consume this frame's observations; neither is truth.
            old = result.road_turn if result.road_turn is not None else old_estimator.update(
                result.road, result.t_s, speed)
            if not hasattr(result, "steering_wheel_turn"):
                errors.append({"frame": idx, "problem": "Pipeline lacks steering_wheel_turn integration"})
            native = result.vehicle_turn
            if (native.valid != turn.valid or native.source != turn.source
                    or not np.isclose(native.angle_deg, turn.angle_deg, equal_nan=True)):
                errors.append({"frame": idx, "problem": "Pipeline and standalone steering estimates differ"})
            if turn.valid != math.isfinite(turn.angle_deg):
                errors.append({"frame": idx, "problem": "valid/finite primary steering contract failed"})
            if turn.valid and not turn.source.startswith("steering_wheel_"):
                errors.append({"frame": idx, "problem": "primary angle source is not steering wheel"})
            if turn.valid and result.vehicle_turn != turn:
                errors.append({"frame": idx, "problem": "display primary differs from the steering wheel estimate"})
            row = observation(result, turn, old, speed, speed_source)
            rows.append(row)
            fcsv.write(result, result.timing_ms)
            scsv.write(result)
            # Keep only the light primary observations for the GUI curve.
            results.append(replace(result, road_mask=None, corridor_px=None,
                                   obstacles=[], road=type(result.road)()))
            if idx == target:
                rendered = renderer.draw(image, result, {"bev": False})
                bev = renderer.draw_bev(result, (300, 300))
                save_png(case_dir / "raw.png", image)
                save_png(case_dir / "rendered.png", rendered)
                artifact = {"result": result, "image": image, "rendered": rendered,
                            "bev": bev, "info": pipe.describe(), "fps": source.fps,
                            "frame_count": source.frame_count, "video_name": video.name}
            if len(rows) % 64 == 0:
                print(f"{name}: {len(rows)}/{end-start} frames", flush=True)
        if artifact:
            with (case_dir / "observations.pickle").open("wb") as stream:
                pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
            artifact["window_results"] = [sample for sample in results if sample.frame_idx <= target]
            with (case_dir / "target.pickle").open("wb") as stream:
                pickle.dump(artifact, stream, protocol=pickle.HIGHEST_PROTOCOL)
            if gui:
                make_gui(case_dir, artifact)
        save_observations(case_dir / "observations.csv", rows)
    finally:
        fcsv.close()
        scsv.close()
        source.close()
    if len(rows) != end-start:
        errors.append({"problem": "incomplete requested window"})
    errors.extend(audit_exports(case_dir, rows))
    summary = summarize(name, rows, pipe.cfg, source.fps, time.perf_counter() - started, errors)
    write_json(case_dir / "summary.json", summary)
    del pipe, renderer, results, artifact
    gc.collect()
    return summary


def replay_observations(name, original, output, estimator_class, gui=True):
    """Recompute only steering from this task's saved current-frame observations.

    No network, image flow, road geometry, or OSD extraction runs again. Original
    non-steering columns are preserved rather than regenerated from light records.
    """
    from ruralav.export import (SteeringCSV, TURN_REFERENCE_COLUMNS, WHEEL_COLUMNS,
                                _num, _turn_reference_row, _wheel_row)
    from ruralav.speed import SpeedSource
    from ruralav.viz.render import Renderer

    stem, start, end, target = CASES[name]
    video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
    source_dir, case_dir = original / name, output / name
    case_dir.mkdir(parents=True, exist_ok=True)
    with (source_dir / "target.pickle").open("rb") as stream:
        artifact = pickle.load(stream)
    cache_path = source_dir / "observations.pickle"
    if cache_path.exists():
        with cache_path.open("rb") as stream:
            cached = pickle.load(stream)
    else:
        cached = artifact["window_results"]
    if len(cached) != end - start:
        raise ValueError(f"{name}: cache must contain all {end-start} observations, found {len(cached)}")
    with (source_dir / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        frame_reader = csv.DictReader(stream)
        columns, frame_rows = frame_reader.fieldnames, list(frame_reader)
    # Older preserved caches predate later steering audit fields. Retain every
    # original column and append the current wheel/reference schema explicitly.
    columns = list(columns)
    for column in (*TURN_REFERENCE_COLUMNS, *WHEEL_COLUMNS):
        if column not in columns:
            columns.append(column)
    with (source_dir / "observations.csv").open(encoding="utf-8-sig", newline="") as stream:
        previous_observations = {int(r["frame"]): r for r in csv.DictReader(stream)}
    cfg = load_config()
    estimator, speed = estimator_class(cfg, video), SpeedSource(cfg, video)
    rows, results, errors = [], [], []
    started = time.perf_counter()
    scsv = SteeringCSV(case_dir / "steering.csv")
    try:
        for index, saved in enumerate(cached):
            current_speed, speed_source = speed.observed_at(saved.t_s)
            turn = estimator.update(saved.motion, saved.t_s, current_speed, speed_source,
                                    speed_observation_key=speed.observation_key_at(saved.t_s))
            result = replace(saved, steering_wheel_turn=turn)
            results.append(result)
            old = result.road_turn
            row = observation(result, turn, old, current_speed, speed_source)
            # The light replay records intentionally omit geometry arrays.
            row["road_geometry_status"] = previous_observations[result.frame_idx]["road_geometry_status"]
            rows.append(row)
            if turn.valid != math.isfinite(turn.angle_deg):
                errors.append({"frame": result.frame_idx, "problem": "valid/finite primary contract failed"})
            if turn.valid and not turn.source.startswith("steering_wheel_"):
                errors.append({"frame": result.frame_idx, "problem": "invalid steering-wheel source"})
            scsv.write(result)
            frame_row = frame_rows[index]
            assert int(frame_row["frame"]) == result.frame_idx
            frame_row.update(vehicle_turn_angle_deg=_num(turn.angle_deg, 6),
                             vehicle_turn_valid=int(turn.valid),
                             vehicle_turn_confidence=_num(turn.confidence, 3),
                             vehicle_turn_direction=turn.direction,
                             turn_angle_definition=turn.definition)
            frame_row.update(dict(zip(TURN_REFERENCE_COLUMNS, _turn_reference_row(result))))
            frame_row.update(dict(zip(WHEEL_COLUMNS, _wheel_row(result))))
            if result.frame_idx == target:
                artifact["result"] = replace(artifact["result"], steering_wheel_turn=turn)
    finally:
        scsv.close()
    with (case_dir / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(frame_rows)
    save_observations(case_dir / "observations.csv", rows)
    errors.extend(audit_exports(case_dir, rows))
    with (case_dir / "observations.pickle").open("wb") as stream:
        pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
    artifact["window_results"] = [result for result in results if result.frame_idx <= target]
    artifact["info"]["displayed_turn"]["config"] = cfg.get("steering_wheel", {})
    renderer = Renderer(cfg)
    artifact["rendered"] = renderer.draw(artifact["image"], artifact["result"], {"bev": False})
    artifact["bev"] = renderer.draw_bev(artifact["result"], (300, 300))
    save_png(case_dir / "rendered.png", artifact["rendered"])
    shutil.copyfile(source_dir / "raw.png", case_dir / "raw.png")
    with (case_dir / "target.pickle").open("wb") as stream:
        pickle.dump(artifact, stream, protocol=pickle.HIGHEST_PROTOCOL)
    if gui:
        make_gui(case_dir, artifact)
    summary = summarize(name, rows, cfg, artifact["fps"], time.perf_counter() - started, errors)
    summary["validation_mode"] = "Steering-only replay of identical saved current-frame visual motion and causal OSD; no GPU rerun"
    summary["observation_source"] = str(source_dir / "target.pickle")
    summary["unchanged_non_steering_frame_columns"] = True
    write_json(case_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--replay-existing", type=Path,
                        help="Recompute steering from this task's saved real-video observations")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from ruralav.planning.steering_wheel import SteeringWheelEstimator
    cv2.setNumThreads(4)
    synthetic = synthetic_checks(SteeringWheelEstimator)
    write_json(args.out / "synthetic.json", synthetic)
    if synthetic["errors"]:
        raise SystemExit("Synthetic steering contracts failed; inspect synthetic.json")
    print(f"Synthetic checks passed: {len(synthetic['cases'])} analytic cases", flush=True)
    if args.synthetic_only:
        return
    summaries = []
    for name in args.case or CASES:
        if args.replay_existing:
            if args.replay_existing.resolve() == args.out.resolve():
                raise ValueError("Replay output must differ from the preserved input directory")
            summary = replay_observations(name, args.replay_existing, args.out,
                                          SteeringWheelEstimator, not args.no_gui)
        else:
            summary = replay_case(name, args.out, SteeringWheelEstimator, not args.no_gui)
        summaries.append(summary)
        write_json(args.out / "summary.json", {"cases": summaries, "limitation": LIMITATION})
        print(json.dumps(clean(summary), ensure_ascii=False, allow_nan=False), flush=True)
    if any(case["contract_errors"] for case in summaries):
        raise SystemExit("Real-video contracts failed; inspect summary.json")


if __name__ == "__main__":
    main()
