"""Paired low-speed corridor/steering checks on frozen, causal video windows.

Availability and projection are engineering checks, not steering truth. Each
mode must run in its own process; original speed/scale/time forecasts are kept.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import fields, is_dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import validate_distance_corridor_release as common

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/低速走廊与转角修复_v0.17.0_20261109"
BASELINE = RECORD / "修改前_v0.16.0"
CASES = (
    ("reported_slow_approach", "云E29415_1", 4560, 4896, 4814),
    ("reported_exit", "云E29415_1", 4896, 5056, 4960),
    ("early_bend", "云E29415_1", 944, 1088, 1027),
    ("normal_oncoming", "云E29415_1", 720, 880, 800),
    ("stop_29415_2", "云E29415_2", 5808, 5904, 5864),
    ("restart_29415_2", "云E29415_2", 6272, 6400, 6312),
    ("creep_29729_1", "云E29729_1", 14064, 14256, 14144),
    ("slow_other_stop", "云E29729_2", 15136, 15264, 15192),
    ("slow_other_restart", "云E29729_2", 15712, 15840, 15768),
    ("sharp_bend", "云E29729_2", 1760, 1952, 1832),
)
SOURCE_FILES = (*common.SOURCE_FILES, "ruralav/export.py", "ruralav/viz/render.py", "ruralav/gui/panel.py")
LIMITATION = ("Development-video availability, projection and continuity checks only. No synchronized "
              "steering/trajectory truth. Spatial preview must remain distinct from finite-time displacement.")
clean, finite, write_json, write_csv = common.clean, common.finite, common.write_json, common.write_csv
save_png, quantiles, sha = common.save_png, common.quantiles, common.sha


def scalar_fields(value):
    """Capture added scalar provenance automatically, without large dataclass copies."""
    if value is None:
        return {}
    names = [field.name for field in fields(value)] if is_dataclass(value) else vars(value)
    return clean({name: getattr(value, name) for name in names
                  if getattr(value, name) is None or isinstance(getattr(value, name), (str, bool, int, float, np.generic))})


def geometry_summary(road):
    summary = scalar_fields(road)
    summary["geometry_source"] = road.geometry_source
    summary["conf_parts"] = clean(road.conf_parts)
    for name in ("ref_ground", "center_ground", "ref_px", "center_px", "visible_edge_px"):
        value = getattr(road, name, None)
        summary[name] = clean(value)
    path_camera = getattr(road, "path_camera", None)
    if path_camera is not None:
        summary["path_camera"] = common.camera_state(path_camera)
    return summary


def row_from_result(result, pipe):
    import cv2
    motion, prediction, turn = result.motion, result.prediction, result.vehicle_turn
    corridor = result.corridor_px
    area = abs(cv2.contourArea(np.asarray(corridor, np.float32))) if corridor is not None else 0.
    displayed = getattr(result, "displayed_corridor_px", corridor)
    displayed_area = abs(cv2.contourArea(np.asarray(displayed, np.float32))) if displayed is not None else 0.
    bottom_x, bottom_y = pipe.cam.image_to_ground(
        [pipe.W*.1, pipe.W*.5, pipe.W*.9], [pipe.H-1.]*3)
    bottom_ground_m = np.column_stack((bottom_x, bottom_y))*pipe.predictor.scale
    row = common.row_from_result(result, pipe.cam)
    row.update(motion=scalar_fields(motion), prediction=scalar_fields(prediction),
               steering=scalar_fields(turn), road=geometry_summary(result.road),
               prediction_center_ground_m=clean(prediction.center_ground),
               prediction_polygon_ground_m=clean(prediction.polygon_ground),
               corridor_preview_ground_m=clean(getattr(prediction, "corridor_preview_ground", None)),
               corridor_preview_px=clean(getattr(prediction, "corridor_preview_px", None)),
               time_corridor_available=corridor is not None,
               displayed_corridor_available=displayed is not None,
               displayed_corridor_px=clean(displayed),
               displayed_corridor_source=getattr(result, "displayed_corridor_source", "time_prediction" if corridor is not None else "unavailable"),
               corridor_area_px2=area, bottom_visible_ground_m=clean(bottom_ground_m),
               displayed_corridor_area_px2=displayed_area,
               nearest_bottom_visible_forward_m=float(np.nanmin(bottom_ground_m[:, 0]))
               if np.isfinite(bottom_ground_m[:, 0]).any() else None,
               speed_observation_key=pipe.speed.observation_key_at(result.t_s),
               speed_observation_age_s=(result.t_s-pipe.speed.observation_key_at(result.t_s)
                   if pipe.speed.observation_key_at(result.t_s) is not None else None),
               raw_speed_source=pipe.speed.observed_at(result.t_s)[1],
               raw_observed_speed_mps=pipe.speed.observed_at(result.t_s)[0])
    # Dynamic flattening makes new uncertainty and display provenance searchable.
    for prefix, values in (("motion", row["motion"]), ("prediction", row["prediction"]), ("steering", row["steering"])):
        for key, value in values.items():
            row.setdefault(f"{prefix}_{key}", value)
    return clean(row)


def metrics(rows):
    # Older partial batches written before display-only fields were added
    # contained no preview; their displayed band equals the time band.
    for row in rows:
        row.setdefault("time_corridor_available", row["corridor_available"])
        row.setdefault("displayed_corridor_available", row["corridor_available"])
        row.setdefault("displayed_corridor_area_px2", row.get("corridor_area_px2", 0.))
        row.setdefault("displayed_corridor_source", "time_prediction" if row["corridor_available"] else "unavailable")
    result = common.metrics(rows)
    result.update(steering_invalid_reasons=dict(Counter(r["steering_note"] for r in rows if not r["steering_valid"])),
                  longest_corridor_missing_frames=common.longest_missing(rows, "corridor_available"),
                  corridor_area_px2=quantiles([r["corridor_area_px2"] for r in rows if r["corridor_available"]]),
                  low_speed_frames=sum(finite(r["raw_observed_speed_mps"]) and 0 < r["raw_observed_speed_mps"] <= 2. for r in rows),
                  stopped_frames=sum(finite(r["raw_observed_speed_mps"]) and r["raw_observed_speed_mps"] <= .05 for r in rows))
    result.update(time_corridor_available=sum(r["time_corridor_available"] for r in rows),
                  displayed_corridor_available=sum(r["displayed_corridor_available"] for r in rows),
                  preview_only_frames=sum(r["displayed_corridor_available"] and not r["time_corridor_available"] for r in rows),
                  displayed_corridor_area_px2=quantiles([r["displayed_corridor_area_px2"] for r in rows if r["displayed_corridor_available"]]),
                  longest_displayed_corridor_missing_frames=common.longest_missing(rows, "displayed_corridor_available"))
    for label, predicate in (
        ("stopped", lambda speed: speed <= .05),
        ("creeping", lambda speed: .05 < speed <= .6),
        ("slow", lambda speed: .6 < speed <= 2.),
        ("normal", lambda speed: speed > 2.)):
        subset = [row for row in rows if finite(row["raw_observed_speed_mps"]) and predicate(row["raw_observed_speed_mps"])]
        result[label] = {"frames": len(subset), "steering_valid": sum(r["steering_valid"] for r in subset),
                         "corridor_available": sum(r["corridor_available"] for r in subset),
                         "displayed_corridor_available": sum(r["displayed_corridor_available"] for r in subset)}
    result["display_sources"] = dict(Counter(r["displayed_corridor_source"] for r in rows))
    return result


def check_exports(destination, rows):
    """Check row cardinality, causal speeds, values and provenance against results."""
    for filename in ("frames.csv", "prediction.csv", "steering.csv"):
        with (destination/filename).open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert len(saved) == len(rows) and all(None not in row for row in saved), filename
        for actual, expected in zip(saved, rows):
            assert int(actual["frame"]) == expected["frame"]
            if filename != "steering.csv":
                assert int(actual["prediction_valid"]) == int(expected["prediction_valid"])
                assert actual["prediction_source"] == expected["prediction_source"]
                for column, key in (("prediction_forward_m", "prediction_forward_m"),
                                    ("prediction_left_m", "prediction_left_m"),
                                    ("prediction_speed_mps", "prediction_speed_mps"),
                                    ("prediction_horizon_s", "prediction_horizon_s")):
                    if finite(expected[key]):
                        assert math.isclose(float(actual[column]), expected[key], abs_tol=1e-6), (filename, column)
                    else:
                        assert actual[column] == ""
                for field, value in expected["prediction"].items():
                    column = "prediction_"+field
                    if field.startswith("corridor_preview_") and field in actual:
                        column = field
                    if column in actual and isinstance(value, (bool, str)):
                        assert actual[column] == (str(int(value)) if isinstance(value, bool) else value), column
            if filename != "prediction.csv":
                assert int(actual["steering_wheel_valid"]) == int(expected["steering_valid"])
                if expected["steering_valid"]:
                    assert math.isclose(float(actual["steering_wheel_angle_deg"]), expected["steering_angle_deg"], abs_tol=1e-6)
                else:
                    assert actual["steering_wheel_angle_deg"] == ""
    return {"files_checked": 3, "rows_checked": len(rows)*3, "validity_numeric_provenance_consistent": True}


def run_case(pipe, source, renderer, case, destination):
    from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV, ObstacleCSV
    name, stem, start, end, target = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset(); source.seek(start)
    writers = [FrameCSV(destination/"frames.csv", 12), PredictionCSV(destination/"prediction.csv"),
               SteeringCSV(destination/"steering.csv"), ObstacleCSV(destination/"obstacles.csv")]
    write_json(destination/"context.json", {"case": case, "config": pipe.cfg, "selfcal": pipe.selfcal,
               "calibration": pipe.calib, "pipeline_description": pipe.describe()})
    rows, recent, event_count, save_until = [], deque(maxlen=3), 0, -1
    try:
        for index in range(start, end):
            frame, pixels = source.read()
            assert frame == index and pixels is not None
            original = pixels.copy()
            result = pipe.process(frame, source.time_of(frame), pixels)
            assert np.array_equal(original, pixels), "pipeline modified original frame"
            row = row_from_result(result, pipe)
            assert row["steering_valid"] == finite(row["steering_angle_deg"])
            writers[0].write(result, result.timing_ms)
            for writer in writers[1:]:
                writer.write(result)
            changed = rows and any(rows[-1][key] != row[key] for key in ("prediction_valid", "steering_valid", "corridor_available", "displayed_corridor_available"))
            if changed and event_count < 12:
                event_count += 1; save_until = frame+2
                for old_frame, old_pixels, old_result in recent:
                    save_png(destination/"events"/f"frame_{old_frame:06d}.png", renderer.draw(old_pixels, old_result, {"bev": False}))
            if frame <= save_until or abs(frame-target) <= 2:
                rendered = renderer.draw(pixels.copy(), result, {"bev": False})
                save_png(destination/"events"/f"frame_{frame:06d}.png", rendered)
                if frame == target:
                    save_png(destination/"raw.png", pixels); save_png(destination/"rendered.png", rendered)
            recent.append((frame, pixels.copy(), result))
            rows.append(row)
            if (frame-start+1) % 64 == 0:
                print(f"{name}: {frame-start+1}/{end-start}", flush=True)
    finally:
        for writer in writers:
            writer.close()
    write_json(destination/"observations.json", rows); write_csv(destination/"observations.csv", rows)
    stats = metrics(rows)
    stats.update(target=next(r for r in rows if r["frame"] == target), exports=check_exports(destination, rows))
    write_json(destination/"metrics.json", stats)
    return stats


def run(mode, output, selected):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    source_root = BASELINE if mode == "before" else APP
    sys.path.insert(0, str(source_root))
    import ruralav.config as config
    config.DEFAULT_CONFIG = source_root/"configs/default.yaml"
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    hashes = {path: sha(source_root/path) for path in SOURCE_FILES}
    summary_path = output/mode/"summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"cases": {}, "videos": {}}
    report.update(mode=mode, source_root=str(source_root), source_sha256=hashes, limitation=LIMITATION)
    unknown = selected-{case[0] for case in CASES}
    if unknown:
        raise ValueError(f"Unknown cases: {unknown}")
    cases = [case for case in CASES if not selected or case[0] in selected]
    for stem in dict.fromkeys(case[1] for case in cases):
        video = ROOT/"02_原始数据/行车录像"/f"{stem}.mp4"
        source = VideoSource(video)
        report["videos"][stem] = {"path": str(video), "bytes": video.stat().st_size, "fps": source.fps,
                                  "width": source.width, "height": source.height}
        pipe = Pipeline(config.load_config(), video, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        for case in (case for case in cases if case[1] == stem):
            started = time.perf_counter()
            stats = run_case(pipe, source, renderer, case, output/mode/case[0])
            stats.update(wall_s=time.perf_counter()-started, source_sha256=hashes)
            report["cases"][case[0]] = stats; write_json(summary_path, report)
            print(f"DONE {mode} {case[0]}: steering {stats['steering_valid']}/{stats['frames']}; "
                  f"corridor {stats['corridor_available']}/{stats['frames']}; {stats['wall_s']:.1f}s", flush=True)
        source.close(); del source, renderer, pipe; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert hashes == {path: sha(source_root/path) for path in SOURCE_FILES}, "source changed during run"
    write_json(summary_path, report)


def compare(output, selected):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"; plt.rcParams["axes.unicode_minus"] = False
    summaries = [json.loads((output/mode/"summary.json").read_text(encoding="utf-8")) for mode in ("before", "after")]
    names = summaries[0]["cases"].keys() & summaries[1]["cases"].keys()
    report = {"limitation": LIMITATION, "cases": {}}
    for name in sorted(names):
        if selected and name not in selected:
            continue
        versions = [json.loads((output/mode/name/"observations.json").read_text(encoding="utf-8")) for mode in ("before", "after")]
        assert [r["frame"] for r in versions[0]] == [r["frame"] for r in versions[1]]
        stem = next(case[1] for case in CASES if case[0] == name)
        assert summaries[0]["videos"][stem] == summaries[1]["videos"][stem], "video context changed"
        item = {mode: {**summaries[index]["cases"][name], **metrics(versions[index])}
                for index, mode in enumerate(("before", "after"))}
        for key in ("prediction_valid", "steering_valid", "corridor_available", "time_corridor_available", "displayed_corridor_available"):
            item[key+"_changes"] = {"gained": [a["frame"] for a,b in zip(*versions) if not a[key] and b[key]],
                                     "lost": [a["frame"] for a,b in zip(*versions) if a[key] and not b[key]]}
        # Prediction must retain its original finite horizon and causal input;
        # differences remain visible rather than forcing equality after filters change.
        item["common_numeric_angle_frames"] = sum(a["steering_valid"] and b["steering_valid"] for a,b in zip(*versions))
        report["cases"][name] = item
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
        for mode, rows, style in zip(("before", "after"), versions, ("--", "-")):
            tt = [row["t_s"] for row in rows]
            axes[0].plot(tt, [r["steering_angle_deg"] for r in rows], style, label=mode)
            axes[1].plot(tt, [r["prediction_speed_mps"] for r in rows], style, label=mode)
            axes[2].plot(tt, [r["motion_raw_yaw_deg_s"] for r in rows], style, label=mode+" observed yaw", alpha=.6)
            axes[2].plot(tt, [r["prediction_yaw_deg_s"] for r in rows], style, label=mode+" model yaw")
            axes[3].plot(tt, [r["corridor_area_px2"] for r in rows], style, label=mode+" time band")
            axes[3].plot(tt, [r["displayed_corridor_area_px2"] for r in rows], style, label=mode+" displayed band", alpha=.6)
        for ax,label in zip(axes,("Steering suggestion (deg)", "Model speed (m/s)", "Yaw (deg/s)", "Corridor visible area (px2)")):
            ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend(fontsize=8)
        axes[-1].set_xlabel("Video time (s); missing values remain gaps")
        fig.suptitle(f"{name}: paired causal pipeline; no steering/trajectory truth")
        fig.tight_layout(); fig.savefig(output/f"comparison_{name}.png", dpi=150); plt.close(fig)
        images = [cv2.imdecode(np.fromfile(output/mode/name/"rendered.png", np.uint8), cv2.IMREAD_COLOR) for mode in ("before","after")]
        if all(value is not None for value in images):
            save_png(output/f"frames_{name}.png", np.concatenate(images, axis=1))
    write_json(output/"comparison.json", report)
    print(json.dumps({name: {mode: {key: item[mode][key] for key in ("frames","steering_valid","corridor_available")}
                            for mode in ("before","after")} for name,item in report["cases"].items()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("before", "after", "compare"))
    parser.add_argument("--out", type=Path, default=RECORD/"validation")
    parser.add_argument("--cases", default="")
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    selected = set(filter(None, args.cases.split(",")))
    if args.mode == "compare":
        compare(args.out, selected)
    else:
        run(args.mode, args.out, selected)


if __name__ == "__main__":
    main()
