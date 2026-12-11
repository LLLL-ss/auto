"""Paired full-pipeline development-video checks for ranging and turn continuity.

Run before and after in separate processes. These checks quantify availability,
temporal roughness and agreement with current observations; the videos contain
no synchronized metric-distance or steering ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/测距与弯道连续修复_v0.16.0_20261109"
BASELINE = RECORD / "修改前_v0.15.1"
CASES = (
    ("reported_oncoming", "云E29415_1", 720, 880, 800),
    ("reported_bend", "云E29415_1", 944, 1088, 1027),
    ("cross_video_oncoming", "云E29729_1", 5632, 5728, 5664),
    ("sharp_bend", "云E29729_2", 1760, 1952, 1832),
    ("wiper_regression", "云E29415_1", 2480, 2544, 2508),
    ("near_29415_1", "云E29415_1", 1198, 1230, 1214),
    ("near_29415_2", "云E29415_2", 202, 234, 218),
    ("near_29729_1", "云E29729_1", 120, 152, 136),
    ("near_29729_2", "云E29729_2", 2865, 2897, 2881),
    ("pedestrian", "云E29415_2", 6752, 6816, 6785),
    ("bus_occlusion", "云E29729_1", 704, 784, 750),
    ("rider", "云E29729_1", 944, 1008, 970),
)
SOURCE_FILES = (
    "ruralav/pipeline.py", "ruralav/types.py", "ruralav/perception/ranging.py",
    "ruralav/perception/motion.py", "ruralav/perception/metric_depth.py",
    "ruralav/perception/obstacles.py", "ruralav/perception/wiper.py",
    "ruralav/planning/prediction.py", "ruralav/planning/corridor_steering.py",
    "ruralav/planning/steering_wheel.py", "ruralav/config.py", "configs/default.yaml",
)
LIMITATION = ("Development-video continuity checks, not an accuracy benchmark: no synchronized "
              "range/steering truth. Raw-source agreement and temporal smoothness are not true error. "
              "Distance display retains the configured reference scale.")


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in clean(rows):
            writer.writerow({key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(value, (dict, list)) else value for key, value in row.items()})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_png(path, pixels):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    encoded.tofile(path)


def quantiles(values):
    return {"n": len(values), "p50": float(np.median(values)) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None,
            "max": max(values, default=None)}


def longest_missing(rows, key):
    longest = current = 0
    for row in rows:
        current = 0 if row[key] else current + 1
        longest = max(longest, current)
    return longest


def distance_tracks(rows):
    tracks = defaultdict(list)
    for row in rows:
        for ob in row["obstacles"]:
            if ob["track_id"] is not None:
                tracks[str(ob["track_id"])].append({"frame": row["frame"], "t_s": row["t_s"], **ob})
    return tracks


def track_variation(observations):
    valid = [r for r in observations if finite(r["distance_m"])]
    steps, speeds, second, accel, reversals, raw_agreement = [], [], [], [], 0, []
    same_target_steps, same_target_second, target_transitions = [], [], []
    for a, b in zip(observations, observations[1:]):
        dt = b["t_s"] - a["t_s"]
        if (b["frame"] == a["frame"] + 1 and dt > 0
                and finite(a["distance_m"]) and finite(b["distance_m"])):
            delta = b["distance_m"] - a["distance_m"]
            steps.append(abs(delta)); speeds.append(delta / dt)
            if a["distance_target"] == b["distance_target"]:
                same_target_steps.append(abs(delta))
            else:
                target_transitions.append({"frame": b["frame"], "from": a["distance_target"],
                                           "to": b["distance_target"], "step_m": delta})
    for a, b, c in zip(observations, observations[1:], observations[2:]):
        if (b["frame"] == a["frame"] + 1 and c["frame"] == b["frame"] + 1
                and all(finite(r["distance_m"]) for r in (a, b, c))):
            dt1, dt2 = b["t_s"] - a["t_s"], c["t_s"] - b["t_s"]
            if min(dt1, dt2) <= 0:
                continue
            d1, d2 = b["distance_m"] - a["distance_m"], c["distance_m"] - b["distance_m"]
            second.append(abs(c["distance_m"] - 2*b["distance_m"] + a["distance_m"]))
            if a["distance_target"] == b["distance_target"] == c["distance_target"]:
                same_target_second.append(second[-1])
            accel.append(abs(d2 / dt2 - d1 / dt1) / (.5*(dt1+dt2)))
            reversals += int(d1*d2 < 0 and min(abs(d1), abs(d2)) > .15)
    for row in valid:
        sources = [row[key] * row.get("distance_scale", 1.)
                   for key in ("distance_ground_m", "distance_depth_m") if finite(row.get(key))]
        if sources:
            raw_agreement.append(min(abs(row["distance_m"] - source) for source in sources))
    slope = None
    if len(valid) >= 3 and valid[-1]["t_s"] > valid[0]["t_s"]:
        slope = float(np.polyfit([r["t_s"] - valid[0]["t_s"] for r in valid],
                                 [r["distance_m"] for r in valid], 1)[0])
    return {"observations": len(observations), "valid": len(valid),
            "classes": dict(Counter(r["cls"] for r in observations)),
            "sources": dict(Counter(r["distance_source"] for r in valid)),
            "status": dict(Counter(r["distance_status"] for r in observations)),
            "first_valid_m": valid[0]["distance_m"] if valid else None,
            "last_valid_m": valid[-1]["distance_m"] if valid else None,
            "linear_trend_m_s": slope,
            "adjacent_step_m": quantiles(steps),
            "signed_rate_m_s": quantiles(speeds),
            "second_difference_m": quantiles(second),
            "same_target_adjacent_step_m": quantiles(same_target_steps),
            "same_target_second_difference_m": quantiles(same_target_second),
            "distance_definition_transitions": target_transitions,
            "absolute_acceleration_m_s2": quantiles(accel),
            "direction_reversals_over_0_15m": reversals,
            "nearest_current_raw_source_disagreement_m": quantiles(raw_agreement)}


def metrics(rows):
    steering_steps = [abs(b["steering_angle_deg"] - a["steering_angle_deg"])
                      for a, b in zip(rows, rows[1:]) if a["steering_valid"] and b["steering_valid"]]
    obstacles = [ob for row in rows for ob in row["obstacles"]]
    return {"frames": len(rows),
            "motion_valid": sum(r["motion_valid"] for r in rows),
            "prediction_valid": sum(r["prediction_valid"] for r in rows),
            "steering_valid": sum(r["steering_valid"] for r in rows),
            "corridor_available": sum(r["corridor_available"] for r in rows),
            "valid_prediction_without_projected_corridor": sum(
                r["prediction_valid"] and not r["corridor_available"] for r in rows),
            "valid_prediction_without_corridor_reasons": dict(Counter(
                r["prediction_reason"] for r in rows if r["prediction_valid"] and not r["corridor_available"])),
            "longest_prediction_missing_frames": longest_missing(rows, "prediction_valid"),
            "longest_steering_missing_frames": longest_missing(rows, "steering_valid"),
            "wiper_frames": sum(r["wiper_active"] for r in rows),
            "prediction_sources": dict(Counter(r["prediction_source"] for r in rows)),
            "prediction_observation_status": dict(Counter(r["prediction_motion_observation_status"] for r in rows)),
            "prediction_invalid_reasons": dict(Counter(r["prediction_reason"] for r in rows if not r["prediction_valid"])),
            "steering_adjacent_step_deg": quantiles(steering_steps),
            "obstacle_observations": len(obstacles),
            "distance_valid": sum(finite(ob["distance_m"]) for ob in obstacles),
            "distance_status": dict(Counter(ob["distance_status"] for ob in obstacles)),
            "tracks": {key: track_variation(value) for key, value in distance_tracks(rows).items()},
            "pipeline_ms": quantiles([r["pipeline_ms"] for r in rows])}


def camera_state(camera):
    return clean({**asdict(camera), "horizon_v_px": camera.horizon_v()})


def row_from_result(result, camera):
    motion, pred, turn = result.motion, result.prediction, result.vehicle_turn
    return clean({"frame": result.frame_idx, "t_s": result.t_s,
        "motion_valid": motion.valid, "motion_raw_yaw_deg_s": motion.raw_yaw_rate_deg_s,
        "motion_yaw_deg_s": motion.yaw_rate_deg_s, "motion_confidence": motion.confidence,
        "motion_sd_rate_deg_s": motion.sd_rate_deg_s, "motion_observation_dt_s": motion.observation_dt_s,
        "motion_tracks": motion.n_tracks, "motion_inliers": motion.n_inliers, "motion_note": motion.note,
        "motion_state_reason": motion.state_reason,
        "prediction_valid": pred.valid, "prediction_source": pred.source,
        "prediction_motion_age_s": pred.motion_observation_age_s,
        "prediction_wiper_guard_active": pred.wiper_guard_active,
        "prediction_motion_observation_status": pred.motion_observation_status,
        "prediction_speed_conditioned": pred.speed_conditioned,
        "prediction_yaw_deg_s": pred.yaw_rate_deg_s, "prediction_confidence": pred.confidence,
        "prediction_speed_mps": pred.speed_mps, "prediction_raw_speed_mps": pred.raw_speed_mps,
        "prediction_reason": pred.reason, "prediction_horizon_s": pred.horizon_s,
        "prediction_forward_m": pred.displacement_forward_m, "prediction_left_m": pred.displacement_left_m,
        "corridor_available": result.corridor_px is not None,
        "corridor_px": result.corridor_px,
        "steering_valid": turn.valid, "steering_angle_deg": turn.angle_deg,
        "steering_raw_deg": turn.raw_angle_deg, "steering_filtered_target_deg": turn.filter_target_deg,
        "steering_rate_deg_s": turn.angle_rate_deg_s,
        "steering_status": turn.status, "steering_source": turn.source,
        "steering_confidence": turn.confidence, "steering_direction": turn.direction, "steering_note": turn.note,
        "road_status": result.road.status, "road_confidence": result.road.confidence,
        "road_geometry_source": result.road.geometry_source,
        "wiper_active": result.wiper_active, "wiper_coverage": result.wiper_coverage,
        "wiper_confidence": result.wiper_confidence, "wiper_note": result.wiper_note,
        "pipeline_ms": result.timing_ms.get("pipeline", 0.), "timing_ms": result.timing_ms,
        "camera": camera_state(camera),
        "obstacles": [asdict(ob) for ob in result.obstacles]})


def run_case(pipe, source, renderer, case, destination, cache_depth=False):
    from ruralav.export import FrameCSV, SteeringCSV, PredictionCSV, ObstacleCSV
    name, stem, start, end, target = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset(); source.seek(start)
    exports = (FrameCSV(destination / "frames.csv", 12), SteeringCSV(destination / "steering.csv"),
               PredictionCSV(destination / "prediction.csv"), ObstacleCSV(destination / "obstacles.csv"))
    rows, event_count = [], 0
    cache_rows, active_frame = [], [-1]
    original_update = pipe.ranger.update
    cache_enabled = cache_depth and name in ("reported_oncoming", "cross_video_oncoming")
    if cache_enabled:
        depth_dir = destination / "depth_cache"
        depth_dir.mkdir(parents=True, exist_ok=True)
        write_json(destination / "ranging_config.json", pipe.cfg)
        write_json(destination / "ranging_context.json", {
            "config": pipe.cfg, "calibration": pipe.calib, "self_calibration": pipe.selfcal,
            "note": "Exact inputs saved before ranger.update; cache compression time is included in pipeline timings."})

        def cached_update(obstacles, timestamp, depth=None):
            entry = {"frame": active_frame[0], "t_s": timestamp,
                     "camera": camera_state(pipe.cam),
                     "ranging_camera_height_m": pipe.ranger.height_m,
                     "obstacles": clean([asdict(ob) for ob in obstacles]), "depth_file": None}
            if depth is not None and obstacles:
                filename = f"depth_cache/frame_{active_frame[0]:06d}.npz"
                np.savez_compressed(destination / filename, depth=depth)
                entry["depth_file"] = filename
            cache_rows.append(entry)
            return original_update(obstacles, timestamp, depth)

        pipe.ranger.update = cached_update
    try:
        for index in range(start, end):
            frame, pixels = source.read()
            assert frame == index and pixels is not None
            active_frame[0] = frame
            result = pipe.process(frame, source.time_of(frame), pixels)
            row = row_from_result(result, pipe.cam)
            assert row["steering_valid"] == finite(row["steering_angle_deg"])
            exports[0].write(result, result.timing_ms)
            for export in exports[1:]:
                export.write(result)
            changed_validity = rows and rows[-1]["prediction_valid"] != row["prediction_valid"]
            save_event = changed_validity and event_count < 8
            if frame == target or save_event:
                rendered = renderer.draw(pixels.copy(), result, {"bev": False})
                if frame == target:
                    save_png(destination / "raw.png", pixels)
                    save_png(destination / "rendered.png", rendered)
                if save_event:
                    save_png(destination / "events" / f"frame_{frame:06d}.png", rendered)
                    event_count += 1
            rows.append(row)
            if (frame-start+1) % 64 == 0:
                print(f"{name}: {frame-start+1}/{end-start}", flush=True)
    finally:
        pipe.ranger.update = original_update
        for export in exports:
            export.close()
        if cache_enabled:
            write_json(destination / "ranging_inputs.json", cache_rows)
    write_json(destination / "observations.json", rows)
    write_csv(destination / "observations.csv", rows)
    write_csv(destination / "obstacle_observations.csv", [
        {"frame": row["frame"], "t_s": row["t_s"], **ob} for row in rows for ob in row["obstacles"]])
    stats = metrics(rows)
    stats["depth_cache_enabled"] = cache_enabled
    stats["target"] = next(r for r in rows if r["frame"] == target)
    write_json(destination / "metrics.json", stats)
    return stats


def run(mode, output, selected, cache_depth=False):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    source_root = BASELINE if mode == "before" else APP
    sys.path.insert(0, str(source_root))
    import ruralav.config as config
    config.DEFAULT_CONFIG = source_root / "configs/default.yaml"
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    hashes = {path: sha(source_root / path) for path in SOURCE_FILES}
    summary_path = output / mode / "summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "cases": {}, "videos": {}}
    for saved in report["cases"].values():
        saved.setdefault("source_sha256", report.get("source_sha256", {}))
    report.update(mode=mode, source_root=str(source_root), source_sha256=hashes, limitation=LIMITATION)
    cases = [case for case in CASES if not selected or case[0] in selected]
    if selected - {case[0] for case in CASES}:
        raise ValueError(f"Unknown cases: {selected - {case[0] for case in CASES}}")
    for stem in dict.fromkeys(c[1] for c in cases):
        video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
        report["videos"][stem] = {"path": str(video), "bytes": video.stat().st_size}
        source = VideoSource(video)
        cfg = config.load_config()
        pipe = Pipeline(cfg, video, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        report["videos"][stem].update(fps=source.fps, width=source.width, height=source.height)
        for case in [c for c in cases if c[1] == stem]:
            begun = time.perf_counter()
            stats = run_case(pipe, source, renderer, case, output / mode / case[0], cache_depth)
            stats["wall_s"] = time.perf_counter() - begun
            stats["source_sha256"] = hashes
            report["cases"][case[0]] = stats
            write_json(output / mode / "summary.json", report)
            print(f"DONE {mode} {case[0]}: steering {stats['steering_valid']}/{stats['frames']}; "
                  f"range {stats['distance_valid']}/{stats['obstacle_observations']}; {stats['wall_s']:.1f}s", flush=True)
        source.close()
        del source, renderer, pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert hashes == {path: sha(source_root / path) for path in SOURCE_FILES}, "source changed during this run"
    write_json(output / mode / "summary.json", report)


def common_track_comparison(before, after):
    a, b = distance_tracks(before), distance_tracks(after)
    report = {}
    for key in sorted(a.keys() & b.keys(), key=int):
        aa, bb = {r["frame"]: r for r in a[key]}, {r["frame"]: r for r in b[key]}
        common = [frame for frame in sorted(aa.keys() & bb.keys())
                  if finite(aa[frame]["distance_m"]) and finite(bb[frame]["distance_m"])
                  and aa[frame]["cls"] == bb[frame]["cls"]]
        if common:
            report[key] = {"common_valid_frames": len(common),
                           "before": track_variation([aa[frame] for frame in common]),
                           "after": track_variation([bb[frame] for frame in common])}
    return report


def compare(output, selected):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    summaries = [json.loads((output / mode / "summary.json").read_text(encoding="utf-8"))
                 for mode in ("before", "after")]
    names = summaries[0]["cases"].keys() & summaries[1]["cases"].keys()
    shared_stems = {case[1] for case in CASES if case[0] in names and (not selected or case[0] in selected)}
    assert all(summaries[0]["videos"][stem] == summaries[1]["videos"][stem] for stem in shared_stems)
    report = {"limitation": LIMITATION, "cases": {},
              "before_only_cases": sorted(summaries[0]["cases"].keys() - summaries[1]["cases"].keys()),
              "after_only_cases": sorted(summaries[1]["cases"].keys() - summaries[0]["cases"].keys())}
    for name in sorted(names):
        if selected and name not in selected:
            continue
        versions = [json.loads((output / mode / name / "observations.json").read_text(encoding="utf-8"))
                    for mode in ("before", "after")]
        assert [r["frame"] for r in versions[0]] == [r["frame"] for r in versions[1]]
        item = {"before": {**summaries[0]["cases"][name], **metrics(versions[0])},
                "after": {**summaries[1]["cases"][name], **metrics(versions[1])},
                "common_track_comparison": common_track_comparison(*versions)}
        for field in ("prediction_valid", "steering_valid", "corridor_available"):
            item[field + "_changes"] = {
                "gained": [a["frame"] for a, b in zip(*versions) if not a[field] and b[field]],
                "lost": [a["frame"] for a, b in zip(*versions) if a[field] and not b[field]]}
        report["cases"][name] = item
        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        tracks = set()
        for rows in versions:
            tracks.update(key for key, obs in distance_tracks(rows).items()
                          if sum(finite(ob["distance_m"]) for ob in obs) >= 3)
        colors = plt.get_cmap("tab10")
        for mode_index, (mode, rows) in enumerate(zip(("before", "after"), versions)):
            style = "--" if mode_index == 0 else "-"
            tt = [r["t_s"] for r in rows]
            axes[0].plot(tt, [r["steering_angle_deg"] for r in rows], style, label=mode, lw=1.5)
            axes[1].plot(tt, [r["motion_raw_yaw_deg_s"] for r in rows], style, label=mode + " observed yaw", lw=1)
            axes[1].plot(tt, [r["prediction_yaw_deg_s"] for r in rows], style, label=mode + " prediction yaw", lw=1.5)
            for color_index, key in enumerate(sorted(tracks, key=int)):
                observations = distance_tracks(rows).get(key, [])
                values = [r["distance_m"] for r in observations]
                axes[2].plot([r["t_s"] for r in observations], values, style,
                             color=colors(color_index % 10), label=f"{mode} id {key}", lw=1.2)
        for ax, label in zip(axes, ("Steering suggestion (deg)", "Yaw (deg/s)", "Reference distance (m)")):
            ax.set_ylabel(label); ax.grid(alpha=.25)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, ncol=2)
        axes[-1].set_xlabel("Video time (s); gaps are unavailable outputs")
        fig.suptitle(f"{name}: paired full pipeline, no range/steering truth")
        fig.tight_layout(); fig.savefig(output / f"comparison_{name}.png", dpi=150); plt.close(fig)
        images = [cv2.imdecode(np.fromfile(output / mode / name / "rendered.png", np.uint8), cv2.IMREAD_COLOR)
                  for mode in ("before", "after")]
        if all(image is not None for image in images):
            save_png(output / f"frames_{name}.png", np.concatenate(images, axis=1))
    write_json(output / "comparison.json", report)
    print(json.dumps({name: {"before_steering": item["before"]["steering_valid"],
                            "after_steering": item["after"]["steering_valid"],
                            "frames": item["after"]["frames"],
                            "before_range": item["before"]["distance_valid"],
                            "after_range": item["after"]["distance_valid"]}
                      for name, item in report["cases"].items()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare"), required=True)
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    parser.add_argument("--cases", default="")
    parser.add_argument("--cache-depth", action="store_true",
                        help="Cache exact depth/detections/camera inputs for the two oncoming cases")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selected = set(filter(None, args.cases.split(",")))
    if args.mode == "compare":
        compare(args.out, selected)
    else:
        run(args.mode, args.out, selected, args.cache_depth)


if __name__ == "__main__":
    main()
