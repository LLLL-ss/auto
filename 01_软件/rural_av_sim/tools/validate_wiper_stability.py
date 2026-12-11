"""Paired full-pipeline steering stability checks against a frozen source copy.

This measures continuity and availability on development clips. It does not
measure true steering error: the videos have no synchronized steering sensor.
Each mode runs in its own Python process so baseline imports remain frozen.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/雨刷转角稳定优化_v0.15.1_20261109"
BASELINE = RECORD / "修改前_v0.15.0"
CASES = (
    ("reported", "云E29415_1", 500, 800, 643),
    ("sweeps", "云E29415_1", 2400, 2600, 2508),
    ("vehicle_clear", "云E29729_1", 5650, 5680, 5664),
    ("bend_release", "云E29729_2", 1800, 2000, 1832),
)


def clean(value):
    import numpy as np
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


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_png(path, value):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", value)[1].tofile(path)


def variation(rows, key, valid):
    import numpy as np
    steps, second, rates, accelerations = [], [], [], []
    for a, b in zip(rows, rows[1:]):
        dt = b["t_s"] - a["t_s"]
        if (a[valid] and b[valid] and b["frame"] == a["frame"] + 1
                and math.isfinite(a[key]) and math.isfinite(b[key]) and dt > 0):
            delta = b[key] - a[key]
            steps.append(abs(delta))
            rates.append(abs(delta / dt))
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        if (all(r[valid] and math.isfinite(r[key]) for r in (a, b, c))
                and b["frame"] == a["frame"] + 1 and c["frame"] == b["frame"] + 1):
            d1, d2 = b["t_s"] - a["t_s"], c["t_s"] - b["t_s"]
            if min(d1, d2) > 0:
                second.append(abs(c[key] - 2 * b[key] + a[key]))
                accelerations.append(abs((c[key]-b[key])/d2-(b[key]-a[key])/d1) / (.5*(d1+d2)))
    def percentile(values):
        return float(np.percentile(values, 95)) if values else None
    return {"adjacent_valid_pairs": len(steps), "valid_triples": len(second),
            "step_p95_deg": percentile(steps), "step_max_deg": max(steps, default=None),
            "total_variation_deg": sum(steps), "second_difference_p95_deg": percentile(second),
            "second_difference_max_deg": max(second, default=None),
            "rate_p95_deg_s": percentile(rates), "acceleration_p95_deg_s2": percentile(accelerations)}


def metrics(rows):
    import numpy as np
    if not rows:
        return {"frames": 0}
    return {"frames": len(rows), "motion_valid": sum(r["motion_valid"] for r in rows),
            "prediction_valid": sum(r["prediction_valid"] for r in rows),
            "steering_valid": sum(r["steering_valid"] for r in rows),
            "wiper_frames": sum(r["wiper_active"] for r in rows),
            "wiper_guard_frames": sum(r.get("prediction_wiper_guard_active", False) for r in rows),
            "motion_observation_statuses": dict(Counter(r.get("prediction_motion_observation_status", "legacy_unreported") for r in rows)),
            "conditioned_speed_frames": sum(r.get("prediction_speed_conditioned", False) for r in rows),
            "corridor_available_frames": sum(r.get("corridor_available", False) for r in rows),
            "short_prediction_frames": sum(r["prediction_source"] != "constant_speed_yaw" and r["prediction_valid"] for r in rows),
            "steering": variation(rows, "steering_angle_deg", "steering_valid"),
            "raw_steering": variation(rows, "steering_raw_deg", "steering_valid"),
            "raw_yaw": variation(rows, "motion_raw_yaw_deg_s", "motion_valid"),
            "pipeline_ms_p50": float(np.median([r["pipeline_ms"] for r in rows])),
            "pipeline_ms_p95": float(np.percentile([r["pipeline_ms"] for r in rows], 95)),
            "wiper_ms_p50": float(np.median([r["wiper_ms"] for r in rows]))}


def paired_variation(before, after, frames=None):
    """Identical frame pairs/triples, requiring valid values in BOTH modes."""
    first, second = [], []
    for a, b in zip(before, after):
        if frames is not None and a["frame"] not in frames:
            continue
        assert a["frame"] == b["frame"]
        a, b = dict(a), dict(b)
        common = (a["steering_valid"] and b["steering_valid"]
                  and a["steering_angle_deg"] is not None and b["steering_angle_deg"] is not None)
        a["common_steering_valid"] = b["common_steering_valid"] = common
        for row in (a, b):
            if row["steering_angle_deg"] is None:
                row["steering_angle_deg"] = math.nan
        first.append(a); second.append(b)
    return {"before": variation(first, "steering_angle_deg", "common_steering_valid"),
            "after": variation(second, "steering_angle_deg", "common_steering_valid"),
            "common_valid_frames": sum(r["common_steering_valid"] for r in first),
            "candidate_frames": len(first)}


def row_from_result(result):
    motion, pred, turn = result.motion, result.prediction, result.vehicle_turn
    return {"frame": result.frame_idx, "t_s": result.t_s,
            "motion_valid": motion.valid, "motion_raw_yaw_deg_s": motion.raw_yaw_rate_deg_s,
            "motion_yaw_deg_s": motion.yaw_rate_deg_s, "motion_confidence": motion.confidence,
            "motion_sd_rate_deg_s": motion.sd_rate_deg_s, "motion_observation_dt_s": motion.observation_dt_s,
            "motion_tracks": motion.n_tracks, "motion_inliers": motion.n_inliers, "motion_note": motion.note,
            "prediction_valid": pred.valid, "prediction_source": pred.source,
            "prediction_motion_age_s": getattr(pred, "motion_observation_age_s", 0.),
            "prediction_wiper_guard_active": getattr(pred, "wiper_guard_active", False),
            "prediction_motion_observation_status": getattr(pred, "motion_observation_status", "legacy_unreported"),
            "prediction_speed_conditioned": getattr(pred, "speed_conditioned", False),
            "corridor_available": result.corridor_px is not None,
            "n_obstacles": len(result.obstacles),
            "obstacles": [{"class": ob.cls, "box": list(ob.box), "score": ob.score,
                           "distance_m": ob.distance_m} for ob in result.obstacles],
            "prediction_yaw_deg_s": pred.yaw_rate_deg_s, "prediction_confidence": pred.confidence,
            "prediction_speed_mps": pred.speed_mps, "prediction_reason": pred.reason,
            "prediction_raw_speed_mps": getattr(pred, "raw_speed_mps", math.nan),
            "steering_valid": turn.valid, "steering_angle_deg": turn.angle_deg,
            "steering_raw_deg": turn.raw_angle_deg, "steering_filtered_target_deg": turn.filter_target_deg,
            "steering_rate_deg_s": turn.angle_rate_deg_s, "steering_acceleration_deg_s2": turn.angle_acceleration_deg_s2,
            "steering_status": turn.status, "steering_confidence": turn.confidence,
            "steering_direction": turn.direction, "steering_note": turn.note,
            "wiper_active": result.wiper_active, "wiper_coverage": result.wiper_coverage,
            "wiper_confidence": result.wiper_confidence,
            "pipeline_ms": result.timing_ms.get("pipeline", 0.), "wiper_ms": result.timing_ms.get("wiper", 0.)}


def run_case(pipe, source, renderer, case, destination):
    from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV
    import numpy as np
    name, stem, start, end, target = case
    destination.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(start)
    fcsv = FrameCSV(destination / "frames.csv", 12)
    scsv, pcsv = SteeringCSV(destination / "steering.csv"), PredictionCSV(destination / "prediction.csv")
    rows, recent = [], deque(maxlen=3)
    save_until = -1
    try:
        for index in range(start, end):
            frame, image = source.read()
            assert frame == index and image is not None
            original = image.copy()
            result = pipe.process(frame, source.time_of(frame), image)
            assert np.array_equal(image, original), "original frame pixels changed"
            row = row_from_result(result)
            assert row["steering_valid"] == math.isfinite(row["steering_angle_deg"])
            if row["prediction_valid"] and row["prediction_source"] == "wiper_short_motion_prediction":
                assert 0 < row["prediction_motion_age_s"] <= .18 + 1e-8
                assert row["prediction_wiper_guard_active"] if hasattr(result.prediction, "wiper_guard_active") else result.wiper_active
            fcsv.write(result, result.timing_ms)
            scsv.write(result)
            pcsv.write(result)
            rows.append(row)
            rendered = renderer.draw(image, result, {"bev": False})
            if result.wiper_active:
                save_until = frame + 3
                for old_frame, old_image in recent:
                    save_png(destination / "events" / f"frame_{old_frame:06d}.png", old_image)
            if frame <= save_until or frame == target:
                save_png(destination / "events" / f"frame_{frame:06d}.png", rendered)
            if frame == target:
                save_png(destination / "raw.png", image)
                save_png(destination / "rendered.png", rendered)
            recent.append((frame, rendered))
            if (frame-start+1) % 64 == 0:
                print(f"{name} {frame-start+1}/{end-start}", flush=True)
    finally:
        fcsv.close(); scsv.close(); pcsv.close()
    write_json(destination / "observations.json", rows)
    with (destination / "observations.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(rows))
    for filename in ("frames.csv", "steering.csv", "prediction.csv"):
        with (destination / filename).open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert len(saved) == len(rows) and all(None not in row for row in saved)
        for stored, observed in zip(saved, rows):
            assert int(stored["frame"]) == observed["frame"]
            if filename == "prediction.csv":
                assert stored["prediction_source"] == observed["prediction_source"]
            elif observed["steering_valid"]:
                assert math.isclose(float(stored["steering_wheel_angle_deg"]),
                                    observed["steering_angle_deg"], abs_tol=1e-6)
            else:
                assert not stored["steering_wheel_angle_deg"]
            if "prediction_wiper_guard_active" in stored:
                assert int(stored["prediction_wiper_guard_active"]) == int(observed["prediction_wiper_guard_active"])
                assert stored["prediction_motion_observation_status"] == observed["prediction_motion_observation_status"]
                assert int(stored["prediction_speed_conditioned"]) == int(observed["prediction_speed_conditioned"])
                for column, key in (("prediction_raw_speed_mps", "prediction_raw_speed_mps"),
                                    ("prediction_speed_mps", "prediction_speed_mps"),
                                    ("prediction_motion_observation_age_s", "prediction_motion_age_s")):
                    if math.isfinite(observed[key]):
                        assert math.isclose(float(stored[column]), observed[key], abs_tol=1e-6)
                    else:
                        assert not stored[column]
    stats = metrics(rows)
    events = [r["frame"] for r in rows if r["wiper_active"]]
    stats["wiper_event_windows"] = {str(frame): metrics([r for r in rows if abs(r["frame"]-frame) <= 3]) for frame in events}
    write_json(destination / "metrics.json", stats)
    return stats


def run(mode, output, selected):
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    source_root = BASELINE if mode == "before" else APP
    sys.path.insert(0, str(source_root))
    import ruralav.config as config
    config.DEFAULT_CONFIG = source_root / "configs/default.yaml"
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    import torch
    paths = ("ruralav/planning/prediction.py", "ruralav/planning/corridor_steering.py",
             "ruralav/planning/steering_wheel.py", "ruralav/export.py", "ruralav/viz/render.py",
             "ruralav/pipeline.py", "ruralav/perception/motion.py", "ruralav/perception/wiper.py",
             "ruralav/config.py", "ruralav/types.py", "configs/default.yaml")
    hashes = {path: sha(source_root / path) for path in paths}
    report = {"mode": mode, "source_root": str(source_root), "source_sha256": hashes,
              "limitation": "Development video continuity and coverage checks; no synchronized steering ground truth.",
              "cases": {}, "video_sha256": {}}
    cases = [case for case in CASES if not selected or case[0] in selected]
    for stem in dict.fromkeys(c[1] for c in cases):
        video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
        report["video_sha256"][stem] = sha(video)
        source = VideoSource(video)
        cfg = config.load_config()
        pipe = Pipeline(cfg, video, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        for case in [c for c in cases if c[1] == stem]:
            begun = time.perf_counter()
            stats = run_case(pipe, source, renderer, case, output / mode / case[0])
            stats["wall_s"] = time.perf_counter()-begun
            report["cases"][case[0]] = stats
            write_json(output / mode / "summary.json", report)
            print(f"DONE {mode} {case[0]}: {stats['steering_valid']}/{stats['frames']} angles; "
                  f"step p95={stats['steering']['step_p95_deg']}; {stats['wall_s']:.1f}s", flush=True)
        source.close()
        del source, renderer, pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    assert hashes == {path: sha(source_root / path) for path in paths}, "source changed during this run"
    write_json(output / mode / "summary.json", report)


def compare(output):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "DejaVu Sans"
    before = json.loads((output / "before/summary.json").read_text(encoding="utf-8"))
    after = json.loads((output / "after/summary.json").read_text(encoding="utf-8"))
    assert before["video_sha256"] == after["video_sha256"]
    report = {"limitation": before["limitation"], "cases": {}}
    for name in sorted(before["cases"].keys() & after["cases"].keys()):
        versions = [json.loads((output / mode / name / "observations.json").read_text(encoding="utf-8")) for mode in ("before", "after")]
        assert [r["frame"] for r in versions[0]] == [r["frame"] for r in versions[1]]
        report["cases"][name] = {"before": before["cases"][name], "after": after["cases"][name]}
        report["cases"][name]["steering_availability_changes"] = {
            "lost_frames": [a["frame"] for a, b in zip(*versions) if a["steering_valid"] and not b["steering_valid"]],
            "gained_frames": [a["frame"] for a, b in zip(*versions) if not a["steering_valid"] and b["steering_valid"]]}
        report["cases"][name]["common_adjacent_valid_whole_window"] = paired_variation(*versions)
        events = sorted({r["frame"] for rows in versions for r in rows if r["wiper_active"]})
        event_frames = {frame + offset for frame in events for offset in range(-3, 4)}
        report["cases"][name]["common_adjacent_valid_event_neighborhood"] = paired_variation(*versions, event_frames)
        report["cases"][name]["pooled_event_neighborhood"] = {
            mode: metrics([{k: math.nan if v is None else v for k, v in r.items()} for r in rows
                           if r["frame"] in event_frames])
            for mode, rows in zip(("before", "after"), versions)}
        report["cases"][name]["paired_event_windows"] = {str(frame): {
            mode: metrics([{k: math.nan if v is None else v for k, v in r.items()} for r in rows if abs(r["frame"]-frame) <= 3])
            for mode, rows in zip(("before", "after"), versions)} for frame in events}
        fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
        for mode, rows, color in zip(("before", "after"), versions, ("#c66539", "#007f81")):
            time_axis = [r["t_s"] for r in rows]
            for ax, key, label in zip(axes, ("steering_angle_deg", "steering_raw_deg", "motion_raw_yaw_deg_s"),
                                      ("Steering suggestion (deg)", "Raw suggestion (deg)", "Observed yaw (deg/s)")):
                values = [math.nan if r[key] is None else r[key] for r in rows]
                ax.plot(time_axis, values, label=mode, color=color, lw=1.3)
                ax.set_ylabel(label); ax.grid(alpha=.2)
        for frame in events:
            row = next(r for r in versions[0] if r["frame"] == frame)
            for ax in axes:
                ax.axvspan(row["t_s"]-.03125, row["t_s"]+.18, color="#999999", alpha=.18)
        axes[0].legend()
        axes[-1].set_xlabel("Video time (s); gaps are unavailable outputs; gray = detected wiper/recovery")
        fig.suptitle(f"{name}: full-pipeline comparison, no steering ground truth")
        fig.tight_layout()
        fig.savefig(output / f"comparison_{name}.png", dpi=160)
        plt.close(fig)
        import cv2
        a = cv2.imdecode(np.fromfile(output / "before" / name / "rendered.png", np.uint8), cv2.IMREAD_COLOR)
        b = cv2.imdecode(np.fromfile(output / "after" / name / "rendered.png", np.uint8), cv2.IMREAD_COLOR)
        save_png(output / f"frames_{name}.png", np.concatenate((a, b), axis=1))
        if name == "reported":
            crossings = {}
            for mode, rows in zip(("before", "after"), versions):
                crossed = next((r for r in rows if r["frame"] >= 628 and r["steering_valid"]
                                and abs(r["steering_angle_deg"]) <= 8.), None)
                crossings[mode] = ({key: crossed[key] for key in ("frame", "t_s", "steering_angle_deg")}
                                   if crossed else None)
            crossings["note"] = "First <=8deg suggestion after frame628; continuity/response tradeoff only, not true steering delay."
            report["cases"][name]["return_threshold_crossing"] = crossings
    write_json(output / "comparison.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare"), required=True)
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    parser.add_argument("--cases", default="")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        compare(args.out)
    else:
        run(args.mode, args.out, set(filter(None, args.cases.split(","))))


if __name__ == "__main__":
    main()
