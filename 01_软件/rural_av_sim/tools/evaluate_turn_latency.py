"""Record same-window motion, path availability and decode-to-render latency.

These are diagnostic windows from existing videos, without CAN or wheel-angle
ground truth. Timings use the host wall clock; signal times use video time.
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np

from ruralav import __version__
from ruralav.config import load_config
from ruralav.export import ReferenceCSV, SteeringCSV
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer

RECORD = PROJECT.parents[1] / "07_整理记录/转向响应与实时性_v0.9.0"
CASES = [("云E29415_1", 384, 384), ("云E29729_1", 120, 240),
         ("云E29415_1", 8224, 176), ("云E29729_2", 3968, 128),
         ("云E29415_2", 4800, 128)]


def finite(value):
    return float(value) if math.isfinite(value) else None


def summarize(rows):
    warm = rows[16:]
    keys = sorted(set.intersection(*(set(r["timing_ms"]) for r in warm))) if warm else []
    timing = {key: {"p50": float(np.median([r["timing_ms"][key] for r in warm])),
                    "p95": float(np.percentile([r["timing_ms"][key] for r in warm], 95))}
              for key in keys}
    reasons = {s: sum(r["reference_reason"] == s for r in rows)
               for s in sorted({r["reference_reason"] for r in rows})}
    directions = {s: sum(r["direction"] == s for r in rows)
                  for s in sorted({r["direction"] for r in rows})}
    return {"frames": len(rows), "timed_frames": len(warm), "timing_ms": timing,
            "reference_valid": sum(r["reference_valid"] for r in rows),
            "wheel_reference_valid": sum(r["wheel_reference_valid"] for r in rows),
            "reference_reasons": reasons, "directions": directions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--case", type=int, action="append")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    dest = RECORD / args.label
    dest.mkdir(parents=True, exist_ok=True)
    report = {"version": __version__, "scope": "development diagnostic; no independent ground truth",
              "warmup_excluded_per_case": 16, "cases": []}
    for ci, (name, start, count) in enumerate(CASES):
        if args.case is not None and ci not in args.case:
            continue
        video = PROJECT.parents[1] / f"02_原始数据/行车录像/{name}.mp4"
        source = VideoSource(video)
        source.seek(start)
        pipe = Pipeline(load_config(), video, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        observations = {}
        original = pipe.motion_tracker._accept

        def capture(result, dt):
            observations.update(raw_rate=result.yaw_rate_deg_s, step=result.turn_angle_deg,
                                dt=dt, sd=result.sd_rate_deg_s, confidence=result.confidence,
                                inliers=result.n_inliers)
            return original(result, dt)

        pipe.motion_tracker._accept = capture
        case_dir = dest / f"{name}_{start}"
        case_dir.mkdir(exist_ok=True)
        reference, yaw = ReferenceCSV(case_dir / "steering_reference.csv"), SteeringCSV(case_dir / "steering.csv")
        rows, cache = [], []
        profiler = cProfile.Profile()
        try:
            for k in range(count):
                wall = time.perf_counter()
                idx, image = source.read()
                if image is None:
                    break
                decoded = time.perf_counter()
                observations.clear()
                if args.profile and k == 32:
                    profiler.enable()
                result = pipe.process(idx, source.time_of(idx), image)
                inferred = time.perf_counter()
                vis = renderer.draw(image, result, {**DEFAULT_LAYERS, "hud": False, "bev": False})
                renderer.draw_bev(result, (300, 300))
                ended = time.perf_counter()
                if args.profile and k == 63:
                    profiler.disable()
                s, g, m = result.steer, result.road, result.motion
                row = {"frame": idx, "t_s": result.t_s, "direction": m.direction,
                       "yaw_rate": finite(m.yaw_rate_deg_s), "event_angle": finite(m.turn_angle_deg),
                       "motion_valid": m.valid, "observation": dict(observations),
                       "reference_valid": s.path_reference_valid, "reference_reason": s.reference_reason,
                       "reference_segment": s.reference_segment, "path_reference": finite(s.path_reference_deg),
                       "preview_raw": finite(s.preview_bearing_deg), "road_heading": finite(s.road_heading_deg),
                       "road_status": g.status, "road_reason": g.reason, "road_confidence": g.confidence,
                       "parts": g.conf_parts, "wheel_reference_valid": s.front_wheel_reference_valid,
                       "timing_ms": {**result.timing_ms, "decode_wall": 1000*(decoded-wall),
                                     "render_wall": 1000*(ended-inferred), "total_wall": 1000*(ended-wall)}}
                rows.append(row)
                reference.write(result)
                yaw.write(result)
                if args.cache:
                    cache.append((idx, result.t_s, g, m))
                if idx in (624, 640, 656, 667, 672, 688, 704, 8293) or k == count-1:
                    cv2.imencode(".jpg", vis)[1].tofile(str(case_dir / f"frame_{idx}.jpg"))
                if k % 128 == 0:
                    print(args.label, name, idx, m.direction, s.reference_reason, flush=True)
        finally:
            reference.close()
            yaw.close()
            source.close()
            profiler.disable()
        if args.profile:
            profiler.dump_stats(str(case_dir / "pipeline.prof"))
        if args.cache:
            with (case_dir / "observations.pkl").open("wb") as handle:
                pickle.dump({"camera": pipe.cam, "vehicle": pipe.vehicle, "rows": cache}, handle)
        (case_dir / "frames.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        entry = {"video": name, "start": start, "source_fps": source.fps, **summarize(rows)}
        report["cases"].append(entry)
        (dest / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (case_dir / "pipeline.json").write_text(json.dumps(pipe.describe(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(entry, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
