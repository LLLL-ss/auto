"""Measure current-frame processing and replay raw yaw observations independently.

The windows are development diagnostics, without measured vehicle-angle truth.
Run before and after a change with the same cases and mode. Preserve full
observations so confirmation timing can be compared without rerunning models.
"""
from __future__ import annotations

import argparse
import cProfile
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer
from ruralav.gui.worker import to_qimage

APP = Path(__file__).resolve().parents[1]
RECORD = APP.parents[1] / "07_整理记录/转向回正与流畅优化_v0.9.5_20261108"
CASES = {
    "exit": ("云E29415_1", 544, 192),
    "bend": ("云E29729_2", 1696, 320),
    "straight": ("云E29729_1", 4000, 96),
}


def percentiles(values):
    return {"p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(np.mean(values))}


def fingerprint(*values):
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, np.ndarray):
            digest.update(str((value.dtype, value.shape)).encode())
            digest.update(value.tobytes())
        elif dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                # Filter segment IDs deliberately increment on every reset.
                # Their absolute counter is not a numerical output change.
                if field.name in ("reference_segment", "command_segment"):
                    continue
                digest.update(field.name.encode())
                add(getattr(value, field.name))
        elif isinstance(value, dict):
            for key in sorted(value):
                add(key)
                add(value[key])
        elif isinstance(value, (tuple, list)):
            for item in value:
                add(item)
        else:
            digest.update(repr(value).encode("utf-8"))

    add(values)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--config")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Use the frozen pre-change pipeline and CPU helpers")
    args = parser.parse_args()
    pipeline_class = Pipeline
    if args.baseline:
        for module_name, relative in (
                ("ruralav.perception.motion", "ruralav/perception/motion.py"),
                ("ruralav.perception.surface", "ruralav/perception/surface.py"),
                ("ruralav.perception.visible_verge", "ruralav/perception/visible_verge.py"),
                ("ruralav.pipeline_baseline", "ruralav/pipeline.py")):
            path = RECORD / "修改前" / relative
            if not path.exists():
                continue
            spec = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        pipeline_class = sys.modules["ruralav.pipeline_baseline"].Pipeline
    dest = RECORD / args.label
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in args.case or CASES:
        video_name, start, count = CASES[name]
        video = APP.parents[1] / f"02_原始数据/行车录像/{video_name}.mp4"
        src = VideoSource(video)
        pipe = pipeline_class(load_config(args.config), video, src.width, src.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        src.seek(start)
        observations = {}
        accept = pipe.motion_tracker._accept

        def capture(result, dt):
            observations.update(rate=result.yaw_rate_deg_s, step=result.turn_angle_deg,
                                sd=result.sd_rate_deg_s, confidence=result.confidence,
                                inliers=result.n_inliers, dt=dt)
            return accept(result, dt)

        pipe.motion_tracker._accept = capture
        rows = []
        profiler = cProfile.Profile()
        try:
            for k in range(count):
                wall = time.perf_counter()
                idx, image = src.read()
                if image is None:
                    break
                observations.clear()
                if args.profile and k == 32:
                    profiler.enable()
                result = pipe.process(idx, src.time_of(idx), image)
                processed = time.perf_counter()
                rendered = renderer.draw(image, result, {**DEFAULT_LAYERS, "bev": False})
                bev = renderer.draw_bev(result, (300, 300))
                to_qimage(rendered)
                to_qimage(bev)
                ended = time.perf_counter()
                if args.profile and k == 64:
                    profiler.disable()
                rows.append({"frame": idx, "t": result.t_s,
                             "valid": result.motion.valid,
                             "direction": result.motion.direction,
                             "angle": result.motion.turn_angle_deg,
                             "rate": result.motion.yaw_rate_deg_s,
                             "observation": dict(observations),
                             "road_status": result.road.status,
                             "road_confidence": result.road.confidence,
                             "reference_valid": result.steer.path_reference_valid,
                             "geometry_sha256": fingerprint(result.road, result.steer, result.obstacles,
                                                            result.corridor_px, result.road_mask),
                             "timing": {**result.timing_ms,
                                        "total": 1000 * (ended - wall),
                                        "render": 1000 * (ended - processed)}})
                if k % 64 == 0:
                    print(args.label, name, idx, result.motion.direction, flush=True)
        finally:
            src.close()
            profiler.disable()
        if args.profile:
            profiler.dump_stats(str(dest / f"{name}.prof"))
        (dest / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        # Exclude initialization and the profiled portion consistently.
        timed = rows[16:32] + rows[65:]
        keys = sorted(set.intersection(*(set(row["timing"]) for row in timed)))
        summary[name] = {"video": video_name, "source_fps": src.fps, "frames": len(rows),
                         "timed_frames": len(timed),
                         "timing_ms": {key: percentiles([row["timing"][key] for row in timed]) for key in keys},
                         "motion_valid": sum(row["valid"] for row in rows),
                         "reference_valid": sum(row["reference_valid"] for row in rows)}
        (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary[name], ensure_ascii=False), flush=True)
        del pipe


if __name__ == "__main__":
    main()
