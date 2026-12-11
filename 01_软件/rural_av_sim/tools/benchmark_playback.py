"""Measure actual decode, inference and GUI rendering on identical video windows."""
from __future__ import annotations

import argparse
import cProfile
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config")
    parser.add_argument("--starts", type=int, nargs="+", default=[120, 192])
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = VideoSource(args.video)
    started = time.perf_counter()
    cfg = load_config(args.config)
    if args.threads is not None:
        import cv2
        cv2.setNumThreads(args.threads)
        cfg["torch_threads"] = args.threads
    pipe = Pipeline(cfg, args.video, src.width, src.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    report = {"video": str(Path(args.video).resolve()), "initialization_s": time.perf_counter() - started,
              "source_fps": src.fps, "pipeline": pipe.describe(), "windows": []}
    profiler = cProfile.Profile() if args.profile else None
    try:
        for start in args.starts:
            pipe.reset()
            src.seek(start)
            rows = []
            for i in range(args.frames + args.warmup):
                wall = time.perf_counter()
                idx, frame = src.read()
                decoded = time.perf_counter()
                if frame is None:
                    break
                if profiler and i == args.warmup:
                    profiler.enable()
                result = pipe.process(idx, src.time_of(idx), frame)
                inferred = time.perf_counter()
                renderer.draw(frame, result, {**DEFAULT_LAYERS, "hud": False, "bev": False})
                renderer.draw_bev(result, (300, 300))
                finished = time.perf_counter()
                if profiler and i == args.warmup:
                    profiler.disable()
                if i < args.warmup:
                    continue
                obstacles = [{"track_id": o.track_id, "cls": o.cls, "box": o.box,
                              "source": o.distance_source, "status": o.distance_status,
                              "distance_m": o.distance_m if o.distance_valid else None}
                             for o in result.obstacles]
                rows.append({"frame": idx, "timing_ms": {**result.timing_ms,
                             "decode_wall": (decoded - wall) * 1000,
                             "inference_wall": (inferred - decoded) * 1000,
                             "render_wall": (finished - inferred) * 1000,
                             "total_wall": (finished - wall) * 1000},
                             "road_status": result.road.status, "road_confidence": result.road.confidence,
                             "turn_angle_deg": result.vehicle_turn.angle_deg if result.vehicle_turn.valid else None,
                             "obstacles": obstacles})
            summary = {key: {"mean": float(np.mean([r["timing_ms"][key] for r in rows])),
                             "p50": float(np.median([r["timing_ms"][key] for r in rows])),
                             "p95": float(np.percentile([r["timing_ms"][key] for r in rows], 95))}
                       for key in rows[0]["timing_ms"]} if rows else {}
            report["windows"].append({"start": start, "frames": rows, "summary_ms": summary})
            report["runtime"] = pipe.describe()
            report["runtime"]["segmentation_graph"] = pipe.segmenter.inference.describe()
            if pipe.refiner:
                report["runtime"]["refinement_graph"] = pipe.refiner.inference.describe()
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps({"start": start, "summary_ms": summary}, ensure_ascii=False), flush=True)
        if profiler:
            profiler.dump_stats(str(out.with_suffix(".prof")))
    finally:
        src.close()


if __name__ == "__main__":
    main()
