"""Alternate frozen/current CPU paths on the same warmed models and video frames."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import MethodType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.perception import motion, surface, visible_verge
from ruralav.gui.worker import to_qimage
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer
from tools.benchmark_turn_response import APP, RECORD, fingerprint, percentiles


def frozen(relative, module_name):
    spec = importlib.util.spec_from_file_location(module_name, RECORD / "修改前" / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("target", "exit", "traffic"), action="append")
    parser.add_argument("--geometry-audit", action="store_true",
                        help="Run one before/after pair, with reset segment counters excluded")
    args = parser.parse_args()
    before_motion = frozen("ruralav/perception/motion.py", "ruralav.perception.motion_before")
    before_surface = frozen("ruralav/perception/surface.py", "ruralav.perception.surface_before")
    before_verge = frozen("ruralav/perception/visible_verge.py", "ruralav.perception.verge_before")
    before_pipeline = frozen("ruralav/pipeline.py", "ruralav.pipeline_before")
    current_corridor = visible_verge.normal_corridor
    dest = RECORD / "paired"
    dest.mkdir(exist_ok=True)
    cases = {"target": ("云E29729_2", 1696, 400),
             "exit": ("云E29415_1", 608, 128),
             "traffic": ("云E29729_1", 4000, 80)}
    summary = {}
    try:
        for case in args.case or cases:
            name, start, count = cases[case]
            video = APP.parents[1] / f"02_原始数据/行车录像/{name}.mp4"
            source = VideoSource(video)
            pipe = Pipeline(load_config(), video, source.width, source.height)
            renderer = Renderer(pipe.cfg, pipe.cam)
            passes = {}
            # ABBA order reduces bias from model initialization and temperature.
            labels = ("before_audit", "after_audit") if args.geometry_audit else ("before_1", "after_1", "after_2", "before_2")
            for label in labels:
                before = label.startswith("before")
                pipe.process = MethodType(before_pipeline.Pipeline.process if before else Pipeline.process, pipe)
                pipe.surface_recovery.__class__ = (before_surface.PavedSurfaceRecovery if before
                                                  else surface.PavedSurfaceRecovery)
                pipe.motion_tracker.__class__ = (before_motion.VisualMotionTracker if before
                                                else motion.VisualMotionTracker)
                visible_verge.normal_corridor = before_verge.normal_corridor if before else current_corridor
                pipe.reset()
                source.seek(start)
                rows = []
                for k in range(count):
                    started = time.perf_counter()
                    idx, frame = source.read()
                    if frame is None:
                        raise RuntimeError("Video ended before diagnostic completed")
                    result = pipe.process(idx, source.time_of(idx), frame)
                    vis = renderer.draw(frame, result, {**DEFAULT_LAYERS, "bev": False})
                    bev = renderer.draw_bev(result, (300, 300))
                    to_qimage(vis)
                    to_qimage(bev)
                    elapsed = (time.perf_counter() - started) * 1000
                    rows.append({"frame": idx, "t": result.t_s, "total_ms": elapsed,
                                 "direction": result.motion.direction, "angle": result.motion.turn_angle_deg,
                                 "raw_rate": result.motion.raw_yaw_rate_deg_s,
                                 "sd": result.motion.sd_rate_deg_s,
                                 "confidence": result.motion.confidence,
                                 "valid": result.motion.valid,
                                 "geometry_sha256": fingerprint(result.road, result.steer, result.obstacles,
                                                                result.corridor_px, result.road_mask)})
                    if case == "target" and label in ("before_1", "after_1") and idx in (2023, 2026, 2031, 2040):
                        import cv2
                        cv2.imencode(".jpg", vis)[1].tofile(str(dest / f"{case}_{label}_{idx}.jpg"))
                    if k % 128 == 0:
                        print(case, label, idx, flush=True)
                (dest / f"{case}_{label}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                passes[label] = rows
                print(case, label, percentiles([row["total_ms"] for row in rows[16:]]), flush=True)
            before_labels = [label for label in labels if label.startswith("before")]
            after_labels = [label for label in labels if label.startswith("after")]
            before_rows, after_rows = passes[before_labels[0]], passes[after_labels[0]]
            summary[case] = {"video": name, "source_fps": source.fps, "frames_per_pass": count,
                             "warmup_excluded": 16,
                             "before_ms": percentiles([r["total_ms"] for lab in before_labels for r in passes[lab][16:]]),
                             "after_ms": percentiles([r["total_ms"] for lab in after_labels for r in passes[lab][16:]]),
                             "reset_segment_counters_excluded": True,
                             "geometry_changed_frames": [a["frame"] for a, b in zip(before_rows, after_rows)
                                                         if a["geometry_sha256"] != b["geometry_sha256"]],
                             "direction_changed_frames": [a["frame"] for a, b in zip(before_rows, after_rows)
                                                          if a["direction"] != b["direction"]]}
            summary_name = "geometry_audit.json" if args.geometry_audit else "summary.json"
            (dest / summary_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            source.close()
            del pipe
    finally:
        visible_verge.normal_corridor = current_corridor


if __name__ == "__main__":
    main()
