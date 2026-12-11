"""Same-frame ablation on real video: v0.4 ground / hybrid geometry / hybrid depth.

Reports availability, not metric accuracy (these recordings have no range truth).
Every method gets identical detections and the same current camera pose.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from ruralav.config import load_config
from ruralav.export import ObstacleCSV, VideoOut
from ruralav.perception.ranging import GroundContactRanger, ObstacleRanger
from ruralav.pipeline import Pipeline
from ruralav.types import Obstacle
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "07_整理记录/测距优化_v0.5.0/回放对比")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--config")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"version": "0.5.0", "accuracy_ground_truth_available": False,
              "scope": "same-detection availability and ablation; not accuracy", "videos": {}}
    plan = [("云E29415_1", 1198), ("云E29415_2", 202), ("云E29729_1", 120), ("云E29729_2", 2865)]
    for stem, first in plan:
        source = VideoSource(ROOT.parents[1] / f"02_原始数据/行车录像/{stem}.mp4")
        pipe = Pipeline(load_config(args.config), source.path, source.width, source.height)
        legacy = GroundContactRanger(pipe.cfg, pipe.cam, pipe.calib, pipe.selfcal)
        geometry = ObstacleRanger(pipe.cfg, pipe.cam, pipe.calib, pipe.selfcal)
        renderer = Renderer(pipe.cfg, pipe.cam)
        writers = {key: ObstacleCSV(args.out / f"{stem}_{key}.csv") for key in ("ground", "hybrid_geometry", "hybrid_depth")}
        clip = VideoOut(args.out / f"{stem}_测距对比.mp4", source.fps, (source.width, source.height), "mp4v")
        stats = {key: Counter() for key in writers}
        rows, times, best = [], [], None
        source.seek(first)
        try:
            for i in range(args.frames):
                idx, frame = source.read()
                if frame is None:
                    break
                result = pipe.process(idx, source.time_of(idx), frame)
                old = [Obstacle(o.track_id, o.cls, o.score, o.box, o.in_corridor, o.zone, o.ttc_s, o.x_m, o.y_m)
                       for o in result.obstacles]
                other = copy.deepcopy(old)
                legacy.update(old, result.t_s)
                geometry.update(other, result.t_s)
                variants = {"ground": old, "hybrid_geometry": other, "hybrid_depth": result.obstacles}
                for key, observations in variants.items():
                    for ob in observations:
                        stats[key]["observations"] += 1
                        stats[key]["numeric"] += int(ob.distance_valid)
                        if key == "ground":
                            if not ob.distance_valid:
                                stats[key]["reason:" + ob.distance_note] += 1
                        else:
                            stats[key]["status:" + ob.distance_status] += 1
                            stats[key]["source:" + ob.distance_source] += 1
                    variant = copy.copy(result)
                    variant.obstacles = observations
                    writers[key].write(variant)
                rows.append({"frame": idx, "time_s": result.t_s, "baseline": [asdict(o) for o in old],
                             "hybrid_geometry": [asdict(o) for o in other], "hybrid_depth": [asdict(o) for o in result.obstacles],
                             "vehicle_turn_angle_deg": result.vehicle_turn.angle_deg, "timing_ms": result.timing_ms})
                times.append(result.timing_ms.get("ranging", 0.))
                left_result = copy.copy(result)
                left_result.obstacles = old
                left = renderer.draw(frame, left_result, {"hud": False, "bev": False})
                right = renderer.draw(frame, result, {"hud": False, "bev": False})
                left = cv2.resize(left, (source.width // 2, source.height // 2))
                right = cv2.resize(right, (source.width // 2, source.height // 2))
                image = np.zeros_like(frame)
                image[:source.height // 2, :source.width // 2] = left
                image[:source.height // 2, source.width // 2:] = right
                renderer.tp.panel(image, (12, source.height // 2 + 12, source.width - 12, source.height - 12), [
                    (24, source.height // 2 + 28, "左：v0.4.0 地面基线    右：v0.5.0 深度融合", 26, (255, 255, 255)),
                    (24, source.height // 2 + 76, "约 = 未经实测验证；低置信 / 分歧已标注；回放只检验可用率", 23, (0, 220, 255)),
                    (24, source.height // 2 + 120, f"{stem}  帧 {idx}  t={result.t_s:.2f}s", 23, (220, 220, 220))])
                clip.write(image)
                quality = sum(o.distance_valid for o in result.obstacles) - sum(o.distance_valid for o in old)
                if best is None or quality > best[0]:
                    best = (quality, image.copy(), frame.copy(), result)
                if (i + 1) % 32 == 0:
                    print(stem, i + 1, {k: dict(v) for k, v in stats.items()}, flush=True)
        finally:
            for writer in writers.values():
                writer.close()
            clip.close()
            source.close()
        if best is not None:
            cv2.imencode(".png", best[1])[1].tofile(str(args.out / f"{stem}_对比预览.png"))
            cv2.imencode(".png", renderer.draw(best[2], best[3]))[1].tofile(str(args.out / f"{stem}_新版预览.png"))
        report["videos"][stem] = {"frames": len(rows), "stats": {k: dict(v) for k, v in stats.items()},
                                  "ranging_ms_p50_p95": np.percentile(times[1:] or times, [50, 95]).tolist(),
                                  "pipeline": pipe.describe()}
        (args.out / f"{stem}_observations.json").write_text(json.dumps(clean(rows), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (args.out / "comparison_summary.json").write_text(json.dumps(clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        del pipe, renderer, legacy, geometry, best, result, variants, rows
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
