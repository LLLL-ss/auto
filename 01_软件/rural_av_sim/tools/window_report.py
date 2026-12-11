"""Run the full pipeline over fixed windows and store every displayed output per frame.

One file per run (pickle). `tools/window_compare.py` then compares two runs on
the same windows: processing time, road-mask flicker, obstacle labels/distances,
steering and corridor differences. Nothing here is tuned to a single frame; the
windows are given on the command line and both runs must use the same ones.

Usage:
  python tools/window_report.py --out base.pkl --windows 云E29415_1:1160,9950 云E29729_1:3000
  python tools/window_report.py --out base.pkl --every 1600      # windows spread over all four videos
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]


def _arr(value):
    return None if value is None else np.asarray(value, np.float32).copy()


def frame_record(result, wall_ms):
    g = result.road_guidance
    turn = result.vehicle_turn
    road = result.road
    return {
        "frame": result.frame_idx, "t": result.t_s, "wall_ms": wall_ms,
        "timing": dict(result.timing_ms),
        "mask": None if result.road_mask is None else np.packbits(result.road_mask > 0, axis=1),
        "mask_shape": None if result.road_mask is None else result.road_mask.shape,
        "road_status": road.status, "road_conf": float(road.confidence), "road_reason": road.reason,
        "road_source": road.geometry_source,
        "center_px": _arr(road.center_px), "ref_px": _arr(road.ref_px),
        "edge_left": _arr(road.left_u), "edge_right": _arr(road.right_u), "rows_v": _arr(road.rows_v),
        "turn_valid": bool(turn.valid), "turn_deg": float(turn.angle_deg), "turn_status": turn.status,
        "turn_note": turn.note, "turn_raw": float(turn.raw_angle_deg),
        "turn_target": float(turn.filter_target_deg), "turn_source": turn.corridor_source,
        "yaw_rate": float(result.motion.yaw_rate_deg_s), "motion_valid": bool(result.motion.valid),
        "speed": float(result.prediction.speed_mps),
        "guidance_valid": bool(g.valid) if g else False, "guidance_source": g.source if g else "",
        "guidance_px": _arr(g.polygon_px) if g and g.valid else None,
        "guidance_len": float(g.distance_m) if g else 0.,
        "guidance_unverified": bool(g.pavement_unverified) if g else False,
        "advisory": result.advisory.state, "advisory_reason": result.advisory.reason,
        "wiper": bool(result.wiper_active),
        "obstacles": [{"id": o.track_id, "cls": o.cls, "orig": o.original_cls, "score": float(o.score),
                       "box": tuple(float(v) for v in o.box), "zone": o.zone, "in": bool(o.in_corridor),
                       "src": o.detection_source, "dist": float(o.distance_m), "status": o.distance_status,
                       "dsrc": o.distance_source} for o in result.obstacles],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", nargs="*", default=[], help="video:start,start,...")
    parser.add_argument("--every", type=int, default=0, help="also add a window every N frames in all four videos")
    parser.add_argument("--offset", type=int, default=800)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--config")
    parser.add_argument("--set", nargs="*", default=[], help="dotted.key=value overrides (yaml values)")
    parser.add_argument("--prefetch", action="store_true", help="read one frame ahead and prefetch it, as the GUI does")
    parser.add_argument("--app", type=Path, help="source tree to evaluate (e.g. a backup); models/calibration stay here")
    args = parser.parse_args()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(args.app or APP))
    if args.app and not args.config:
        args.config = str(args.app / "configs" / "default.yaml")
    import yaml
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    plan: dict[str, list[int]] = {}
    for item in args.windows:
        name, starts = item.split(":")
        plan.setdefault(name, []).extend(int(v) for v in starts.split(","))
    out = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "windows": []}
    for name in VIDEOS:
        video = ROOT / "02_原始数据/行车录像" / (name + ".mp4")
        source = VideoSource(video)
        starts = list(plan.get(name, []))
        if args.every:
            starts += list(range(args.offset, source.frame_count - args.frames - args.warmup, args.every))
        if not starts:
            source.close()
            continue
        cfg = load_config(args.config)
        for item in args.set:
            key, value = item.split("=", 1)
            node = cfg
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = yaml.safe_load(value)
        pipe = (Pipeline(cfg, video, source.width, source.height, front_process=True) if args.prefetch
                else Pipeline(cfg, video, source.width, source.height))
        for start in sorted(set(starts)):
            pipe.reset()
            source.seek(max(0, start - args.warmup))
            rows = []
            idx, frame = source.read()
            while frame is not None and idx < start + args.frames:
                began = time.perf_counter()
                ahead = (None, None)
                lookahead = None
                if args.prefetch:
                    ahead = source.read()
                    if ahead[1] is not None:
                        lookahead = (ahead[0], source.time_of(ahead[0]), ahead[1])
                result = (pipe.process(idx, source.time_of(idx), frame, lookahead) if lookahead is not None
                          else pipe.process(idx, source.time_of(idx), frame))
                wall = (time.perf_counter() - began) * 1e3
                if idx >= start:
                    rows.append(frame_record(result, wall))
                idx, frame = ahead if args.prefetch else source.read()
            out["windows"].append({"video": name, "start": start, "frames": rows})
            ms = np.array([r["wall_ms"] for r in rows])
            print(f"{name} {start}: n={len(rows)} mean={ms.mean():.1f} p50={np.median(ms):.1f} "
                  f"p95={np.percentile(ms, 95):.1f} ms", flush=True)
        source.close()
        if hasattr(pipe, "close"):
            pipe.close()
        del pipe
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as handle:
        pickle.dump(out, handle, protocol=4)
    all_ms = np.array([r["wall_ms"] for w in out["windows"] for r in w["frames"]])
    print(f"total frames={len(all_ms)} mean={all_ms.mean():.1f} ms p50={np.median(all_ms):.1f} "
          f"p95={np.percentile(all_ms, 95):.1f} fps(mean)={1e3 / all_ms.mean():.2f}")


if __name__ == "__main__":
    main()
