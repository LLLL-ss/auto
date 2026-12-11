"""Per-frame dump of the decisions behind the road confidence, the steering suggestion and the advice.

Read-only with respect to the project: results go next to this script.

  python diag.py --video 云E29415_1 --start 2700 --frames 260 --out base_2700.jsonl [--app <source tree>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def num(value, digits=3):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def parts(conf_parts):
    out = {}
    for key, value in (conf_parts or {}).items():
        if isinstance(value, (int, float, np.floating, np.integer, bool)):
            out[key] = num(value)
    return out


def record(result, wall_ms):
    road, turn, g, p, m = result.road, result.vehicle_turn, result.road_guidance, result.prediction, result.motion
    return {
        "frame": result.frame_idx, "t": num(result.t_s), "ms": num(wall_ms, 1),
        "road": road.status, "conf": num(road.confidence), "reason": road.reason, "src": road.geometry_source,
        "parts": parts(road.conf_parts), "path_model": road.path_model,
        "wiper": bool(result.wiper_active), "wiper_cov": num(result.wiper_coverage),
        "yaw": num(m.yaw_rate_deg_s), "motion_ok": bool(m.valid), "motion_conf": num(m.confidence),
        "speed": num(p.speed_mps),
        "turn_ok": bool(turn.valid), "turn": num(turn.angle_deg), "turn_raw": num(turn.raw_angle_deg),
        "turn_target": num(turn.filter_target_deg), "turn_dir": turn.direction, "turn_status": turn.status,
        "turn_src": turn.corridor_source, "turn_conf": num(turn.confidence), "turn_why": turn.confidence_reason,
        "turn_note": turn.note, "tx": num(turn.corridor_target_x_m), "ty": num(turn.corridor_target_y_m),
        "preview_w": num(turn.road_preview_weight), "look": num(turn.corridor_lookahead_m),
        "g_ok": bool(g.valid) if g else False, "g_src": g.source if g else "", "g_reason": g.reason if g else "",
        "g_conf": num(g.confidence) if g else None, "g_tx": num(g.target_x_m) if g else None,
        "g_ty": num(g.target_y_m) if g else None, "g_len": num(g.distance_m) if g else None,
        "g_near": bool(g.near_connected) if g else False, "g_unverified": bool(g.pavement_unverified) if g else False,
        "g_anchor": num(g.anchor_offset_m) if g else None,
        "p_ok": bool(p.valid), "p_fwd": num(p.displacement_forward_m), "p_left": num(p.displacement_left_m),
        "p_src": p.source, "p_guard": bool(p.wiper_guard_active),
        "adv": result.advisory.state, "adv_why": result.advisory.reason,
        "timing": {k: num(v, 2) for k, v in result.timing_ms.items()},
        "obstacles": [{"id": o.track_id, "cls": o.cls, "zone": o.zone, "in": bool(o.in_corridor),
                       "dist": num(o.distance_m, 1), "ttc": num(o.ttc_s, 1)} for o in result.obstacles],
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--video", required=True)
    a.add_argument("--start", type=int, required=True)
    a.add_argument("--frames", type=int, default=200)
    a.add_argument("--warmup", type=int, default=48)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--config")
    args = a.parse_args()
    args.out = args.out.resolve()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(args.app))
    os.chdir(args.app)
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    # The console code page mangles non-ASCII arguments: accept "29415_1" for "云E29415_1".
    name = args.video if args.video.startswith("云E") else "云E" + args.video
    video = VIDEOS / (name + ".mp4")
    source = VideoSource(video)
    config = args.config or (str(args.app / "configs" / "default.yaml") if args.app != APP else None)
    pipe = Pipeline(load_config(config), video, source.width, source.height)
    source.seek(max(0, args.start - args.warmup))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as handle:
        index, frame = source.read()
        while frame is not None and index < args.start + args.frames:
            began = time.perf_counter()
            result = pipe.process(index, source.time_of(index), frame)
            wall = (time.perf_counter() - began) * 1e3
            if index >= args.start:
                handle.write(json.dumps(record(result, wall), ensure_ascii=False) + "\n")
                count += 1
            index, frame = source.read()
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    print(f"frames={count} -> {args.out}")


if __name__ == "__main__":
    main()
