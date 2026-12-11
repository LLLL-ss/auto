"""Run the full pipeline over one recording and cache what the late stages receive and produce.

Superset of tools/cache_anchor_inputs.py (same keys, so tools/replay_anchor.py reads these caches), plus:
  road   slim road geometry of the frame (status, confidence, reason, parts, centre/reference polylines)
  fsm    the arguments AdvisoryFSM.update received (obstacles, signal, speed, corridor flag, yaw)
  adv    advice produced by the code that made the cache
  turn   steering suggestion produced by the code that made the cache
  steer_guidance_same  whether the steering stage received the anchored guidance unchanged
  stages primary / preview road guidance (centre line, target) before selection
  timing per-stage milliseconds

  python cache_all.py --video 29415_1 --out cache_base [--start 0 --end N] [--app tree]
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
CHUNK = 400


def line(points, limit=24):
    if points is None:
        return None
    p = np.asarray(points, np.float32)
    if p.ndim != 2 or len(p) < 2:
        return None
    if len(p) > limit:
        p = p[np.unique(np.linspace(0, len(p) - 1, limit).round().astype(int))]
    return p


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def guidance_summary(g):
    if g is None:
        return None
    return dict(valid=bool(g.valid), source=str(g.source), confidence=number(g.confidence), reason=str(g.reason),
                centre=line(g.center_ground) if g.valid else None,
                target=(number(g.target_x_m), number(g.target_y_m)), length=number(g.distance_m))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--video", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--end", type=int, default=-1)
    a.add_argument("--app", type=Path, default=APP)
    args = a.parse_args()
    args.out = args.out.resolve()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(args.app))
    os.chdir(args.app)
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    torch.manual_seed(0)
    np.random.seed(0)
    name = args.video if args.video.startswith("云E") else "云E" + args.video
    video = VIDEOS / (name + ".mp4")
    source = VideoSource(video)
    end = source.frame_count if args.end < 0 else min(args.end, source.frame_count)
    cfg = config.load_config(str(args.app / "configs" / "default.yaml") if args.app != APP else None)
    pipe = Pipeline(cfg, video, source.width, source.height)
    stage = pipe.anchored_guidance
    captured = {}
    original = stage.update

    def wrapped(guidance, prediction, t_s, mask, speed_mps, boxes=None):
        captured.update(
            boxes=[tuple(float(v) for v in box) for box in (boxes or [])],
            guidance=copy.deepcopy(guidance), prediction=copy.deepcopy(prediction), t=float(t_s),
            mask=np.packbits(np.asarray(mask, np.uint8) > 0), mask_shape=tuple(mask.shape),
            speed=float(speed_mps),
            cams=[(float(c.pitch), float(c.yaw), float(c.height_m)) for c in stage.cameras])
        out = original(guidance, prediction, t_s, mask, speed_mps, boxes=boxes)
        captured["old"] = copy.deepcopy(out)
        captured["_anchored"] = out
        return out
    stage.update = wrapped

    fsm_update = pipe.fsm.update

    def fsm_wrapped(road, obs, t, calibrated, signal=None, speed_mps=math.nan, corridor_available=True,
                    yaw_rate_deg_s=math.nan):
        captured["fsm"] = dict(obs=copy.deepcopy(list(obs)), calibrated=bool(calibrated), signal=copy.deepcopy(signal),
                               speed=float(speed_mps), corridor_available=bool(corridor_available),
                               yaw=float(yaw_rate_deg_s), t=float(t))
        return fsm_update(road, obs, t, calibrated, signal=signal, speed_mps=speed_mps,
                          corridor_available=corridor_available, yaw_rate_deg_s=yaw_rate_deg_s)
    pipe.fsm.update = fsm_wrapped

    steer_update = pipe.corridor_steering.update

    def steer_wrapped(prediction, t_s, guidance=None, *rest, **named):
        captured["steer_guidance_same"] = guidance is captured.get("_anchored")
        evidence = getattr(guidance, "verge_evidence", None)
        captured["steer_evidence"] = None if evidence is None else copy.deepcopy(evidence)
        return steer_update(prediction, t_s, guidance, *rest, **named)
    pipe.corridor_steering.update = steer_wrapped

    for key, target in (("primary", pipe.road_guidance_primary), ("preview", pipe.road_guidance)):
        def make(key=key, inner=target.update):
            def call(*positional, **named):
                out = inner(*positional, **named)
                captured.setdefault("stages", {})[key] = guidance_summary(out)
                return out
            return call
        target.update = make()

    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "meta.pkl").open("wb") as stream:
        pickle.dump(dict(cfg=pipe.cfg, cameras=copy.deepcopy(stage.cameras), selfcal=pipe.selfcal,
                         vehicle=pipe.vehicle, width=source.width, height=source.height,
                         video=name, start=args.start, end=end, fps=float(getattr(source, "fps", 16.))), stream)
    pipe.reset()
    source.seek(args.start)
    rows, first = [], args.start
    started = time.perf_counter()

    def flush():
        nonlocal rows, first
        if rows:
            tmp = out / f"chunk_{first:06d}.tmp"
            with tmp.open("wb") as stream:
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(out / f"chunk_{first:06d}.pkl")
        rows = []

    for index in range(args.start, end):
        frame, pixels = source.read()
        if pixels is None:
            break
        captured.clear()
        r = pipe.process(frame, source.time_of(frame), pixels)
        turn = r.steering_wheel_turn
        road = r.road
        if not rows:
            first = frame
        captured.pop("_anchored", None)
        rows.append(dict(
            frame=frame, road_status=road.status, road_conf=float(road.confidence),
            wiper=bool(r.wiper_active),
            old_steer=(bool(getattr(turn, "valid", False)), float(getattr(turn, "angle_deg", np.nan)),
                       float(getattr(turn, "raw_angle_deg", np.nan))),
            motion_yaw=float(getattr(r.motion, "yaw_rate_deg_s", np.nan)),
            motion_valid=bool(getattr(r.motion, "valid", False)),
            road=dict(status=road.status, confidence=float(road.confidence), reason=str(road.reason),
                      source=str(road.geometry_source), usable=bool(road.usable), unit=str(road.unit),
                      parts={k: number(v) for k, v in road.conf_parts.items() if number(v) is not None},
                      width=number(road.width), x_near=number(road.x_near), x_far=number(road.x_far),
                      centre=line(road.center_ground), ref=line(road.ref_ground)),
            adv=(r.advisory.state, r.advisory.reason),
            turn=dict(valid=bool(getattr(turn, "valid", False)), angle=number(getattr(turn, "angle_deg", None)),
                      raw=number(getattr(turn, "raw_angle_deg", None)), target=number(getattr(turn, "target_angle_deg", None)),
                      direction=str(getattr(turn, "direction", "")), status=str(getattr(turn, "status", "")),
                      source=str(getattr(turn, "corridor_source", "")), confidence=number(getattr(turn, "confidence", None)),
                      weight=number(getattr(turn, "road_preview_weight", None))),
            timing={k: float(v) for k, v in (r.timing_ms or {}).items() if isinstance(v, (int, float))},
            **captured))
        if len(rows) >= CHUNK:
            flush()
            rate = (index - args.start + 1) / (time.perf_counter() - started)
            print(f"{args.video} {index + 1}/{end} {rate:.2f} fps", flush=True)
    flush()
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    print("DONE", args.video, flush=True)


if __name__ == "__main__":
    main()
