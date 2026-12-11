"""Cache the per-frame inputs of the display-corridor (anchor) stage for a whole video.

The perception pipeline costs ~0.1-0.5 s per frame; the display-corridor stage
costs well under a millisecond. Caching what that stage receives lets every
change to it be replayed on all four development videos in seconds
(see tools/replay_anchor.py), instead of tuning one window at a time.

Usage: python tools/cache_anchor_inputs.py --video 云E29729_1 --out <dir> [--start 0 --end N]
Writes <out>/<video>/chunk_<first frame>.pkl (lists of per-frame dicts) and meta.pkl.
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
CHUNK = 400


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    args = parser.parse_args()
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    torch.manual_seed(0)
    np.random.seed(0)
    video = ROOT/"02_原始数据/行车录像"/(args.video+".mp4")
    source = VideoSource(video)
    end = source.frame_count if args.end < 0 else min(args.end, source.frame_count)
    pipe = Pipeline(config.load_config(), video, source.width, source.height)
    stage = pipe.anchored_guidance
    captured = {}
    original = stage.update

    def wrapped(guidance, prediction, t_s, mask, speed_mps, boxes=None):
        captured.update(
            boxes=[tuple(float(v) for v in box) for box in (boxes or [])],
            guidance=copy.deepcopy(guidance), prediction=copy.deepcopy(prediction), t=float(t_s),
            mask=np.packbits(np.asarray(mask, np.uint8) > 0), mask_shape=tuple(mask.shape),
            speed=float(speed_mps),
            # dynamic pitch changes the live camera every frame
            cams=[(float(c.pitch), float(c.yaw), float(c.height_m)) for c in stage.cameras])
        out = original(guidance, prediction, t_s, mask, speed_mps, boxes=boxes)
        captured["old"] = copy.deepcopy(out)
        return out
    stage.update = wrapped
    out = args.out/args.video
    out.mkdir(parents=True, exist_ok=True)
    with (out/"meta.pkl").open("wb") as stream:
        pickle.dump(dict(cfg=pipe.cfg, cameras=copy.deepcopy(stage.cameras), selfcal=pipe.selfcal,
                         vehicle=pipe.vehicle, width=source.width, height=source.height,
                         video=args.video, start=args.start, end=end), stream)
    pipe.reset()
    source.seek(args.start)
    rows, first = [], args.start
    started = time.perf_counter()

    def flush():
        nonlocal rows, first
        if rows:
            tmp = out/f"chunk_{first:06d}.tmp"
            with tmp.open("wb") as stream:
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(out/f"chunk_{first:06d}.pkl")
        rows = []

    for index in range(args.start, end):
        frame, pixels = source.read()
        if pixels is None:
            break
        captured.clear()
        r = pipe.process(frame, source.time_of(frame), pixels)
        turn = r.steering_wheel_turn
        if not rows:
            first = frame
        rows.append(dict(
            frame=frame, road_status=r.road.status, road_conf=float(r.road.confidence),
            wiper=bool(r.wiper_active),
            old_steer=(bool(getattr(turn, "valid", False)), float(getattr(turn, "angle_deg", np.nan)),
                       float(getattr(turn, "raw_angle_deg", np.nan))),
            motion_yaw=float(getattr(r.motion, "yaw_rate_deg_s", np.nan)),
            motion_valid=bool(getattr(r.motion, "valid", False)),
            **captured))
        if len(rows) >= CHUNK:
            flush()
            rate = (index-args.start+1)/(time.perf_counter()-started)
            print(f"{args.video} {index+1}/{end} {rate:.1f} fps", flush=True)
    flush()
    source.close()
    print("DONE", args.video, flush=True)


if __name__ == "__main__":
    main()
