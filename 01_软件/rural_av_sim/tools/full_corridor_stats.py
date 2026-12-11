"""Run a whole video through the pipeline and log one corridor row per frame.

Usage: python tools/full_corridor_stats.py --video 云E29729_1 --out <dir> [--start 0 --end N]
Writes <out>/<video>.csv incrementally (utf-8-sig).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
COLUMNS = ["frame", "t_s", "speed_mps", "yaw_deg_s", "road_status", "road_conf", "wiper",
           "shown", "source", "anchored", "unverified", "partial", "near_x", "near_y", "length_m",
           "bottom_u", "steer_valid", "steer_deg", "reason", "primary", "preview", "motion", "ms"]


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
    stages = {}
    for key, tracker in (("primary", pipe.road_guidance_primary), ("preview", pipe.road_guidance),
                         ("motion", pipe.pavement_motion_guidance)):
        original = tracker.update
        def wrapped(*a, _key=key, _original=original, **k):
            out = _original(*a, **k)
            stages[_key] = out
            return out
        tracker.update = wrapped
    args.out.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(args.start)
    started = time.perf_counter()
    with (args.out/f"{args.video}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for index in range(args.start, end):
            frame, pixels = source.read()
            if pixels is None:
                break
            stages.clear()
            t0 = time.perf_counter()
            r = pipe.process(frame, source.time_of(frame), pixels)
            g, turn, p = r.road_guidance, r.steering_wheel_turn, r.prediction
            near = bottom = (None, None)
            if g.valid and g.center_ground is not None:
                near = (round(float(g.center_ground[0][0]), 2), round(float(g.center_ground[0][1]), 3))
                px = np.asarray(g.polygon_px, float)
                n = len(px)//2
                bottom = (round(float(.5*(px[0, 0]+px[2*n-1, 0])), 1), None)

            def tag(key):
                s = stages.get(key)
                return "" if s is None else ("OK" if s.valid else s.reason[:14])
            writer.writerow([frame, round(r.t_s, 4), round(float(getattr(p, "speed_mps", np.nan)), 2),
                             round(float(getattr(p, "yaw_rate_deg_s", np.nan)), 2), r.road.status,
                             round(float(r.road.confidence), 3), int(r.wiper_active),
                             int(g.valid), g.source if g.valid else "", int(getattr(g, "vehicle_anchored", False)),
                             int(getattr(g, "pavement_unverified", False)), int(g.partially_visible),
                             near[0], near[1], round(float(g.distance_m), 2) if g.valid else "",
                             bottom[0], int(bool(getattr(turn, "valid", False))),
                             round(float(getattr(turn, "angle_deg", np.nan)), 2), g.reason[:40],
                             tag("primary"), tag("preview"), tag("motion"),
                             round((time.perf_counter()-t0)*1e3, 1)])
            if (index-args.start+1) % 500 == 0:
                stream.flush()
                rate = (index-args.start+1)/(time.perf_counter()-started)
                print(f"{args.video} {index+1}/{end} {rate:.1f} fps", flush=True)
    source.close()
    print("DONE", args.video, flush=True)


if __name__ == "__main__":
    main()
