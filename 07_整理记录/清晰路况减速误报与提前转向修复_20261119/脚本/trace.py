"""Trace where each guidance stage puts the path (lateral offset at fixed distances).

  python trace.py --video 29415_1 --start 2880 --frames 40 [--app tree]
Columns: frame | road ref y@10/15/20/25 | primary | preview | selected(before anchor) | anchored | target
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
XS = (8., 12., 16., 20., 24.)


def at(points):
    if points is None:
        return "   -  " * len(XS)
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 2:
        return "   -  " * len(XS)
    order = np.argsort(p[:, 0])
    p = p[order]
    cells = []
    for x in XS:
        cells.append(f"{np.interp(x, p[:, 0], p[:, 1]):+6.2f}" if p[0, 0] - .5 <= x <= p[-1, 0] + .5 else "   .  ")
    return "".join(cells) + f" [{p[0, 0]:4.1f}-{p[-1, 0]:4.1f}]"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--video", required=True)
    a.add_argument("--start", type=int, required=True)
    a.add_argument("--frames", type=int, default=40)
    a.add_argument("--warmup", type=int, default=48)
    a.add_argument("--app", type=Path, default=APP)
    args = a.parse_args()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(args.app))
    os.chdir(args.app)
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    name = args.video if args.video.startswith("云E") else "云E" + args.video
    video = VIDEOS / (name + ".mp4")
    source = VideoSource(video)
    pipe = Pipeline(load_config(str(args.app / "configs" / "default.yaml") if args.app != APP else None),
                    video, source.width, source.height)
    seen = {}

    def wrap(obj, method, key, pick_in=None):
        original = getattr(obj, method)

        def inner(*positional, **named):
            out = original(*positional, **named)
            seen[key] = out
            if pick_in is not None:
                seen[key + "_in"] = positional[pick_in]
            return out
        setattr(obj, method, inner)

    wrap(pipe.road_guidance, "update", "preview", 0)
    wrap(pipe.road_guidance_primary, "update", "primary", 0)
    wrap(pipe.guidance_selector, "update", "selected")
    wrap(pipe.pavement_motion_guidance, "update", "motion")
    wrap(pipe.guidance_source_selector, "update", "source")
    wrap(pipe.guidance_range, "update", "ranged")
    wrap(pipe.anchored_guidance, "update", "anchored")

    def centre(g):
        return None if g is None or not getattr(g, "valid", False) else g.center_ground

    def tag(g):
        return "-" if g is None or not getattr(g, "valid", False) else str(g.source)[:14]

    source.seek(max(0, args.start - args.warmup))
    index, frame = source.read()
    while frame is not None and index < args.start + args.frames:
        seen.clear()
        r = pipe.process(index, source.time_of(index), frame)
        if index >= args.start:
            road = r.road
            turn = r.vehicle_turn
            print(f"{index} road={road.status:<4} {road.confidence:.2f} {road.geometry_source[:12]:<12} deg={road.conf_parts.get('fit_degree', '-')} "
                  f"w={road.width:.1f} yaw={r.motion.yaw_rate_deg_s:+.1f} wiper={int(r.wiper_active)} ang={turn.angle_deg:+.1f} raw={turn.raw_angle_deg:+.1f}")
            print("   road.centre  ", at(road.center_ground))
            print("   road.ref     ", at(road.ref_ground))
            for key in ("primary_in", "preview_in"):
                g = seen.get(key)
                if g is not None:
                    print(f"   {key:<12} ", at(g.ref_ground), f"{g.status} {g.confidence:.2f} {g.geometry_source[:16]} w={g.width:.1f}")
            for key in ("primary", "preview", "selected", "motion", "source", "ranged", "anchored"):
                g = seen.get(key)
                extra = ""
                if g is not None and getattr(g, "valid", False):
                    extra = f"{tag(g)} c={g.confidence:.2f} tgt=({g.target_x_m:.1f},{g.target_y_m:+.2f}) len={g.distance_m:.1f}"
                print(f"   {key:<12} ", at(centre(g)), extra)
        index, frame = source.read()
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()


if __name__ == "__main__":
    main()
