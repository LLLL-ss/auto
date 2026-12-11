"""What the cache holds for some frames: keys, road geometry summary, reference path.

  python rowinfo.py --video 29415_1 --frames 2901,2907,2915 [--keys]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
sys.path.insert(0, str(APP))
HERE = Path(__file__).resolve().parent


def short(value, depth=0):
    if isinstance(value, np.ndarray):
        return f"array{value.shape} {value.dtype}"
    if isinstance(value, dict):
        if depth >= 1:
            return "{" + ", ".join(f"{k}" for k in list(value)[:30]) + "}"
        return "{" + ", ".join(f"{k}: {short(v, depth + 1)}" for k, v in list(value.items())[:40]) + "}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]" if len(value) > 6 else repr(value)[:120]
    text = repr(value)
    return text if len(text) <= 120 else type(value).__name__


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--frames", required=True)
    a.add_argument("--cache", default="cache_base")
    a.add_argument("--keys", action="store_true")
    args = a.parse_args()
    wanted = sorted(int(x) for x in args.frames.split(","))
    folder = HERE / args.cache / ("云E" + args.video)
    loaded = {}
    for frame in wanted:
        start = frame // 400 * 400
        if start not in loaded:
            with (folder / f"chunk_{start:06d}.pkl").open("rb") as stream:
                loaded[start] = {f["frame"]: f for f in pickle.load(stream)}
        f = loaded[start][frame]
        print(f"\n===== frame {frame}")
        if args.keys:
            for key, value in f.items():
                print(f"  {key}: {short(value)}")
            continue
        for key in ("road_status", "road_conf", "road_reason", "road_parts", "road", "road_info", "wiper", "speed"):
            if key in f:
                print(f"  {key}: {short(f[key])}")


if __name__ == "__main__":
    main()
