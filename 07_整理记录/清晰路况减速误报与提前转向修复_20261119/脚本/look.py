"""Compact per-frame listing of a steer_replay file.

  python look.py steer_base_29415_1.pkl --video 29415_1 --start 2890 --count 40 [--step 1] [--paths]

Columns: frame, speed km/h, driven angle now and the mean of the next 1 s / 2 s / 3 s, shown angle, raw target angle,
status, target (forward, left) m; with --paths the lateral offset (m, left +) of the shown corridor and of the road
guidance it was built from at 8/12/16/20/24 m.
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

from steer_stats import series


def text(values):
    return " ".join("  nan" if not math.isfinite(v) else f"{v:+5.2f}" for v in values)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", required=True)
    a.add_argument("--start", type=int, required=True)
    a.add_argument("--count", type=int, default=40)
    a.add_argument("--step", type=int, default=1)
    a.add_argument("--paths", action="store_true")
    args = a.parse_args()
    with args.file.open("rb") as stream:
        rows = pickle.load(stream)[args.video]
    s = series(rows)
    ref = s["ref"]
    index = {r["frame"]: i for i, r in enumerate(rows)}
    for frame in range(args.start, args.start + args.count, args.step):
        i = index.get(frame)
        if i is None:
            continue
        r = rows[i]
        ahead = []
        for seconds in (1, 2, 3):
            part = ref[i + 16 * (seconds - 1):i + 16 * seconds]
            part = part[np.isfinite(part)]
            ahead.append(float(part.mean()) if len(part) else math.nan)
        tx, ty = r["target"]
        line = (f"{frame:6d} v={r['speed'] * 3.6:4.1f} driven {ref[i]:+6.1f} next1-3s {text(ahead)} | "
                f"{'ok' if r['valid'] else '--'} shown {(r['angle'] or 0.):+6.2f} raw {(r['raw'] or 0.):+6.2f} {r['status'][:13]:13s} "
                f"T=({(tx if tx is not None else math.nan):4.1f},{(ty if ty is not None else math.nan):+5.2f}) {r['g_source'][:12]:12s}")
        if args.paths:
            line += f" | shown {text(r['g_y'])} | road {text(r['s_y'])}"
        print(line + (" W" if r["wiper"] else ""))


if __name__ == "__main__":
    main()
