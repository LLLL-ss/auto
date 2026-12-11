"""Traffic-light evidence behind every confirmed light state in the cached rows.

  python signal_stats.py --cache cache_base_slim [--video 29729_1]

Per episode of a confirmed state (red / yellow / green): frames, duration, and of the lamps that produced it
(colour equal to the state, relevant): number of frames with one, detector score (median, max), lamp size in
pixels (median, max), shapes. Also every frame-level lamp of a colour that never became a confirmed state.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import fsm_replay as replay


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--video", default=None)
    args = a.parse_args()
    sys.path.insert(0, str(replay.APP))
    for name, (rows, meta) in replay.load(args.cache, args.video).items():
        signals = [r["fsm"]["signal"] for r in rows]
        frames = [r["frame"] for r in rows]
        speed = [r["fsm"]["speed"]*3.6 if r["fsm"]["speed"] is not None else float("nan") for r in rows]
        states = [getattr(s, "state", "none") if s is not None else "none" for s in signals]
        print(f"\n===== {name}: {len(rows)} frames; states {dict(Counter(states))}")
        start = 0
        for k in range(1, len(rows)+1):
            if k == len(rows) or states[k] != states[start]:
                state = states[start]
                if state not in ("none", ""):
                    # the lamps that led to the confirmation lie in the window before it as well
                    first = max(0, start-12)
                    lamps = [(i, lamp) for i in range(first, k) for lamp in (signals[i].lamps if signals[i] is not None else [])
                             if lamp.color == state]
                    relevant = [(i, lamp) for i, lamp in lamps if lamp.relevant]
                    use = relevant or lamps
                    scores = np.array([lamp.score for _, lamp in use]) if use else np.array([np.nan])
                    sizes = np.array([lamp.size_px for _, lamp in use]) if use else np.array([np.nan])
                    heights = np.array([lamp.box[3]-lamp.box[1] for _, lamp in use]) if use else np.array([np.nan])
                    shapes = Counter(lamp.shape for _, lamp in use)
                    seen = len({i for i, _ in use})
                    raw = sum(getattr(signals[i], "raw_state", "") == state for i in range(start, k))
                    print(f"  {state:6s} {frames[start]:6d}..{frames[k-1]:6d} {(k-start)/16.:5.1f} s  v {speed[start]:3.0f}->{speed[k-1]:3.0f}  "
                          f"raw {raw:4d}/{k-start:<4d} lamp frames {seen:4d}  score med {np.median(scores):.2f} max {scores.max():.2f}  "
                          f"size med {np.median(sizes):4.1f} max {sizes.max():4.1f} px  box h med {np.median(heights):4.0f}  shapes {dict(shapes)}")
                start = k
        stray = Counter()
        for i, s in enumerate(signals):
            if s is None or states[i] != "none":
                continue
            for lamp in s.lamps:
                stray[(lamp.color, lamp.shape, bool(lamp.relevant))] += 1
        print("  lamps in frames without a confirmed state:", dict(stray))


if __name__ == "__main__":
    main()
