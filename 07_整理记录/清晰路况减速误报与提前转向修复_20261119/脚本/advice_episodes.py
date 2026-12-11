"""Advice episodes of a replay (fsm_replay.py --save) against what the driver did with the speed.

  python advice_episodes.py --cache cache_base_slim --result fsm_cand.pkl [--video 29729_1] [--min 4] [--all]

There is no ground truth for the advice. The only independent signal is the driven speed read from the picture:
  * per episode: speed when it starts, lowest speed until 3 s after it ends, and the largest 1 s drop;
  * the other way round: stretches where the driver stands still or brakes hard while the advice is CRUISE.
Episodes are runs of one (state, cause); --min: shortest listed episode in frames.
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import fsm_replay as replay


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--result", type=Path, required=True)
    a.add_argument("--video", default=None)
    a.add_argument("--min", type=int, default=4)
    a.add_argument("--all", action="store_true", help="list every episode, not the 8 longest per cause")
    args = a.parse_args()
    import sys
    sys.path.insert(0, str(replay.APP))        # the cached rows hold objects of the application's classes
    with args.result.open("rb") as stream:
        saved = pickle.load(stream)
    for name, (rows, meta) in replay.load(args.cache, args.video).items():
        if name not in saved:
            continue
        result = saved[name]["result"][:len(rows)]
        rows = rows[:len(result)]
        n = len(rows)
        frames = np.array([r["frame"] for r in rows])
        speed = np.array([r["fsm"]["speed"] if r["fsm"]["speed"] is not None else np.nan for r in rows], float)*3.6
        kinds = [replay.kind(s, why) for s, why in result]
        print(f"\n===== {name}: {n} frames ({n/960.:.1f} min), speed known {100.*np.isfinite(speed).mean():.0f}%, "
              f"median {np.nanmedian(speed):.0f} km/h")
        episodes = defaultdict(list)
        start = 0
        for k in range(1, n+1):
            if k == n or kinds[k] != kinds[start]:
                if kinds[start] != "CRUISE":
                    episodes[kinds[start]].append((start, k-start))
                start = k
        for cause, items in sorted(episodes.items(), key=lambda kv: -sum(length for _, length in kv[1])):
            total = sum(length for _, length in items)
            short = sum(length < args.min for _, length in items)
            print(f"  {cause}: {total} frames ({100.*total/n:.2f}%), {len(items)} episodes, {short} shorter than {args.min} frames")
            listed = [e for e in items if e[1] >= args.min]
            if not args.all:
                listed = sorted(listed, key=lambda e: -e[1])[:8]
            for begin, length in sorted(listed):
                end = begin+length
                after = speed[begin:min(n, end+48)]
                v0 = speed[begin]
                low = np.nanmin(after) if np.isfinite(after).any() else np.nan
                window = speed[max(0, begin-16):min(n, end+48)]
                drop = np.nanmax(window[:-16]-window[16:]) if len(window) > 16 and np.isfinite(window).any() else np.nan
                reasons = Counter(why for _, why in result[begin:end]).most_common(1)[0][0]
                print(f"      {frames[begin]:6d}..{frames[end-1]:6d} {length/16.:5.1f} s  v {v0:4.0f} -> min {low:4.0f} km/h, "
                      f"max 1 s drop {drop:4.1f} | {reasons[:70]}")
        cruise = np.array([k == "CRUISE" for k in kinds])
        still = np.isfinite(speed) & (speed < 1.) & cruise
        runs = [(b, l) for b, l in replay.runs(still) if l >= 32]
        print(f"  driver stands still (< 1 km/h, >= 2 s) while the advice is CRUISE: {len(runs)} stretches, "
              f"{sum(l for _, l in runs)} frames")
        for begin, length in runs[:12]:
            print(f"      {frames[begin]:6d}..{frames[begin+length-1]:6d} {length/16.:5.1f} s")
        change = np.full(n, np.nan)
        change[16:] = speed[:-16]-speed[16:]
        braking = np.isfinite(change) & (change >= 8.) & cruise       # 8 km/h lost within 1 s
        runs = replay.runs(braking)
        print(f"  driver brakes (>= 8 km/h within 1 s) while the advice is CRUISE: {len(runs)} stretches")
        for begin, length in runs[:12]:
            print(f"      {frames[begin]:6d}..{frames[begin+length-1]:6d}  v {speed[max(0, begin-16)]:4.0f} -> {speed[begin+length-1]:4.0f} km/h")


if __name__ == "__main__":
    main()
