"""Length of the pavement-checked corridor on frames whose road geometry was not measured (moving frames only).

  python corridor_len.py [--cache cache_base_slim]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fsm_replay import APP, load, pct, verified

WEIGHTS = {"coverage": 1.0, "bilateral": 0.8, "fit": 1.0, "inlier": 0.8, "seg": 0.6, "range": 0.8, "temporal": 1.0}


def measured(road):
    keys = [k for k in road["parts"] if k in WEIGHTS]
    if not keys:
        return road["confidence"]
    return float(np.exp(sum(WEIGHTS[k] * np.log(max(road["parts"][k], 1e-3)) for k in keys) / sum(WEIGHTS[k] for k in keys)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, default=Path("cache_base_slim"))
    args = a.parse_args()
    sys.path.insert(0, str(APP))
    for name, (rows, _) in load(args.cache).items():
        lengths, seconds, sources = [], [], {}
        unmeasured = 0
        for row in rows:
            road, speed = row["road"], row["fsm"]["speed"]
            if np.isfinite(speed) and speed <= .8:
                continue
            good = road["status"] == "ok" or (road["status"] == "low" and measured(road) >= .45)
            if good:
                continue
            unmeasured += 1
            if not verified(row):
                continue
            g = row["anchored"]
            length = g["length"] or 0.
            lengths.append(length)
            seconds.append(length / speed if np.isfinite(speed) and speed > .8 else np.nan)
            sources[g["source"]] = sources.get(g["source"], 0) + 1
        lengths, seconds = np.array(lengths), np.array(seconds)
        print(f"\n{name}: {len(rows)} frames; geometry not measured while moving: {unmeasured} ({pct(unmeasured, len(rows)).strip()}), "
              f"of these with a checked corridor: {len(lengths)} ({pct(len(lengths), unmeasured).strip()})")
        if len(lengths):
            q = np.percentile(lengths, [1, 5, 25, 50])
            s = np.nanpercentile(seconds, [1, 5, 25, 50])
            print(f"  corridor length m: p1 {q[0]:.1f} p5 {q[1]:.1f} p25 {q[2]:.1f} median {q[3]:.1f}; shorter than 5 m: {pct((lengths < 5).sum(), len(lengths)).strip()}, "
                  f"than 8 m: {pct((lengths < 8).sum(), len(lengths)).strip()}")
            print(f"  as travel time s:  p1 {s[0]:.2f} p5 {s[1]:.2f} p25 {s[2]:.2f} median {s[3]:.2f}; under 1.0 s: {pct((seconds < 1.).sum(), len(lengths)).strip()}, "
                  f"under 1.5 s: {pct((seconds < 1.5).sum(), len(lengths)).strip()}")
            print("  sources:", " ".join(f"{k}={v}" for k, v in sorted(sources.items(), key=lambda item: -item[1])))


if __name__ == "__main__":
    main()
