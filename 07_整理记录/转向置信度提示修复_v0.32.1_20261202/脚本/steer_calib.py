"""Is the steering confidence informative? Error of the suggestion against the driven angle, by confidence.

  python steer_calib.py steer_base.pkl [--video V] [--threshold 0.5]

The driven angle is taken half a second later as well (the suggestion looks ahead), and the smaller of both errors
is used, so a correct early suggestion is not counted as an error.
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from steer_stats import FPS, pct, runs, series


def error_of(s, lead=8):
    angle, ref = s["angle"], s["ref"]
    n = len(angle)
    best = np.abs(angle - ref)
    for k in range(1, lead + 1):
        later = np.full(n, np.nan)
        later[:n - k] = ref[k:]
        best = np.fmin(best, np.abs(angle - later))
    return best


def describe(values):
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return f"n={len(values):5d}"
    return f"n={len(values):5d} mean {values.mean():5.2f} median {np.median(values):5.2f} p90 {np.percentile(values, 90):5.2f}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--threshold", type=float, default=.5)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    pooled = defaultdict(list)
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        s = series(rows)
        error = error_of(s)
        valid = s["valid"] & np.isfinite(error)
        confidence = s["confidence"]
        low = s["valid"] & (confidence < args.threshold)
        print(f"\n===== {name}: {len(rows)} frames; error of the suggestion against the driven angle (deg)")
        for label, keep in (("confidence <0.35", confidence < .35), ("0.35..0.5", (confidence >= .35) & (confidence < .5)),
                            ("0.5..0.7", (confidence >= .5) & (confidence < .7)), (">=0.7", confidence >= .7)):
            print(f"  {label:18s} {describe(error[valid & keep])}")
            pooled[label].append(error[valid & keep])
        lengths = [length for _, length in runs(low)]
        bins = Counter("1" if l == 1 else "2-4" if l <= 4 else "5-8" if l <= 8 else "9-16" if l <= 16 else "17-48" if l <= 48 else "49+" for l in lengths)
        print(f"  low-confidence runs: {len(lengths)} ({len(lengths) / (len(rows) / FPS / 60.):.1f}/min) " +
              " ".join(f"{k}:{bins.get(k, 0)}" for k in ("1", "2-4", "5-8", "9-16", "17-48", "49+")) +
              f"; frames in runs of at most 8 frames: {pct(sum(l for l in lengths if l <= 8), max(1, sum(lengths)))}")
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            if low[i]:
                key = ("wiper" if r["wiper"] else "clear", r["status"], r["corridor_source"][:26], (r["confidence_reason"] or "-")[:20])
                groups[key].append(error[i])
        for key, values in sorted(groups.items(), key=lambda item: -len(item[1]))[:14]:
            print(f"    {pct(len(values), int(low.sum()))} {key[0]:5s} {key[1]:17s} {key[2]:26s} {key[3]:20s} {describe(np.array(values))}")
        wiper = np.array([r["wiper"] for r in rows])
        print(f"  wiper frames {pct(wiper.sum(), len(rows))}; low among wiper frames {pct((low & wiper).sum(), (s['valid'] & wiper).sum())}, "
              f"among clear frames {pct((low & ~wiper).sum(), (s['valid'] & ~wiper).sum())}")
    print("\nALL videos:")
    for label, parts in pooled.items():
        print(f"  {label:18s} {describe(np.concatenate(parts))}")


if __name__ == "__main__":
    main()
