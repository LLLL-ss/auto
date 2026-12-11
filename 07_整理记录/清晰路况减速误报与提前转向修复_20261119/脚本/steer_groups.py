"""Does a limiting factor of the per-frame evidence score really go with a larger error?

  python steer_groups.py steer_base.pkl [--videos 29415_1,29729_1] [--min 30]

Frames are compared within the same size of turn (driven steering angle), because errors grow with the angle:
straight <5 deg, gentle 5-20, bend 20-60, sharp >60. For every group of low-evidence frames (score < 0.5) the error of
the suggestion against the driven angle is set against the frames whose evidence score is 0.5 or more.
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from steer_calib import error_of
from steer_low import cause
from steer_stats import series

BUCKETS = (("straight <5", 0., 5.), ("gentle 5-20", 5., 20.), ("bend 20-60", 20., 60.), ("sharp >60", 60., 1e9))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--videos", default=None)
    a.add_argument("--min", type=int, default=30)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    wanted = set(args.videos.split(",")) if args.videos else None
    groups = defaultdict(lambda: defaultdict(list))
    frames = 0
    for name, rows in data.items():
        if wanted and name not in wanted:
            continue
        s = series(rows)
        error = error_of(s)
        size = np.abs(s["ref"])
        for i, r in enumerate(rows):
            if not r["valid"] or not np.isfinite(error[i]) or not np.isfinite(size[i]):
                continue
            frames += 1
            bucket = next(label for label, low, high in BUCKETS if low <= size[i] < high)
            groups[bucket][cause(r)].append(error[i])
    print(f"{frames} valid frames with a driven angle ({', '.join(sorted(wanted)) if wanted else 'all videos'})")
    for label, _, _ in BUCKETS:
        items = groups.get(label)
        if not items:
            continue
        good = np.array(items.get("(frame itself confident)", []))
        total = sum(len(v) for v in items.values())
        if len(good) < args.min:
            print(f"\n{label}: {total} frames, too few confident frames ({len(good)}) to compare")
            base_median = base_p90 = float("nan")
        else:
            base_median, base_p90 = float(np.median(good)), float(np.percentile(good, 90))
            print(f"\n{label}: {total} frames; evidence >= 0.5: n={len(good)} error median {base_median:.2f} p90 {base_p90:.2f}")
        for key, values in sorted(items.items(), key=lambda item: -len(item[1])):
            if key == "(frame itself confident)" or len(values) < args.min:
                continue
            values = np.array(values)
            median, p90 = float(np.median(values)), float(np.percentile(values, 90))
            verdict = ""
            if np.isfinite(base_median):
                worse = median > 1.5 * base_median + .5 or p90 > 1.5 * base_p90 + 1.
                verdict = "larger error" if worse else "no larger than confident frames"
            print(f"  {100. * len(values) / total:5.1f}%  {key:44s} n={len(values):5d} median {median:6.2f} p90 {p90:7.2f}  {verdict}")


if __name__ == "__main__":
    main()
