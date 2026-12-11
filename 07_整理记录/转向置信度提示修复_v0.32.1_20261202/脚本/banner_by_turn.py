"""Share of frames with the low-confidence banner, by how much the vehicle is turning.

  python banner_by_turn.py steer_base.pkl steer_cand.pkl

Buckets by the driven steering angle (from the measured yaw rate): straight <5 deg, gentle 5-20, bend 20-60,
sharp >60, and frames without a driven angle (slow or no motion measurement).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from steer_stats import series

BUCKETS = (("straight <5", 0., 5.), ("gentle 5-20", 5., 20.), ("bend 20-60", 20., 60.), ("sharp >60", 60., 1e9))


def main():
    for path in sys.argv[1:]:
        with Path(path).open("rb") as stream:
            data = pickle.load(stream)
        counts = {label: [0, 0, 0] for label, _, _ in BUCKETS}
        counts["no driven angle"] = [0, 0, 0]
        per_video = {}
        for name, rows in data.items():
            ref = np.abs(series(rows)["ref"])
            mine = {label: [0, 0] for label in counts}
            starts = 0
            previous = False
            for i, r in enumerate(rows):
                if not r["valid"]:
                    previous = False
                    continue
                label = "no driven angle" if not np.isfinite(ref[i]) else next(l for l, low, high in BUCKETS if low <= ref[i] < high)
                low = (r["confidence"] or 0.) < .5
                counts[label][0] += 1
                counts[label][1] += int(low)
                counts[label][2] += int(low and not previous)
                mine[label][0] += 1
                mine[label][1] += int(low)
                previous = low
            per_video[name] = mine
        total = sum(v[0] for v in counts.values())
        print(f"\n{Path(path).stem}: {total} frames with a suggestion")
        for label, (n, low, begun) in counts.items():
            each = "  ".join(f"{name} {100. * m[label][1] / max(1, m[label][0]):4.1f}%" for name, m in per_video.items())
            print(f"  {label:16s} {n:6d} frames ({100. * n / max(1, total):4.1f}%)  banner on {100. * low / max(1, n):5.1f}%  begins {begun:4d} times | {each}")


if __name__ == "__main__":
    main()
