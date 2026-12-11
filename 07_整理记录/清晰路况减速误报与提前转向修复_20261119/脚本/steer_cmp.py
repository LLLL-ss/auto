"""Compare two steering replays frame by frame, and their low-confidence banners.

  python steer_cmp.py steer_base.pkl steer_cand.pkl
"""
from __future__ import annotations

import pickle
import sys

import numpy as np

from steer_calib import error_of
from steer_stats import FPS, runs, series


def banner(rows):
    s = series(rows)
    error = error_of(s)
    low = s["valid"] & (s["confidence"] < .5)
    inside, outside = error[low & np.isfinite(error)], error[s["valid"] & ~low & np.isfinite(error)]
    return dict(valid=int(s["valid"].sum()), low=int(low.sum()), runs=len(runs(low)), inside=inside, outside=outside,
                short=sum(1 for _, length in runs(low) if length <= 4))


def text(item, minutes):
    def stats(values):
        return f"median {np.median(values):5.2f} p90 {np.percentile(values, 90):6.2f} (n={len(values)})" if len(values) > 4 else "-"
    return (f"banner {100. * item['low'] / max(1, item['valid']):5.1f}% of valid, {item['runs'] / minutes:5.1f}/min "
            f"({item['short']} of {item['runs']} at most 4 frames); error inside {stats(item['inside'])}, outside {stats(item['outside'])}")


def main():
    with open(sys.argv[1], "rb") as stream:
        a = pickle.load(stream)
    with open(sys.argv[2], "rb") as stream:
        b = pickle.load(stream)
    total = [dict(valid=0, low=0, runs=0, short=0, inside=[], outside=[]) for _ in range(2)]
    minutes_all = 0.
    for name in a:
        rows_a, rows_b = a[name], b[name]
        n = min(len(rows_a), len(rows_b))
        rows_a, rows_b = rows_a[:n], rows_b[:n]
        differ = {key: 0 for key in ("valid", "angle", "direction", "status", "confidence")}
        for x, y in zip(rows_a, rows_b):
            for key in differ:
                u, v = x[key], y[key]
                same = (u == v) or (isinstance(u, float) and isinstance(v, float) and abs(u - v) < 1e-9)
                differ[key] += not same
        minutes = n / FPS / 60.
        minutes_all += minutes
        print(f"\n===== {name}: {n} frames; frames that differ: " + " ".join(f"{k}={v}" for k, v in differ.items()))
        for label, rows, item in (("first ", rows_a, total[0]), ("second", rows_b, total[1])):
            result = banner(rows)
            print(f"  {label}: {text(result, minutes)}")
            for key in ("valid", "low", "runs", "short"):
                item[key] += result[key]
            item["inside"].append(result["inside"])
            item["outside"].append(result["outside"])
    print("\nALL videos:")
    for label, item in (("first ", total[0]), ("second", total[1])):
        item["inside"], item["outside"] = np.concatenate(item["inside"]), np.concatenate(item["outside"])
        print(f"  {label}: {text(item, minutes_all)}")


if __name__ == "__main__":
    main()
