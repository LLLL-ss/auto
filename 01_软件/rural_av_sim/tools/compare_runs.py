"""Before/after on the same frames, with "moving" taken from the recovered speed of the new run.

The earlier scores counted a frame as moving only when a speed reading existed,
so a blank caused by a missing reading never showed up. Here both runs are
joined on the frame number and judged with the new run's speed.
Usage: python tools/compare_runs.py --before <csv dir> --after <csv dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]


def runs(flag):
    out, n, i = [], len(flag), 0
    while i < n:
        if flag[i]:
            j = i
            while j < n and flag[j]:
                j += 1
            out.append(j-i)
            i = j
        else:
            i += 1
    return np.array(out or [0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()
    print(f"{'video':<10} {'moving':>7} | {'no corridor':>21} | {'no angle':>21} | {'blank runs>=8f':>15} | {'longest (s)':>13} | "
          f"{'speed missing':>15}")
    for video in VIDEOS:
        a = pd.read_csv(args.before/f"{video}.csv", encoding="utf-8-sig")
        b = pd.read_csv(args.after/f"{video}.csv", encoding="utf-8-sig")
        m = a.merge(b, on="frame", suffixes=("_a", "_b")).sort_values("frame")
        speed = pd.to_numeric(m.speed_b, errors="coerce")
        moving = (speed > 2.).to_numpy()
        cells = []
        for key in ("shown", "steer_valid"):
            before, after = (m[key+"_a"] == 0).to_numpy() & moving, (m[key+"_b"] == 0).to_numpy() & moving
            cells.append(f"{before.sum():>6} -> {after.sum():<5} ({100*before.mean():.1f}%->{100*after.mean():.1f}%)"[:21])
        before, after = (m.shown_a == 0).to_numpy() & moving, (m.shown_b == 0).to_numpy() & moving
        ra, rb = runs(before), runs(after)
        missing_a = pd.to_numeric(m.speed_a, errors="coerce").isna().sum()
        missing_b = speed.isna().sum()
        print(f"{video[-8:]:<10} {int(moving.sum()):>7} | {cells[0]:>21} | {cells[1]:>21} | {int((ra >= 8).sum()):>6} -> {int((rb >= 8).sum()):<5} | "
              f"{ra.max()/16:>5.1f} -> {rb.max()/16:<4.1f} | {missing_a:>6} -> {missing_b:<5}")


if __name__ == "__main__":
    main()
