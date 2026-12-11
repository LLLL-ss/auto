"""Frames where the shown turn is opposite to the turn being driven (S-bends: the old direction shown too long).

  python opposite.py steer_base.pkl steer_cand.pkl [--list 12]

  opposite   suggestion 6 deg or more to one side while the vehicle steers 6 deg or more to the other
             (driven angle from the measured yaw rate and speed, smoothed over 9 frames)
  stale      the same, suggestion 20 deg or more
  hidden     no suggestion while the vehicle steers 6 deg or more (includes the pause after a direction change)
Each: frames, share of frames with a driven angle, episodes (runs of consecutive frames).
With --list: the longest opposite episodes of each file.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

from steer_stats import series


def runs(mask, frames):
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and (start is None or frames[i] != frames[i-1]+1):
            if start is not None:
                out.append((start, i-1))
            start = i
        elif not flag and start is not None:
            out.append((start, i-1))
            start = None
    if start is not None:
        out.append((start, len(mask)-1))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("files", nargs="+", type=Path)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    print(f"{'file':12s} {'video':8s}   known |   opposite            |   stale               |   hidden")
    for path in args.files:
        with path.open("rb") as stream:
            data = pickle.load(stream)
        total = np.zeros(7, int)
        listed = []
        for name, rows in data.items():
            s = series(rows)
            frames = np.array([r["frame"] for r in rows])
            ref, angle = s["ref"], s["angle"]
            known = np.isfinite(ref)
            with np.errstate(invalid="ignore"):
                opposite = known & np.isfinite(angle) & (np.abs(angle) >= 6.) & (np.abs(ref) >= 6.) & (angle*ref < 0.)
                stale = opposite & (np.abs(angle) >= 20.)
                hidden = known & ~np.isfinite(angle) & (np.abs(ref) >= 6.)
            cells = [int(known.sum())]
            for mask in (opposite, stale, hidden):
                cells += [int(mask.sum()), len(runs(mask, frames))]
            total += cells
            n = max(cells[0], 1)
            print(f"{path.stem:12s} {name:8s} {cells[0]:7d} | {cells[1]:5d} {100.*cells[1]/n:5.2f}% {cells[2]:4d} ep | "
                  f"{cells[3]:5d} {100.*cells[3]/n:5.2f}% {cells[4]:4d} ep | {cells[5]:5d} {100.*cells[5]/n:5.2f}% {cells[6]:4d} ep")
            for first, last in runs(opposite, frames):
                listed.append((last-first+1, name, int(frames[first]), int(frames[last]),
                               float(angle[first]), float(ref[first]), float(angle[last]), float(ref[last])))
        n = max(int(total[0]), 1)
        print(f"{path.stem:12s} {'ALL':8s} {total[0]:7d} | {total[1]:5d} {100.*total[1]/n:5.2f}% {total[2]:4d} ep | "
              f"{total[3]:5d} {100.*total[3]/n:5.2f}% {total[4]:4d} ep | {total[5]:5d} {100.*total[5]/n:5.2f}% {total[6]:4d} ep")
        for length, name, first, last, a0, r0, a1, r1 in sorted(listed, reverse=True)[:args.list]:
            print(f"      {name} {first}-{last} ({length} fr): shown {a0:+.0f} -> {a1:+.0f} deg, driven {r0:+.0f} -> {r1:+.0f} deg")


if __name__ == "__main__":
    main()
