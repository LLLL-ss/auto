"""After the change: the frames in which the suggestion is far from the driven angle, by this frame's two kinds of
evidence and by how long the deviation lasts; and how the two scores relate to the deviation over all frames.

  python off_after.py final\\after.pkl
"""
from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from simulate import OFF_DEG, OFF_SHARE
from steer_calib import describe, error_of
from steer_stats import runs, series


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    table = Counter()
    lengths = Counter()
    shown = Counter()
    by_support, by_road = {}, {}
    valid_total = 0
    for name, rows in data.items():
        s = series(rows)
        error = error_of(s)
        ref = np.abs(s["ref"])
        ok = s["valid"]
        valid_total += int(ok.sum())
        low = ok & (s["confidence"] < .5)
        with np.errstate(invalid="ignore"):
            off = ok & np.isfinite(error) & (error > np.maximum(OFF_DEG, OFF_SHARE * np.where(np.isfinite(ref), ref, 0.)))
        for start, length in runs(off):
            key = "at most 0.5 s" if length <= 8 else "0.5 to 1 s" if length <= 16 else "longer than 1 s"
            lengths[key] += length
            shown[key] += int(low[start:start + length].sum())
        for i in np.flatnonzero(ok):
            r = rows[i]
            road = "road evidence >= 0.5" if (r["road_score"] or 0.) >= .5 else "road evidence < 0.5"
            support = ("no support score" if r["support"] is None else "support >= 0.5" if r["support"] >= .5
                       else "support < 0.5")
            if off[i]:
                table[(road, support)] += 1
            if np.isfinite(error[i]):
                by_support.setdefault(support, []).append(error[i])
                by_road.setdefault(road, []).append(error[i])
    total = sum(table.values())
    print(f"{valid_total} frames with a suggestion; suggestion off in {total} ({100. * total / valid_total:.2f}%)")
    print("\noff frames by this frame's evidence (frame scores, before the median of the last second)")
    for (road, support), count in table.most_common():
        print(f"  {count:5d} ({100. * count / total:4.1f}%)  {road:22s} {support}")
    print("\noff frames by the length of the deviation, and the share of them with the banner")
    for key in ("at most 0.5 s", "0.5 to 1 s", "longer than 1 s"):
        print(f"  {key:16s} {lengths[key]:5d} frames ({100. * lengths[key] / total:4.1f}%)  banner on {100. * shown[key] / max(1, lengths[key]):4.1f}%")
    print("\nerror of the suggestion against the driven angle, all frames with a suggestion")
    for key in ("support >= 0.5", "support < 0.5", "no support score"):
        print(f"  {key:22s} {describe(np.array(by_support.get(key, [])))}")
    for key in ("road evidence >= 0.5", "road evidence < 0.5"):
        print(f"  {key:22s} {describe(np.array(by_road.get(key, [])))}")


if __name__ == "__main__":
    main()
