"""How long does the motion observation stay away (wiper sweeps and other dropouts), and how often?

  python wiper_gaps.py after.pkl
"""
from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from simulate import observed
from steer_stats import FPS, runs


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    for name, rows in data.items():
        valid = np.array([r["valid"] for r in rows])
        seen = np.array([bool(observed(r)) for r in rows])
        guard = np.array([r["p_guard"] for r in rows])
        support = np.array([r["support"] is not None for r in rows])
        gaps = [length for start, length in runs(valid & ~seen)]
        guards = [length for start, length in runs(valid & guard)]
        bins = Counter("1" if l == 1 else "2-3" if l <= 3 else "4-6" if l <= 6 else "7-10" if l <= 10 else "11-16" if l <= 16 else "17+" for l in gaps)
        print(f"{name}: {int(valid.sum())} frames with a suggestion; no accepted motion observation in {int((valid & ~seen).sum())} "
              f"({100. * (valid & ~seen).sum() / valid.sum():.1f}%), wiper guard in {int((valid & guard).sum())} "
              f"({100. * (valid & guard).sum() / valid.sum():.1f}%); no support score in {int((valid & ~support).sum())} "
              f"({100. * (valid & ~support).sum() / valid.sum():.1f}%)")
        print(f"   gaps without observation: {len(gaps)} ({len(gaps) / (len(rows) / FPS / 60.):.1f}/min), frames per gap: "
              + " ".join(f"{k}:{bins.get(k, 0)}" for k in ("1", "2-3", "4-6", "7-10", "11-16", "17+"))
              + f"; wiper guard runs {len(guards)}, median {np.median(guards) if guards else 0:.0f} frames")
        starts = [start for start, _ in runs(valid & ~seen)]
        if len(starts) > 5:
            spacing = np.diff(starts)
            print(f"   spacing between gap starts: median {np.median(spacing) / FPS:.2f} s, p25 {np.percentile(spacing, 25) / FPS:.2f} s")


if __name__ == "__main__":
    main()
