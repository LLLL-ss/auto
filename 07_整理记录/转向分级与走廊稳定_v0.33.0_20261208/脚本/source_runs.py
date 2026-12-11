"""Run lengths of the corridor source and of pavement_unverified while valid, from the 2026-11-19 cache.

  python source_runs.py [--cache DIR]
"""
from __future__ import annotations

import argparse
import glob
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2] / "01_软件" / "rural_av_sim"
CACHE = Path(r"D:\codex_paper\output\clear-road-20261119\cache_base")
sys.path.insert(0, str(APP))


def runs(values):
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((values[start], i - start))
            start = i
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=CACHE)
    args = p.parse_args()
    lengths = defaultdict(list)
    unverified = defaultdict(list)
    short_between = Counter()
    for folder in sorted(x for x in args.cache.iterdir() if x.is_dir()):
        rows = []
        for chunk in sorted(glob.glob(str(folder / "chunk_*.pkl"))):
            with open(chunk, "rb") as s:
                rows += pickle.load(s)
        src = [(f["old"].source if f["old"] is not None and f["old"].valid else "-") for f in rows]
        unv = [(bool(getattr(f["old"], "pavement_unverified", False)) if f["old"] is not None and f["old"].valid
                else None) for f in rows]
        r = runs(src)
        for k, (s, n) in enumerate(r):
            lengths[s].append(n)
            if 0 < k < len(r) - 1 and n <= 3 and r[k - 1][0] == r[k + 1][0] and s != "-":
                short_between[(r[k - 1][0], s)] += 1
        for s, n in runs(unv):
            unverified[s].append(n)
    print("source run length (frames @16 fps): count / median / share of runs <=3 frames / share of frames in runs <=3")
    for s, v in sorted(lengths.items(), key=lambda kv: -sum(kv[1])):
        v = np.array(v)
        print(f"  {s:38s} {len(v):6d} {np.median(v):6.1f} {np.mean(v <= 3):6.1%} {v[v <= 3].sum() / v.sum():6.1%}")
    print("1-3 frame excursions inside another source (outer, inner):", dict(short_between.most_common(6)))
    print("pavement_unverified run length:")
    for s, v in unverified.items():
        v = np.array(v)
        print(f"  {s!s:6s} {len(v):6d} median {np.median(v):.1f} runs<=3 {np.mean(v <= 3):.1%}")


if __name__ == "__main__":
    main()
