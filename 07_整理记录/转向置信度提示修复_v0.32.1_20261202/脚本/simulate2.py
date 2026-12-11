"""Compare ways of combining the road evidence with the support by the measured turn (offline, as simulate.py).

  python simulate2.py base.pkl
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from simulate import motion_support, report, rolling


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    cache = {}

    def parts(name, rows):
        if name not in cache:
            road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
            cache[name] = (road, motion_support(rows))
        return cache[name]

    def rule(combine, window=1.):
        def confidence(name, rows):
            road, support = parts(name, rows)
            return rolling(rows, combine(road, support), window=window)
        return confidence

    report("current rule", data, lambda name, rows: np.array([np.nan if r["confidence"] is None else r["confidence"] for r in rows], float))
    report("A  max(road evidence, support)", data, rule(np.fmax))
    report("B  support where there is a measured turn, road evidence otherwise", data,
           rule(lambda road, support: np.where(np.isfinite(support), support, road)))
    report("C  mean of both where there is a measured turn", data,
           rule(lambda road, support: np.where(np.isfinite(support), .5 * (road + support), road)))
    report("D  support, but not below road evidence - 0.25", data,
           rule(lambda road, support: np.where(np.isfinite(support), np.fmax(support, road - .25), road)))
    report("A with a 0.5 s window", data, rule(np.fmax, window=.5))
    report("B with a 0.5 s window", data, rule(lambda road, support: np.where(np.isfinite(support), support, road), window=.5))


if __name__ == "__main__":
    main()
