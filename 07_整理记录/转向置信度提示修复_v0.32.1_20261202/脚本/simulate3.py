"""Trial of the proposed support score: the displayed angle against the median measured turn of the last 0.3 s,
on one scale that grows with the angle, with the measurement noise counted against the agreement.

  python simulate3.py base.pkl
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np

from simulate import RATIO, WHEELBASE, grade, observed, report, rolling


def support(rows, window=.3, need=3, agree=(3., .10), disagree=(12., .40), sigmas=2., scatter=False, strict=True):
    out = np.full(len(rows), np.nan)
    recent = deque()
    missing = None
    for i, r in enumerate(rows):
        t = r["t"]
        if recent and t - recent[-1][0] > .35:
            recent.clear()
        now = observed(r)
        if now:
            recent.append((t, math.radians(r["p_yaw"]) / r["p_speed"]))
        else:
            missing = t
        while recent and recent[0][0] < t - window - 1e-9:
            recent.popleft()
        if (not r["valid"] or r["angle"] is None or not now or len(recent) < need or r["p_std"] is None
                or strict and missing is not None and t - missing <= window + 1e-9):
            continue
        curvatures = np.array([c for _, c in recent])
        curvature = float(np.median(curvatures))
        measured = RATIO * math.degrees(math.atan(WHEELBASE * curvature))
        z = WHEELBASE * curvature
        speed = r["p_speed"]
        noise = math.hypot(RATIO * WHEELBASE / speed / (1. + z * z) * r["p_std"],
                           RATIO * math.degrees(abs(z) / speed / (1. + z * z)) * .14)
        if scatter:
            angles = RATIO * np.degrees(np.arctan(WHEELBASE * curvatures))
            noise = math.hypot(noise, 1.4826 * float(np.median(np.abs(angles - np.median(angles)))) / math.sqrt(len(angles)))
        size = max(abs(measured), abs(r["angle"]))
        gap = abs(r["angle"] - measured) + sigmas * noise
        out[i] = min(grade(gap, max(agree[0], agree[1] * size), max(disagree[0], disagree[1] * size)), r["p_conf"])
    return out


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)

    def rule(**options):
        def confidence(name, rows):
            road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
            return rolling(rows, np.fmax(road, support(rows, **options)))
        return confidence

    report("current rule", data, lambda name, rows: np.array([np.nan if r["confidence"] is None else r["confidence"] for r in rows], float))
    report("proposed: agree 3 deg / 10%, disagree 12 deg / 40%, gap + 2 sigma, 0.3 s, no missing observation in the window", data, rule())
    report("  with the scatter of the window in the noise", data, rule(scatter=True))
    report("  noise not counted", data, rule(sigmas=0.))
    report("  gap + 1 sigma", data, rule(sigmas=1.))
    report("  a missing observation in the window allowed (3 present)", data, rule(strict=False))
    report("  agree 2 / 8%, disagree 10 / 30%", data, rule(agree=(2., .08), disagree=(10., .30)))
    report("  agree 4 / 12%, disagree 16 / 50%", data, rule(agree=(4., .12), disagree=(16., .50)))
    report("  window 0.25 s (4 frames)", data, rule(window=.25))
    report("  window 0.5 s", data, rule(window=.5))


if __name__ == "__main__":
    main()
