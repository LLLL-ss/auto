"""Trial: keep the support through a short dropout of the motion observation (wiper sweep), as the angle itself
keeps using the last measured turn for bend_fusion.motion_hold_s.

  python simulate4.py before.pkl
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np

from simulate import RATIO, WHEELBASE, grade, observed, report, rolling


def support(rows, window=.3, need=3, agree=(3., .10), disagree=(12., .40), sigmas=2., hold=0., cap=.6):
    out = np.full(len(rows), np.nan)
    recent = deque()
    last = None                      # (t, yaw std, speed, confidence) of the newest observation
    for i, r in enumerate(rows):
        t = r["t"]
        if recent and t - recent[-1][0] > .35:
            recent.clear()
        if observed(r):
            recent.append((t, math.radians(r["p_yaw"]) / r["p_speed"]))
            last = (t, r["p_std"], r["p_speed"], r["p_conf"])
        while recent and recent[0][0] < t - 1. - 1e-9:
            recent.popleft()
        if not r["valid"] or r["angle"] is None or last is None or last[1] is None or not recent:
            continue
        age = t - last[0]
        if age > hold + 1e-9:
            continue
        values = [c for when, c in recent if when >= last[0] - window - 1e-9]
        if len(values) < need:
            continue
        z = WHEELBASE * float(np.median(values))
        measured = RATIO * math.degrees(math.atan(z))
        noise = math.hypot(RATIO * WHEELBASE / last[2] / (1. + z * z) * last[1],
                           RATIO * math.degrees(abs(z) / last[2] / (1. + z * z)) * .14)
        size = max(abs(measured), abs(r["angle"]))
        score = min(grade(abs(r["angle"] - measured) + sigmas * noise, max(agree[0], agree[1] * size),
                          max(disagree[0], disagree[1] * size)), last[3])
        out[i] = score if age <= 1e-9 else min(score, cap)
    return out


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)

    def rule(**options):
        def confidence(name, rows):
            road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
            return rolling(rows, np.fmax(road, support(rows, **options)))
        return confidence

    report("current observations only (as implemented)", data, rule())
    report("support kept for 0.25 s after the last observation, at most 0.60", data, rule(hold=.25))
    report("support kept for 0.4 s (bend_fusion.motion_hold_s), at most 0.60", data, rule(hold=.4))
    report("support kept for 0.6 s, at most 0.60", data, rule(hold=.6))
    for name in data:
        one = {name: data[name]}
        report(f"{name}: current observations only", one, rule())
        report(f"{name}: kept for 0.4 s", one, rule(hold=.4))


if __name__ == "__main__":
    main()
