"""Trial: during the wiper guard most frames still carry a real motion observation (status observed), only flagged
as inside the wiper pass or its recovery window. Count those for the support, at a limited score?

  python simulate5.py before.pkl
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np

from simulate import OFF_DEG, OFF_SHARE, RATIO, WHEELBASE, grade, report, rolling
from steer_calib import describe, error_of
from steer_stats import series


def seen(r, guarded_too):
    return (r["p_valid"] and r["p_source"] == "constant_speed_yaw" and r["p_status"] == "observed"
            and (guarded_too or not r["p_guard"]) and r["p_yaw"] is not None and r["p_speed"] is not None
            and r["p_speed"] > 2. and r["p_conf"] is not None and r["p_conf"] >= .45)


def support(rows, guarded=False, hold=.4, cap=.6, window=.3, need=3, clear_needed=0):
    out = np.full(len(rows), np.nan)
    recent = deque()                 # (t, curvature, guarded)
    last = None
    for i, r in enumerate(rows):
        t = r["t"]
        if recent and t - recent[-1][0] > .35:
            recent.clear()
        if seen(r, guarded):
            recent.append((t, math.radians(r["p_yaw"]) / r["p_speed"], bool(r["p_guard"])))
            last = (t, r["p_std"], r["p_speed"], r["p_conf"])
        while recent and recent[0][0] < t - 1. - 1e-9:
            recent.popleft()
        if not r["valid"] or r["angle"] is None or last is None or last[1] is None or not recent:
            continue
        age = t - last[0]
        if age > hold + 1e-9:
            continue
        values = [(c, g) for when, c, g in recent if when >= last[0] - window - 1e-9]
        if len(values) < need or sum(not g for _, g in values) < clear_needed:
            continue
        z = WHEELBASE * float(np.median([c for c, _ in values]))
        measured = RATIO * math.degrees(math.atan(z))
        noise = math.hypot(RATIO * WHEELBASE / last[2] / (1. + z * z) * last[1],
                           RATIO * math.degrees(abs(z) / last[2] / (1. + z * z)) * .14)
        size = max(abs(measured), abs(r["angle"]))
        score = min(grade(abs(r["angle"] - measured) + 2. * noise, max(3., .10 * size), max(12., .40 * size)), last[3])
        limited = age > 1e-9 or any(g for _, g in values)
        out[i] = min(score, cap) if limited else score
    return out


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    variants = {
        "V1 unguarded observations, kept 0.4 s (as implemented)": dict(),
        "V2 guarded observations count (at most 0.60), kept 0.4 s": dict(guarded=True),
        "V3 guarded observations count (at most 0.60), kept 0.15 s": dict(guarded=True, hold=.15),
        "V4 guarded observations count (at most 0.60), not kept": dict(guarded=True, hold=0.),
        "V5 unguarded only, not kept": dict(hold=0.),
    }
    results = {}
    for label, options in variants.items():
        def confidence(name, rows, options=options):
            road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
            return rolling(rows, np.fmax(road, support(rows, **options)))
        results[label] = {name: confidence(name, rows) for name, rows in data.items()}
        report(label, data, lambda name, rows, label=label: results[label][name])
    # Frames cleared by V2 but not by V5 (i.e. thanks to guarded observations or the hold): how good is the suggestion there?
    for wide, narrow in (("V2 guarded observations count (at most 0.60), kept 0.4 s", "V1 unguarded observations, kept 0.4 s (as implemented)"),
                         ("V1 unguarded observations, kept 0.4 s (as implemented)", "V5 unguarded only, not kept"),
                         ("V4 guarded observations count (at most 0.60), not kept", "V5 unguarded only, not kept")):
        errors, off_count, total = [], 0, 0
        for name, rows in data.items():
            s = series(rows)
            error = error_of(s)
            ref = np.abs(s["ref"])
            ok = s["valid"]
            extra = ok & (results[narrow][name] < .5) & ~(results[wide][name] < .5)
            with np.errstate(invalid="ignore"):
                off = ok & np.isfinite(error) & (error > np.maximum(OFF_DEG, OFF_SHARE * np.where(np.isfinite(ref), ref, 0.)))
            errors.append(error[extra])
            off_count += int((extra & off).sum())
            total += int(extra.sum())
        print(f"\nbanner frames cleared by [{wide[:2]}] beyond [{narrow[:2]}]: {total}, suggestion off in {off_count} "
              f"({100. * off_count / max(1, total):.1f}%); error {describe(np.concatenate(errors))}")


if __name__ == "__main__":
    main()
