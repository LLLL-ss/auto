"""Offline trial of candidate confidence rules on a replay (no estimator run): banner share, and whether the banner
marks the frames in which the suggestion is far from the driven angle.

  python simulate.py base.pkl

The suggestion counts as "off" when it is further from the driven angle (now or within the next 0.5 s) than
max(OFF_DEG, OFF_SHARE * |driven angle|). The driven angle comes from the measured yaw rate and speed, so for
frames whose suggestion follows the measured turn this is partly circular; it still exposes lag and noise.
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np

from steer_calib import error_of
from steer_stats import FPS, runs, series

RATIO, WHEELBASE = 15., 2.7
OFF_DEG, OFF_SHARE = 6., .25
BUCKETS = (("straight <5", 0., 5.), ("gentle 5-20", 5., 20.), ("bend 20-60", 20., 60.), ("sharp >60", 60., 1e9))


def grade(value, good, poor):
    return .75 - .45 * max(0., min(1., (value - good) / (poor - good)))


def observed(r, min_confidence=.45, min_speed=2.):
    return (r["p_valid"] and r["p_source"] == "constant_speed_yaw" and r["p_status"] == "observed" and not r["p_guard"]
            and r["p_yaw"] is not None and r["p_speed"] is not None and r["p_speed"] > min_speed
            and r["p_conf"] is not None and r["p_conf"] >= min_confidence)


def motion_support(rows, window=.3, tolerance=4., share=.15, noise=(.25, 1.), gap=(.5, 2.), cap=True, need=3):
    """Per frame: support of the displayed angle by the vehicle's own measured turn (nan = none)."""
    out = np.full(len(rows), np.nan)
    recent = deque()
    for i, r in enumerate(rows):
        t = r["t"]
        if recent and t - recent[-1][0] > .35:
            recent.clear()
        if observed(r):
            recent.append((t, math.radians(r["p_yaw"]) / r["p_speed"]))
        else:
            recent.clear()                        # a missing observation next to it: no support in this frame
        while recent and recent[0][0] < t - window - 1e-9:
            recent.popleft()
        if not r["valid"] or r["angle"] is None or len(recent) < need or r["p_std"] is None:
            continue
        curvature = float(np.median([c for _, c in recent]))
        measured = RATIO * math.degrees(math.atan(WHEELBASE * curvature))
        z = WHEELBASE * curvature
        speed = r["p_speed"]
        sigma = math.hypot(RATIO * WHEELBASE / speed / (1. + z * z) * r["p_std"],
                           RATIO * math.degrees(abs(z) / speed / (1. + z * z)) * .14)
        allowed = max(tolerance, share * max(abs(measured), abs(r["angle"])))
        score = min(grade(abs(r["angle"] - measured) / allowed, *gap), grade(sigma / allowed, *noise))
        if cap:
            score = min(score, r["p_conf"])
        out[i] = score
    return out


def rolling(rows, scores, window=1., max_gap=.35):
    """As CorridorSteeringEstimator._confidence: median of the frame scores of the last second."""
    out = np.full(len(rows), np.nan)
    recent = deque()
    for i, r in enumerate(rows):
        if not r["valid"]:
            continue
        t = r["t"]
        if recent and not 0. < t - recent[-1][0] <= max_gap:
            recent.clear()
        recent.append((t, scores[i]))
        while recent[0][0] < t - window - 1e-9:
            recent.popleft()
        out[i] = float(np.median([v for _, v in recent]))
    return out


def report(label, data, confidence_of):
    totals = {name: [0, 0, 0] for name, _, _ in BUCKETS}
    totals["no driven angle"] = [0, 0, 0]
    valid = low_all = off_all = low_off = episodes = short = 0
    errors = [[], []]
    for name, rows in data.items():
        s = series(rows)
        error = error_of(s)
        confidence = confidence_of(name, rows)
        ok = s["valid"]
        low = ok & (confidence < .5)
        ref = np.abs(s["ref"])
        with np.errstate(invalid="ignore"):
            off = ok & np.isfinite(error) & (error > np.maximum(OFF_DEG, OFF_SHARE * np.where(np.isfinite(ref), ref, 0.)))
        valid += int(ok.sum())
        low_all += int(low.sum())
        off_all += int(off.sum())
        low_off += int((low & off).sum())
        lengths = [length for _, length in runs(low)]
        episodes += len(lengths)
        short += sum(l <= 8 for l in lengths)
        errors[0].append(error[ok & low & np.isfinite(error)])
        errors[1].append(error[ok & ~low & np.isfinite(error)])
        for i in np.flatnonzero(ok):
            key = "no driven angle" if not np.isfinite(ref[i]) else next(l for l, a, b in BUCKETS if a <= ref[i] < b)
            totals[key][0] += 1
            totals[key][1] += int(low[i])
            totals[key][2] += int(off[i])
    shown, quiet = np.concatenate(errors[0]), np.concatenate(errors[1])
    print(f"\n{label}\n  banner on {low_all} of {valid} frames with a suggestion ({100. * low_all / valid:.1f}%), {episodes} episodes "
          f"({episodes / (sum(len(rows) for rows in data.values()) / FPS / 60.):.1f}/min), {short} of them at most 0.5 s")
    print("  by driven angle: " + " | ".join(f"{key} {100. * v[1] / max(1, v[0]):.1f}%" for key, v in totals.items()))
    print(f"  suggestion off on {off_all} frames ({100. * off_all / valid:.2f}%): banner shows on {100. * low_off / max(1, off_all):.1f}% of them; "
          f"of the banner frames {100. * low_off / max(1, low_all):.1f}% are off; "
          f"off without banner {off_all - low_off} ({100. * (off_all - low_off) / max(1, valid - low_all):.2f}% of the frames without banner)")
    print(f"  error with banner: median {np.median(shown):.2f} p90 {np.percentile(shown, 90):.2f}; "
          f"without: median {np.median(quiet):.2f} p90 {np.percentile(quiet, 90):.2f}")


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        data = pickle.load(stream)
    report("current rule (replayed confidence)", data,
           lambda name, rows: np.array([np.nan if r["confidence"] is None else r["confidence"] for r in rows], float))

    def candidate(**options):
        def confidence(name, rows):
            road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
            support = motion_support(rows, **options)
            return rolling(rows, np.fmax(road, support))
        return confidence

    report("max(road evidence, support by the measured turn) - default trial", data, candidate())
    report("  tolerance 3 deg / 12%", data, candidate(tolerance=3., share=.12))
    report("  tolerance 5 deg / 20%", data, candidate(tolerance=5., share=.20))
    report("  window 0.2 s", data, candidate(window=.2))
    report("  window 0.5 s (needs 3)", data, candidate(window=.5))
    report("  noise grade (0.15, 0.6)", data, candidate(noise=(.15, .6)))
    report("  gap grade (0.3, 1.5)", data, candidate(gap=(.3, 1.5)))
    report("  not capped by the motion confidence", data, candidate(cap=False))


if __name__ == "__main__":
    main()
