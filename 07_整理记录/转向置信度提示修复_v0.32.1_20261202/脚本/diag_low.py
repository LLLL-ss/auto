"""What the low-confidence banner consists of, and how good the suggestion is where it shows.

  python diag_low.py base.pkl [--video V] [--list N]

For every frame with a suggestion: is the banner on (confidence < 0.5), where does the angle come from (share of
the road geometry in the target, after the corridor line and the bend fusion), is there a current measured turn,
and how far is the suggestion from the angle the vehicle really drove (steer_stats.series, steer_calib.error_of).
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from steer_calib import describe, error_of
from steer_stats import FPS, pct, runs, series

SOURCES = {"visible_road_guidance": "road", "pavement_supported_motion_preview": "motion+pavement",
           "motion_trend_guidance": "motion trend", "wiper_road_guidance": "wiper carry"}


def road_share(r):
    """Share of this frame's road target in the angle handed to the filter (None when unknown)."""
    if r["corridor_source"] in ("motion_trend_guidance", "pavement_supported_motion_preview"):
        return 0.
    if r["share"] is None or r["weight"] is None:
        return None
    return r["share"] * r["weight"]


def origin(r):
    share = road_share(r)
    if share is None:
        return "?"
    return "motion" if share < .25 else "mixed" if share < .75 else "road"


def cause(r):
    source = SOURCES.get(r["corridor_source"], r["corridor_source"])
    if r["confidence_reason"]:
        return f"{source}: {r['confidence_reason'][:20]}"
    if r["g_unverified"]:
        return f"{source}: unverified" + (" (held)" if (r["g_age"] or 0.) > 0. else "")
    if r["g_partial"]:
        return f"{source}: partial"
    return f"{source}: cap {r['g_conf'] if r['g_conf'] is None else round(r['g_conf'], 2)}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    by_origin, by_cause, by_motion = defaultdict(list), defaultdict(list), defaultdict(list)
    all_valid = 0
    lengths = []
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        s = series(rows)
        error = error_of(s)
        low = s["valid"] & (s["confidence"] < .5)
        all_valid += int(s["valid"].sum())
        lengths += [length for _, length in runs(low)]
        for i in np.flatnonzero(s["valid"]):
            r = rows[i]
            observed = r["m_angle"] is not None
            by_origin[(origin(r), bool(low[i]))].append(error[i])
            by_motion[("measured turn" if observed else "no measured turn", bool(low[i]))].append(error[i])
            if low[i]:
                by_cause[(origin(r), cause(r))].append(error[i])
        if args.list:
            print(f"\n===== {name}: longest banner episodes")
            for start, length in sorted(runs(low), key=lambda e: -e[1])[:args.list]:
                part = rows[start:start + length]
                errors = error[start:start + length]
                errors = errors[np.isfinite(errors)]
                kinds = defaultdict(int)
                for r in part:
                    kinds[f"{origin(r)}/{cause(r)}"] += 1
                top = sorted(kinds.items(), key=lambda item: -item[1])[:2]
                print(f"    {part[0]['frame']}..{part[-1]['frame']} ({length / FPS:5.1f} s) v={np.nanmean(s['speed'][start:start + length]) * 3.6:3.0f} km/h "
                      f"|angle| {np.nanmean(np.abs(s['angle'][start:start + length])):5.1f} error {np.median(errors) if len(errors) else float('nan'):5.1f} "
                      + "; ".join(f"{k} x{v}" for k, v in top))
    total_low = sum(len(v) for (_, low), v in by_origin.items() if low)
    print(f"\n{all_valid} frames with a suggestion, banner on {total_low} ({pct(total_low, all_valid).strip()}); "
          f"{len(lengths)} episodes, median {np.median(lengths) / FPS:.2f} s, at most 0.5 s: {sum(l <= 8 for l in lengths)}")
    print("\nwhere the angle comes from (share of the road target: road >= 75%, mixed, motion < 25%)")
    for key in ("road", "mixed", "motion", "?"):
        shown, quiet = np.array(by_origin.get((key, True), [])), np.array(by_origin.get((key, False), []))
        n = len(shown) + len(quiet)
        if n:
            print(f"  {key:7s} {n:6d} frames ({pct(n, all_valid).strip():>6s})  banner {pct(len(shown), n)}"
                  f"\n           with banner    error {describe(shown)}\n           without banner error {describe(quiet)}")
    print("\nis there a current measured turn (observed motion, not a wiper bridge)")
    for key in ("measured turn", "no measured turn"):
        shown, quiet = np.array(by_motion.get((key, True), [])), np.array(by_motion.get((key, False), []))
        n = len(shown) + len(quiet)
        print(f"  {key:16s} {n:6d} frames  banner {pct(len(shown), n)}"
              f"\n           with banner    error {describe(shown)}\n           without banner error {describe(quiet)}")
    print("\nbanner frames by origin of the angle and limiting cause")
    for (kind, why), values in sorted(by_cause.items(), key=lambda item: -len(item[1]))[:28]:
        print(f"  {pct(len(values), total_low)} {kind:7s} {why:44s} error {describe(np.array(values))}")


if __name__ == "__main__":
    main()
