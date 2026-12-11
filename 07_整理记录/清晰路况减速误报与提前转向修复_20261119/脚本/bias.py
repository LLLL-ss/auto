"""Heading of the road / corridor relative to the travelled direction, and turn indications against the driven path.

  python bias.py --cache cache_base_slim [--video 29415_1]

Reference: the steering the vehicle really used, from the measured yaw rate and speed (kinematic bicycle model),
  ref(t) = ratio * atan(wheelbase * yaw_rate / speed).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from analyze import load, pct, runs

RATIO, WHEELBASE, FPS = 15., 2.7, 16.


def at(line, xs):
    """Lateral offset of a ground polyline at forward distances xs (nan outside its extent)."""
    if line is None or len(line) < 2:
        return np.full(len(xs), np.nan)
    x, y = np.asarray(line[:, 0], float), np.asarray(line[:, 1], float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    out = np.interp(xs, x, y)
    out[(xs < x[0] - 1e-6) | (xs > x[-1] + 1e-6)] = np.nan
    return out


def slope(line, low, high):
    if line is None or len(line) < 2:
        return math.nan, math.nan
    x, y = np.asarray(line[:, 0], float), np.asarray(line[:, 1], float)
    keep = (x >= low) & (x <= high)
    if keep.sum() < 3 or np.ptp(x[keep]) < .5 * (high - low):
        return math.nan, math.nan
    k, b = np.polyfit(x[keep], y[keep], 1)
    return float(k), float(b)


def series(rows):
    n = len(rows)
    yaw = np.array([r["yaw"] if r["yaw_valid"] and r["yaw"] is not None else np.nan for r in rows], float)
    speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in rows], float)
    angle = np.array([np.nan if r["turn"]["angle"] is None else r["turn"]["angle"] for r in rows], float)
    raw = np.array([np.nan if r["turn"]["raw"] is None else r["turn"]["raw"] for r in rows], float)
    direction = np.array([r["turn"]["direction"] for r in rows])
    valid = np.array([bool(r["turn"]["valid"]) for r in rows])
    # Smooth the yaw rate over 0.5 s: single-frame optical-flow noise is not a steering input.
    kernel = np.ones(9) / 9.
    filled = np.where(np.isfinite(yaw), yaw, 0.)
    weight = np.convolve(np.isfinite(yaw).astype(float), kernel, "same")
    smooth = np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = RATIO * np.degrees(np.arctan(WHEELBASE * np.radians(smooth) / np.maximum(speed, .1)))
    ref[~(speed > 3.)] = np.nan
    return dict(n=n, yaw=yaw, smooth=smooth, speed=speed, angle=angle, raw=raw, direction=direction, valid=valid, ref=ref)


def window_max(values, ahead, behind=0):
    """max |value| over frames [i-behind, i+ahead]; nan when any is missing."""
    n = len(values)
    out = np.full(n, np.nan)
    absolute = np.abs(values)
    for i in range(n):
        part = absolute[max(0, i - behind):min(n, i + ahead + 1)]
        if len(part) == behind + ahead + 1 and np.isfinite(part).all():
            out[i] = part.max()
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--video", default=None)
    a.add_argument("--list", type=int, default=0, help="list this many false-turn episodes")
    args = a.parse_args()
    data = load(args.cache, args.video)
    for name, rows in data.items():
        s = series(rows)
        n = s["n"]
        print(f"\n===== {name}: {n} frames")
        # Straight driving: |reference steering| stays below 3 deg from 1 s before to 3 s after.
        calm = window_max(s["ref"], ahead=48, behind=16)
        straight = calm < 3.
        turning = np.abs(s["ref"]) >= 8.
        print(f"straight driving (|ref|<3 deg for -1..+3 s): {pct(straight.sum(), n)}   turning (|ref|>=8): {pct(turning.sum(), n)}")
        for label, key, sub in (("road centre", "road", "centre"), ("road ref", "road", "ref"), ("source guidance", "source", "centre"),
                                ("anchored guidance", "anchored", "centre")):
            for low, high in ((8., 20.), (12., 28.)):
                values = []
                for i in np.flatnonzero(straight):
                    item = rows[i][key]
                    if item is None:
                        continue
                    k, b = slope(item.get(sub), low, high)
                    if math.isfinite(k):
                        values.append((k, b + k * 15.))
                if len(values) < 20:
                    continue
                v = np.array(values)
                print(f"  {label:18s} x {low:.0f}-{high:.0f}: n={len(v):5d} heading mean={np.degrees(np.arctan(v[:, 0].mean())):+.2f} deg "
                      f"median={np.degrees(np.arctan(np.median(v[:, 0]))):+.2f} sd={np.degrees(np.arctan(v[:, 0].std())):.2f}  "
                      f"offset@15 mean={v[:, 1].mean():+.2f} median={np.median(v[:, 1]):+.2f} sd={v[:, 1].std():.2f}")
        target = np.array([[np.nan if v is None else v for v in (r["anchored"] or {}).get("target", (None, None))] if r["anchored"] else [np.nan, np.nan]
                           for r in rows], float)
        ok = straight & np.isfinite(target).all(1)
        if ok.sum() > 20:
            bearing = np.degrees(np.arctan2(target[ok, 1], target[ok, 0]))
            print(f"  steering target on straight: x median={np.median(target[ok, 0]):.1f} m  y mean={target[ok, 1].mean():+.2f} median={np.median(target[ok, 1]):+.2f} "
                  f"sd={target[ok, 1].std():.2f}  bearing mean={bearing.mean():+.2f} deg")
        shown = s["valid"] & np.isin(s["direction"], ("left", "right"))
        sign = np.where(s["direction"] == "left", 1., np.where(s["direction"] == "right", -1., 0.))
        print(f"turn shown: {pct(shown.sum(), n)} (left {pct(np.sum(s['direction'] == 'left'), n)}, right {pct(np.sum(s['direction'] == 'right'), n)})")
        false = shown & straight
        print(f"  shown while driving straight (-1..+3 s): {false.sum()} frames = {pct(false.sum(), straight.sum())} of straight frames; "
              f"left {int(np.sum(false & (sign > 0)))} right {int(np.sum(false & (sign < 0)))}; |angle| median {np.nanmedian(np.abs(s['angle'][false])) if false.any() else float('nan'):.1f}")
        episodes = runs(false)
        print(f"  episodes {len(episodes)} ({len(episodes) / (n / FPS / 60.):.1f}/min), median {np.median([l for _, l in episodes]) / FPS if episodes else 0:.2f} s")
        # Agreement in direction where the vehicle really turns.
        real = turning & s["valid"]
        if real.sum():
            agree = np.sign(s["ref"][real]) == sign[real]
            none = sign[real] == 0
            print(f"  while really turning: same direction {pct(agree.sum(), real.sum())}, shown straight {pct(none.sum(), real.sum())}, opposite {pct(np.sum(~agree & ~none), real.sum())}")
        both = np.isfinite(s["ref"]) & np.isfinite(s["angle"]) & s["valid"]
        if both.sum() > 50:
            best = None
            for lead in range(0, 49, 4):
                x, y = s["angle"][:n - lead][both[:n - lead] & both[lead:]], s["ref"][lead:][both[:n - lead] & both[lead:]]
                error = float(np.mean(np.abs(x - y)))
                if best is None or error < best[1]:
                    best = (lead, error, float(np.percentile(np.abs(x - y), 90)), float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else math.nan)
            print(f"  angle vs reference: best lead {best[0] / FPS:.2f} s  mean abs error {best[1]:.2f} deg  p90 {best[2]:.2f}  corr {best[3]:.2f}")
        if args.list:
            for start, length in sorted(episodes, key=lambda e: -e[1])[:args.list]:
                frame = rows[start]["frame"]
                print(f"    frame {frame}..{frame + length - 1} ({length / FPS:.1f} s) dir={s['direction'][start]} angle {np.nanmean(s['angle'][start:start + length]):+.1f} ref {np.nanmean(s['ref'][start:start + length]):+.1f}")


if __name__ == "__main__":
    main()
