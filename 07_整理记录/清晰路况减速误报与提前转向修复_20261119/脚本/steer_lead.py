"""Timing of the steering suggestion against the driven steering angle.

  python steer_lead.py steer_base.pkl [--video 29415_1] [--field angle|raw] [--list N]

1. Lead: the mean absolute difference between the suggestion at time t and the driven angle at t+lag, for lags from
   -3 s to +3 s, over frames within 4 s of a turn (driven angle beyond 5 deg). The lag with the smallest difference
   is positive when the suggestion shows what the vehicle does later (too early) and negative when it is late.
2. Turn shown on a straight: frames whose suggestion is at least SHOW deg while the driven angle stays below CALM deg
   from 0.5 s before to 1 s after. Split by what follows: a driven turn to the same side beginning 1-5 s later
   (too early) or no such turn (unfounded).
3. Late: frames in which the driven angle is at least SHOW deg for 0.5 s already while the suggestion is still
   below CALM deg.
The driven angle is computed from the measured yaw rate and the speed (no steering sensor in the recordings).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from steer_stats import series

FPS = 16
SHOW, CALM = 6., 3.


def episodes(flags):
    out, start = [], None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i))
            start = None
    return out


def analyse(name, rows, field, listing, late_at=10.):
    s = series(rows)
    ref = s["ref"]
    value = np.array([(r[field] if r["valid"] and r[field] is not None else np.nan) for r in rows], float)
    frames = np.array([r["frame"] for r in rows])
    n = len(rows)
    finite = np.isfinite(ref)
    big = np.where(finite, np.abs(ref), 0.) >= 5.
    near = np.convolve(big.astype(float), np.ones(8 * FPS + 1), "same") > 0
    usable = near & np.isfinite(value) & finite & (np.abs(ref) < 60.)
    lags = np.arange(-3 * FPS, 3 * FPS + 1, 4)
    curve = []
    for lag in lags:
        index = np.arange(n) + lag
        ok = usable & (index >= 0) & (index < n)
        other = ref[np.clip(index, 0, n - 1)]
        ok &= np.isfinite(other)
        curve.append(float(np.mean(np.abs(value[ok] - other[ok]))) if ok.sum() >= 50 else np.nan)
    curve = np.array(curve)
    result = dict(frames=n, valid=int(np.isfinite(value).sum()))
    if np.isfinite(curve).any():
        best = int(np.nanargmin(curve))
        result.update(best_lag=lags[best] / FPS, best=curve[best], zero=curve[list(lags).index(0)], used=int(usable.sum()))
    calm_ref = np.zeros(n, bool)
    for i in range(n):
        part = ref[max(0, i - FPS // 2):i + FPS + 1]
        calm_ref[i] = len(part) > 0 and np.isfinite(part).all() and np.abs(part).max() < CALM
    shown = np.isfinite(value) & (np.abs(value) >= SHOW)
    early = np.zeros(n, bool)
    unfounded = np.zeros(n, bool)
    for i in np.flatnonzero(shown & calm_ref):
        later = ref[i + FPS:i + 5 * FPS + 1]
        later = later[np.isfinite(later)]
        follows = len(later) > 0 and np.max(np.sign(value[i]) * later) >= SHOW
        (early if follows else unfounded)[i] = True
    late = np.zeros(n, bool)
    for i in range(FPS // 2, n):
        part = ref[i - FPS // 2:i + 1]
        if np.isfinite(part).all() and np.isfinite(value[i]) and np.min(np.abs(part)) >= late_at and abs(value[i]) < CALM \
                and np.all(np.sign(part) == np.sign(part[0])):
            late[i] = True
    result.update(early=int(early.sum()), unfounded=int(unfounded.sum()), late=int(late.sum()),
                  early_episodes=episodes(early), unfounded_episodes=episodes(unfounded), late_episodes=episodes(late))
    minutes = n / FPS / 60.
    print(f"\n===== {name}: {n} frames, {result['valid']} with a suggestion ({field})")
    if "best_lag" in result:
        print(f"  near turns (n={result['used']}): smallest difference {result['best']:.2f} deg at lag {result['best_lag']:+.2f} s; at lag 0: {result['zero']:.2f} deg")
        print("  lag s: " + " ".join(f"{lag / FPS:+.2f}" for lag in lags))
        print("  diff : " + " ".join(f"{v:5.2f}" for v in curve))
    for key, label in (("early", "turn shown before the turn (too early)"), ("unfounded", "turn shown, no turn follows"), ("late", "vehicle turning, suggestion still straight")):
        eps = result[key + "_episodes"]
        print(f"  {label:44s}: {100. * result[key] / max(1, result['valid']):5.2f}% of frames, {len(eps)} episodes ({len(eps) / minutes:.1f}/min)")
        for start, stop in sorted(eps, key=lambda e: e[0] - e[1])[:listing]:
            peak = np.nanmax(np.abs(value[start:stop]))
            print(f"      frames {frames[start]}..{frames[stop - 1]} ({(stop - start) / FPS:.2f} s) peak {peak:.1f} deg, driven {np.nanmean(ref[start:stop]):+.1f}, source {rows[start]['g_source']}, status {rows[start]['status']}")
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--field", default="angle", choices=("angle", "raw"))
    a.add_argument("--list", type=int, default=0)
    a.add_argument("--late", type=float, default=10., help="driven angle (deg) from which a straight suggestion counts as late")
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    total = dict(valid=0, early=0, unfounded=0, late=0, n=0, e=0, u=0, l=0)
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        r = analyse(name, rows, args.field, args.list, args.late)
        total["valid"] += r["valid"]
        total["n"] += r["frames"]
        for key, short in (("early", "e"), ("unfounded", "u"), ("late", "l")):
            total[key] += r[key]
            total[short] += len(r[key + "_episodes"])
    minutes = total["n"] / FPS / 60.
    print(f"\nALL: {total['n']} frames ({minutes:.1f} min), {total['valid']} with a suggestion")
    for key, short, label in (("early", "e", "too early"), ("unfounded", "u", "no turn follows"), ("late", "l", "late")):
        print(f"  {label:16s}: {100. * total[key] / max(1, total['valid']):5.2f}% of frames, {total[short]} episodes ({total[short] / minutes:.1f}/min)")


if __name__ == "__main__":
    main()
