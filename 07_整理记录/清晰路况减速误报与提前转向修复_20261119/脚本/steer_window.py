"""Compare ways of turning the per-frame evidence score into the confidence of the displayed (filtered) suggestion.

  python steer_window.py steer_base.pkl

For every variant: share of valid frames below 0.5 (banner shown), banner episodes per minute, and the error of the
suggestion against the driven angle inside and outside the banner (the banner is useful when the two differ).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from steer_calib import error_of
from steer_stats import FPS, runs, series


def rolling(values, valid, size, how):
    out = np.full(len(values), np.nan)
    history = []
    for i, (value, ok) in enumerate(zip(values, valid)):
        if not ok or not np.isfinite(value):
            history.clear()
            continue
        history.append(value)
        del history[:-size]
        out[i] = np.median(history) if how == "median" else np.mean(history) if how == "mean" else np.percentile(history, 75)
    return out


def latch(score, valid, enter, leave, frames):
    """Banner on when score < enter; off again after `frames` consecutive frames with score >= leave."""
    out = np.zeros(len(score), bool)
    on, calm = False, 0
    for i, (value, ok) in enumerate(zip(score, valid)):
        if not ok or not np.isfinite(value):
            on, calm = False, 0
            continue
        if value < enter:
            on, calm = True, 0
        elif on:
            calm = calm + 1 if value >= leave else 0
            if calm >= frames:
                on = False
        out[i] = on
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    variants = {
        "per frame (now)": lambda c, v: c < .5,
        "median 8": lambda c, v: rolling(c, v, 8, "median") < .5,
        "median 16": lambda c, v: rolling(c, v, 16, "median") < .5,
        "mean 8": lambda c, v: rolling(c, v, 8, "mean") < .5,
        "mean 16": lambda c, v: rolling(c, v, 16, "mean") < .5,
        "p75 of 8": lambda c, v: rolling(c, v, 8, "p75") < .5,
        "p75 of 16": lambda c, v: rolling(c, v, 16, "p75") < .5,
        "median 8 + latch 8": lambda c, v: latch(rolling(c, v, 8, "median"), v, .5, .5, 8),
        "median 16 + latch 16": lambda c, v: latch(rolling(c, v, 16, "median"), v, .5, .5, 16),
    }
    total = {name: dict(frames=0, low=0, runs=0, inside=[], outside=[]) for name in variants}
    minutes = 0.
    for video, rows in data.items():
        s = series(rows)
        error = error_of(s)
        valid = s["valid"]
        minutes += len(rows) / FPS / 60.
        print(f"\n===== {video}: {len(rows)} frames, valid {int(valid.sum())}")
        for name, rule in variants.items():
            low = valid & rule(s["confidence"], valid)
            inside, outside = error[low & np.isfinite(error)], error[valid & ~low & np.isfinite(error)]
            count = len(runs(low))
            item = total[name]
            item["frames"] += int(valid.sum())
            item["low"] += int(low.sum())
            item["runs"] += count
            item["inside"].append(inside)
            item["outside"].append(outside)
            def stats(values):
                return f"median {np.median(values):5.2f} p90 {np.percentile(values, 90):6.2f}" if len(values) > 4 else "      -      "
            print(f"  {name:22s} banner {100. * low.sum() / max(1, valid.sum()):5.1f}%  {count / (len(rows) / FPS / 60.):5.1f}/min  "
                  f"error inside: {stats(inside)}  outside: {stats(outside)}")
    print("\nALL videos:")
    for name, item in total.items():
        inside, outside = np.concatenate(item["inside"]), np.concatenate(item["outside"])
        print(f"  {name:22s} banner {100. * item['low'] / max(1, item['frames']):5.1f}%  {item['runs'] / minutes:5.1f}/min  "
              f"error inside: median {np.median(inside):5.2f} p90 {np.percentile(inside, 90):6.2f}  outside: median {np.median(outside):5.2f} p90 {np.percentile(outside, 90):6.2f}")


if __name__ == "__main__":
    main()
