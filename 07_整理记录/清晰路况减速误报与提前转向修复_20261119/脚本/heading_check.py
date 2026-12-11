"""Is the heading of the road guidance path consistent with how the path moves relative to the vehicle?

  python heading_check.py steer_base.pkl [--video 29415_1] [--span 8]

For a path that is fixed on the ground, its lateral position y at a station x0 ahead of the vehicle changes as
    dy/dt = v * slope(x0) - x0 * yaw_rate
(v speed, slope = dy/dx of the path at x0, yaw rate of the vehicle). So a path that keeps pointing to one side
must also move to that side at v * slope unless the vehicle is yawing. This script compares, over SPAN frames,
the observed change of y(x0) with the two predicted parts. A regression coefficient near 1 for the slope part means
the measured heading is real; near 0 means the heading is not confirmed by the path's own movement.
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

FPS = 16.
XS = np.array([8., 12., 16., 20., 24.])


def line(values):
    keep = np.isfinite(values)
    if keep.sum() < 4:
        return math.nan, math.nan
    k, b = np.polyfit(XS[keep], values[keep], 1)
    return float(k), float(b)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--span", type=int, default=8)
    a.add_argument("--x0", type=float, default=14.)
    a.add_argument("--calm", type=float, default=0., help="only windows whose yaw rate stays below this (deg/s)")
    a.add_argument("--key", default="s_y", choices=("s_y", "g_y"))
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    pooled = []
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        n = len(rows)
        valid_key = "s_valid" if args.key == "s_y" else "g_valid"
        slope = np.full(n, np.nan)
        y0 = np.full(n, np.nan)
        for i, r in enumerate(rows):
            if r[valid_key] and (args.key == "g_y" or r["s_source"] == "visible_road_guidance"):
                k, b = line(np.asarray(r[args.key], float))
                slope[i], y0[i] = k, b + k * args.x0
        speed = np.array([r["speed"] if r["speed"] is not None else np.nan for r in rows], float)
        yaw = np.array([math.radians(r["yaw"]) if r["yaw"] is not None else np.nan for r in rows], float)
        frames = np.array([r["frame"] for r in rows])
        span = args.span
        observed, by_slope, by_yaw = [], [], []
        for i in range(n - span):
            if frames[i + span] != frames[i] + span:
                continue
            window = slice(i, i + span)
            if not (np.isfinite(slope[i:i + span + 1]).all() and np.isfinite(speed[window]).all() and np.isfinite(yaw[window]).all()):
                continue
            if speed[i] < 3.:
                continue
            if args.calm and np.max(np.abs(np.degrees(yaw[i:i + span + 1]))) >= args.calm:
                continue
            observed.append(y0[i + span] - y0[i])
            by_slope.append(float(np.sum(speed[window] * slope[window]) / FPS))
            by_yaw.append(float(-args.x0 * np.sum(yaw[window]) / FPS))
        observed, by_slope, by_yaw = map(np.array, (observed, by_slope, by_yaw))
        if len(observed) < 100:
            print(f"{name}: too few samples ({len(observed)})")
            continue
        design = np.column_stack((by_slope, by_yaw, np.ones(len(observed))))
        coef, *_ = np.linalg.lstsq(design, observed, rcond=None)
        residual = observed - design @ coef
        full = observed - by_slope - by_yaw
        none = observed - by_yaw
        print(f"{name}: n={len(observed)}  slope deg: median {np.degrees(np.median(slope[np.isfinite(slope)])):+.2f} std {np.degrees(np.nanstd(slope)):.2f} | "
              f"coefficient of the heading part {coef[0]:+.2f}, of the yaw part {coef[1]:+.2f} | "
              f"rms of the unexplained change: fitted {np.sqrt(np.mean(residual ** 2)):.3f} m, heading taken as real {np.sqrt(np.mean(full ** 2)):.3f} m, heading ignored {np.sqrt(np.mean(none ** 2)):.3f} m")
        pooled.append((observed, by_slope, by_yaw))
    if len(pooled) > 1:
        observed, by_slope, by_yaw = (np.concatenate([p[k] for p in pooled]) for k in range(3))
        design = np.column_stack((by_slope, by_yaw, np.ones(len(observed))))
        coef, *_ = np.linalg.lstsq(design, observed, rcond=None)
        print(f"ALL: n={len(observed)} coefficient of the heading part {coef[0]:+.2f}, of the yaw part {coef[1]:+.2f}; "
              f"rms heading taken as real {np.sqrt(np.mean((observed - by_slope - by_yaw) ** 2)):.3f} m, heading ignored {np.sqrt(np.mean((observed - by_yaw) ** 2)):.3f} m")


if __name__ == "__main__":
    main()
