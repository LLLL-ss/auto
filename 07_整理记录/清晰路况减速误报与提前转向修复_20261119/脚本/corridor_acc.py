"""Accuracy of the drawn corridor against the path the vehicle drove afterwards.

  python corridor_acc.py steer_base.pkl [--video 29415_1] [--worst N]

Reference: the path driven during the following seconds, integrated from the recorded speed and the measured yaw rate
(0.5 s smoothed), expressed in the vehicle frame of the current frame. It is not known to the software at that
moment. Limits: no position sensor; the yaw rate comes from image motion; a driver may choose another line inside
the road. Stations reached later than 4 s are not compared.

Compared lines, lateral distance (m) to the driven path at 12 / 16 / 20 / 24 m ahead:
  corridor : centre line of the drawn corridor
  road     : the road guidance path the corridor was built from
  arc      : the arc of the current measured motion (yaw rate now, recent 0.3 s median)
Frames are split by what the driver does next: 'steady' (driven steering angle changes by less than 4 deg within
2 s) and 'changing' (bend entry or exit).
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

from steer_stats import series

FPS = 16.
XS = np.array([8., 12., 16., 20., 24.])
USE = (1, 2, 3, 4)          # stations reported
RATIO, WHEELBASE = 15., 2.7


def smooth_yaw(rows):
    yaw = np.array([r["yaw"] if r["yaw"] is not None else np.nan for r in rows], float)
    kernel = np.ones(9) / 9.
    filled = np.where(np.isfinite(yaw), yaw, 0.)
    weight = np.convolve(np.isfinite(yaw).astype(float), kernel, "same")
    return yaw, np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)


def driven(rows, smooth):
    """Lateral position of the driven path at XS for every frame (nan when not reached within 4 s or data missing)."""
    n = len(rows)
    speed = np.array([r["speed"] if r["speed"] is not None else np.nan for r in rows], float)
    frames = np.array([r["frame"] for r in rows])
    out = np.full((n, len(XS)), np.nan)
    horizon = int(4 * FPS)
    dt = 1. / FPS
    for i in range(n):
        x = y = heading = 0.
        px, py = [0.], [0.]
        for j in range(i, min(n, i + horizon)):
            if frames[j] != frames[i] + (j - i) or not math.isfinite(speed[j]) or not math.isfinite(smooth[j]):
                break
            heading += math.radians(smooth[j]) * dt
            x += speed[j] * dt * math.cos(heading)
            y += speed[j] * dt * math.sin(heading)
            px.append(x)
            py.append(y)
            if x > XS[-1] + .5 or abs(heading) > 1.2:
                break
        if len(px) < 3:
            continue
        px, py = np.array(px), np.array(py)
        if np.any(np.diff(px) <= 0.):
            continue
        value = np.interp(XS, px, py)
        value[XS > px[-1]] = np.nan
        out[i] = value
    return out


def arc_now(rows, yaw):
    n = len(rows)
    out = np.full((n, len(XS)), np.nan)
    for i in range(n):
        part = yaw[max(0, i - 4):i + 1]
        part = part[np.isfinite(part)]
        speed = rows[i]["speed"]
        if not len(part) or speed is None or speed <= 2.:
            continue
        curvature = math.radians(float(np.median(part))) / speed
        out[i] = .5 * curvature * XS ** 2
    return out


def table(label, error, keep):
    cells = []
    for k in USE:
        values = np.abs(error[keep, k])
        values = values[np.isfinite(values)]
        cells.append(f"{np.median(values):5.2f}/{np.percentile(values, 90):5.2f} n={len(values):5d}" if len(values) >= 30 else "      -          ")
    print(f"    {label:9s} " + " | ".join(cells))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--worst", type=int, default=0)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    pooled = {}
    print("median / 90th percentile of the lateral distance (m) at " + ", ".join(f"{XS[k]:.0f} m" for k in USE))
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        yaw, smooth = smooth_yaw(rows)
        truth = driven(rows, smooth)
        ref = series(rows)["ref"]
        n = len(rows)
        change = np.full(n, np.nan)
        for i in range(n):
            part = ref[i:i + int(2 * FPS) + 1]
            if len(part) and np.isfinite(part).all():
                change[i] = np.max(np.abs(part - part[0]))
        corridor = np.array([r["g_y"] if r["g_valid"] else np.full(len(XS), np.nan) for r in rows], float)
        is_road = np.array([r["g_valid"] and r["g_source"] != "motion_trend_guidance" for r in rows])
        road = np.array([r["s_y"] if r["s_valid"] else np.full(len(XS), np.nan) for r in rows], float)
        arc = arc_now(rows, yaw)
        lines = dict(corridor=corridor - truth, road=road - truth, arc=arc - truth)
        groups = dict(steady=np.isfinite(change) & (change < 4.), changing=np.isfinite(change) & (change >= 4.))
        print(f"\n===== {name}: {n} frames; corridor drawn on {int(np.isfinite(corridor[:, 1]).sum())}; steady {int(groups['steady'].sum())}, changing {int(groups['changing'].sum())}")
        for group, keep in groups.items():
            print(f"  {group}")
            for label, error in lines.items():
                table(label, error, keep)
                pooled.setdefault((group, label), []).append(error[keep])
            table("corr@road", lines["corridor"], keep & is_road)
            pooled.setdefault((group, "corr@road"), []).append(lines["corridor"][keep & is_road])
        if args.worst:
            score = np.abs(lines["corridor"][:, 3])
            score[~np.isfinite(score)] = -1.
            order = np.argsort(-score)
            shown, last = 0, -10 ** 9
            for i in order:
                if shown >= args.worst or score[i] < 0:
                    break
                if abs(rows[i]["frame"] - last) < 48:
                    continue
                last = rows[i]["frame"]
                shown += 1
                print(f"      worst at 20 m: frame {rows[i]['frame']} corridor {corridor[i, 3]:+.2f} driven {truth[i, 3]:+.2f} road {road[i, 3]:+.2f} arc {arc[i, 3]:+.2f} source {rows[i]['g_source']} driven angle {ref[i]:+.1f}")
    print("\n===== ALL")
    for group in ("steady", "changing"):
        print(f"  {group}")
        for label in ("corridor", "road", "arc", "corr@road"):
            error = np.vstack(pooled[(group, label)])
            table(label, error, np.ones(len(error), bool))


if __name__ == "__main__":
    main()
