"""In-bend wobble of the displayed steering suggestion (what display_eval.py does not measure).

  python wobble_eval.py NAME=full.pkl [NAME=full.pkl ...]

Bends: runs of 1 s or more where the reference (turn_onset.reference x 15, as display_eval.py) is 7.5 deg or more on
one side. In each bend the display is passed through a zig-zag detector: a swing is a reversal of at least A deg
from the last extreme. Columns: swings >= 1.5 deg and >= 5 deg per minute of bend (display, and the reference itself
for scale), and the high-frequency wobble = std of display minus its own centred 0.5 s moving average, deg.
The 0.5 s median (v0.21.0) was chosen against in-bend swings of 1.5 deg; this checks shorter windows against that.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "小弯转向输出_v0.32.6_20261204" / "脚本"))
from turn_onset import reference  # noqa: E402

RATIO = 15.


def swings(x, amp):
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0
    n, trend, hi, lo = 0, 0, x[0], x[0]
    for v in x[1:]:
        if trend == 0:                      # first move of at least amp sets the trend
            hi, lo = max(hi, v), min(lo, v)
            if v - lo >= amp:
                trend, hi = 1, v
            elif hi - v >= amp:
                trend, lo = -1, v
        elif trend == 1:
            if v > hi:
                hi = v
            elif hi - v >= amp:             # confirmed reversal from a peak
                n, trend, lo = n + 1, -1, v
        else:
            if v < lo:
                lo = v
            elif v - lo >= amp:
                n, trend, hi = n + 1, 1, v
    return n


def bends(ref, fps):
    side = np.sign(np.nan_to_num(ref)) * (np.abs(np.nan_to_num(ref)) >= 7.5)
    out, k = [], 0
    while k < len(side):
        if side[k] == 0:
            k += 1
            continue
        j = k
        while j + 1 < len(side) and side[j + 1] == side[k]:
            j += 1
        if (j - k + 1) / fps >= 1.:
            out.append((k, j + 1))
        k = j + 1
    return out


def score(videos, label):
    s15 = s5 = r15 = r5 = 0
    minutes, resid = 0., []
    for data in videos.values():
        rec = data["records"]
        fps = float(data.get("fps", 16.))
        ref = reference(rec) * RATIO
        disp = np.array([r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else np.nan for r in rec])
        w = max(int(round(fps * .5)) | 1, 3)
        for a, b in bends(ref, fps):
            d = disp[a:b]
            s15 += swings(d, 1.5)
            s5 += swings(d, 5.)
            r15 += swings(ref[a:b], 1.5)
            r5 += swings(ref[a:b], 5.)
            minutes += (b - a) / fps / 60.
            ok = np.isfinite(d)
            if ok.sum() > w:
                dd = d[ok]
                smooth = np.convolve(dd, np.ones(w) / w, "same")
                h = w // 2
                resid += list((dd - smooth)[h:len(dd) - h])
    m = max(minutes, 1e-9)
    return (f"| {label} | {minutes:.1f} | {s15 / m:.1f} | {s5 / m:.1f} | {r15 / m:.1f} | {r5 / m:.1f} | "
            f"{np.std(resid):.2f} |")


HEAD = ("| 方案 | 弯道时长（分） | 显示摆动≥1.5°/分 | 显示摆动≥5°/分 | 原车≥1.5°/分 | 原车≥5°/分 | 高频摆动 σ（°） |\n"
        "|---|---:|---:|---:|---:|---:|---:|")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="NAME=FULL_PKL")
    args = p.parse_args()
    print(HEAD)
    for item in args.runs:
        name, path = item.split("=", 1)
        with open(path, "rb") as stream:
            print(score(pickle.load(stream)["videos"], name))


if __name__ == "__main__":
    main()
