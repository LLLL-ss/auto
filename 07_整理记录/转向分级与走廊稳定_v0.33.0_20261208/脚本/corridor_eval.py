"""How steady the drawn corridor is, from the per-frame cache of 2026-11-19 (the corridor the steering used).

  python corridor_eval.py [--cache DIR] [--smooth] [--set key=value ...]

Per recording, while moving (OSD speed > 2 m/s):
- 可用率: share of frames with a valid corridor.
- 闪断: a valid corridor that disappears for 1-4 frames (<= 0.25 s) and comes back; count and count per minute.
- 横向抖动: on calm straight (recorded car below 3 deg steering-wheel for 1 s both sides; turn_onset.reference
  from the cached yaw and speed), median and 90th percentile of the frame-to-frame change of the corridor centre's
  lateral offset at 8 m and at the far end used for steering (target_y_m), in cm.
- 来源切换/分钟: changes of guidance.source while valid.
--smooth applies ruralav.planning.corridor_display.CorridorDisplayFilter of the project to the same corridors
(what is drawn from v0.33.0 on), so both are measured on identical inputs.
"""
from __future__ import annotations

import argparse
import glob
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2] / "01_软件" / "rural_av_sim"
CACHE = Path(r"D:\codex_paper\output\clear-road-20261119\cache_base")
sys.path.insert(0, str(APP))
WHEELBASE = 2.7


def lateral_at(center, x):
    if center is None:
        return math.nan
    c = np.asarray(center, float)
    if c.ndim != 2 or len(c) < 2 or not (c[:, 0].min() <= x <= c[:, 0].max()):
        return math.nan
    order = np.argsort(c[:, 0])
    return float(np.interp(x, c[order, 0], c[order, 1]))


def smooth(v, n):
    out = np.full(len(v), np.nan)
    h = n // 2
    for i in range(len(v)):
        w = v[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if len(w) >= max(2, n // 2):
            out[i] = w.mean()
    return out


def q(v, pct):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, pct)) if len(v) else math.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--smooth", action="store_true")
    p.add_argument("--set", nargs="*", default=[], dest="sets")
    args = p.parse_args()
    if args.smooth:
        import yaml
        from ruralav.config import load_config
        from ruralav.planning.corridor_display import CorridorDisplayFilter
        options = dict(load_config(str(APP / "configs" / "default.yaml")).get("road_guidance", {}).get("display_filter") or {})
        for item in args.sets:
            k, v = item.split("=", 1)
            options[k] = yaml.safe_load(v)
        print("display filter:", options)
    print("| 录像 | 可用率 | 闪断（≤0.25 s）：次 / 每分钟 | 直道横向抖动 8 m：中位/90%（cm） | 12 m | 直道横向抖动 预瞄点：中位/90%（cm） "
          "| 显示来源切换/分钟 | 琥珀色切换/分钟 | 琥珀色占比 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    total = Counter()
    jit8_all, jit12_all, jitp_all = [], [], []
    pairs = Counter()
    for folder in sorted(x for x in args.cache.iterdir() if x.is_dir()):
        name = folder.name[2:]
        rows = []
        for chunk in sorted(glob.glob(str(folder / "chunk_*.pkl"))):
            with open(chunk, "rb") as s:
                rows += pickle.load(s)
        fps = 16.
        flt = CorridorDisplayFilter(options) if args.smooth else None
        t = np.array([f["t"] for f in rows])
        speed = np.array([f["speed"] if f["speed"] is not None else np.nan for f in rows], float)
        yaw = np.array([f["motion_yaw"] if f["motion_valid"] else np.nan for f in rows], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = 15. * np.degrees(np.arctan(WHEELBASE * np.radians(smooth(yaw, 9)) / np.maximum(speed, .1)))
        ref[~(speed > 3.)] = np.nan
        quiet = np.nan_to_num(np.abs(ref), nan=99.) < 3.
        calm = np.convolve(quiet.astype(float), np.ones(33), "same") >= 33
        valid = np.zeros(len(rows), bool)
        y8, y12, yp, src = (np.full(len(rows), np.nan), np.full(len(rows), np.nan), np.full(len(rows), np.nan),
                            [""] * len(rows))
        amber = np.zeros(len(rows), bool)
        previous = None
        for i, f in enumerate(rows):
            g = f["old"]
            if previous is not None and f["frame"] != previous + 1 and flt is not None:
                flt.reset()
            previous = f["frame"]
            if flt is not None:
                g = flt.update(g, f["t"], speed[i])
            if g is not None and g.valid:
                valid[i] = True
                y8[i] = lateral_at(g.center_ground, 8.)
                y12[i] = lateral_at(g.center_ground, 12.)
                yp[i] = g.target_y_m if math.isfinite(g.target_y_m) else np.nan
                src[i] = getattr(g, "display_source", "") or g.source
                shown_amber = getattr(g, "display_unverified", None)
                amber[i] = bool(g.pavement_unverified if shown_amber is None else shown_amber)
        moving = speed > 2.
        n_moving = int(moving.sum())
        blink = 0
        k = 1
        while k < len(rows):
            if valid[k - 1] and not valid[k] and moving[k]:
                j = k
                while j < len(rows) and not valid[j] and j - k < 5:
                    j += 1
                if j < len(rows) and valid[j] and j - k <= 4:
                    blink += 1
                k = j + 1
                continue
            k += 1
        pair = calm[1:] & calm[:-1] & moving[1:]
        d8 = np.abs(np.diff(y8))[pair]
        dp = np.abs(np.diff(yp))[pair]
        d12 = np.abs(np.diff(y12))[pair]
        d8, d12, dp = d8[np.isfinite(d8)] * 100, d12[np.isfinite(d12)] * 100, dp[np.isfinite(dp)] * 100
        switches = amber_flips = 0
        for i in range(1, len(rows)):
            if valid[i] and valid[i - 1] and src[i] != src[i - 1]:
                switches += 1
                pairs[f"{src[i - 1]}->{src[i]}"] += 1
            if valid[i] and valid[i - 1] and amber[i] != amber[i - 1]:
                amber_flips += 1
        minutes = n_moving / fps / 60.
        print(f"| {name} | {100. * (valid & moving).sum() / max(n_moving, 1):.1f}% | {blink} / {blink / minutes:.2f} | "
              f"{q(d8, 50):.1f} / {q(d8, 90):.1f} | {q(d12, 50):.1f} / {q(d12, 90):.1f} | {q(dp, 50):.1f} / {q(dp, 90):.1f} | "
              f"{switches / minutes:.1f} | {amber_flips / minutes:.1f} | {100. * (amber & valid).sum() / max(valid.sum(), 1):.1f}% |",
              flush=True)
        total.update(valid_moving=int((valid & moving).sum()), moving=n_moving, blink=blink, switches=switches,
                     amber_flips=amber_flips, amber=int((amber & valid).sum()), valid=int(valid.sum()))
        total["minutes"] += minutes
        jit8_all += list(d8)
        jit12_all += list(d12)
        jitp_all += list(dp)
    m = total["minutes"]
    print(f"| 四段合计 | {100. * total['valid_moving'] / total['moving']:.1f}% | {total['blink']} / {total['blink'] / m:.2f} | "
          f"{q(jit8_all, 50):.1f} / {q(jit8_all, 90):.1f} | {q(jit12_all, 50):.1f} / {q(jit12_all, 90):.1f} | "
          f"{q(jitp_all, 50):.1f} / {q(jitp_all, 90):.1f} | {total['switches'] / m:.1f} | {total['amber_flips'] / m:.1f} | "
          f"{100. * total['amber'] / max(total['valid'], 1):.1f}% |")
    print("\nsource changes while valid (all four):", dict(pairs.most_common(8)))


if __name__ == "__main__":
    main()
