"""Stability of the steering suggestion (v0.33.0 replay) and of the road mask (2026-11-19 cache), four recordings.

  python stability_steer_mask.py full.pkl [--cache D:/codex_paper/output/clear-road-20261119/cache_base] [--every 1]

Steering (full.pkl of replay_full.py; valid suggested frames with the recorded car above 3 m/s):
  frame-to-frame change of the shown angle |d| (steering-wheel deg): median / 90 % / 99 %;
  zig-zag swings of the shown angle of at least 1.5 deg and 5 deg per minute (reversal of at least A deg from the
  last extreme), on the whole and on straight road (reference |front wheel| < 0.2 deg for the surrounding 2 s);
  sign flips of the shown angle (left <-> right without a stretch at 0) per minute; on/off flicker of the suggestion
  (valid runs of at most 0.25 s between invalid stretches) per minute.
Road mask (the mask the steering stage received, packed bits 360x640 in the cache):
  one-frame flicker: pixels that differ from both neighbours while the neighbours agree, % of the road pixels;
  IoU with the previous frame: median / 10 %.
No ground truth: 'stable' is not 'correct'.
"""
from __future__ import annotations

import argparse
import glob
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "01_软件" / "rural_av_sim"))
import steer_breakdown as bd  # noqa: E402


def swings(x, amp):
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0
    n, trend, hi, lo = 0, 0, x[0], x[0]
    for v in x[1:]:
        if trend == 0:
            hi, lo = max(hi, v), min(lo, v)
            if v - lo >= amp:
                trend, hi = 1, v
            elif hi - v >= amp:
                trend, lo = -1, v
        elif trend == 1:
            if v > hi:
                hi = v
            elif hi - v >= amp:
                n, trend, lo = n + 1, -1, v
        else:
            if v < lo:
                lo = v
            elif v - lo >= amp:
                n, trend, hi = n + 1, 1, v
    return n


def runs(mask):
    out, k = [], 0
    while k < len(mask):
        if not mask[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(mask) and mask[j + 1]:
            j += 1
        out.append((k, j))
        k = j + 1
    return out


def steering(full):
    print("## 方向盘建议角（显示角）逐帧稳定性，v0.33.0 回放\n")
    print("| 录像 | 行驶分钟 | 逐帧变化 中位/90%/99%（°） | 摆动≥1.5°/分 | 摆动≥5°/分 | 直道摆动≥1.5°/分 | 左右直接翻转/分 | 建议闪现/分 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    tot = dict(minutes=0., s15=0, s5=0, st15=0, st_min=0., flip=0, flick=0, d=[])
    for video, data in full["videos"].items():
        rec = data["records"]
        t = np.array([r["t"] for r in rec])
        fps = 1. / np.median(np.diff(t[:2000]))
        speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in rec])
        moving = speed > 3.
        a = np.array([r["angle_deg"] if (r["valid"] and r["kind"] == "suggested" and r["angle_deg"] is not None)
                      else np.nan for r in rec], float)
        ref = bd.reference(rec)
        calm = bd.straight_mask(ref, fps)
        good = moving & np.isfinite(a)
        d = np.abs(np.diff(a))[good[1:] & good[:-1]]
        minutes = moving.sum() / fps / 60.
        s15 = sum(swings(a[k:j + 1], 1.5) for k, j in runs(good))
        s5 = sum(swings(a[k:j + 1], 5.) for k, j in runs(good))
        st = good & calm
        st15 = sum(swings(a[k:j + 1], 1.5) for k, j in runs(st))
        st_min = st.sum() / fps / 60.
        sign = np.sign(np.where(np.abs(np.nan_to_num(a)) < .5, 0, np.nan_to_num(a)))
        flip = int(sum(1 for k in range(1, len(a)) if good[k] and good[k - 1] and sign[k] * sign[k - 1] < 0))
        valid_runs = [(k, j) for k, j in runs(np.isfinite(a) & moving) if (j - k + 1) / fps <= .25
                      and k > 0 and j + 1 < len(a) and not np.isfinite(a[k - 1]) and not np.isfinite(a[j + 1])]
        flick = len(valid_runs)
        print(f"| {video} | {minutes:.1f} | {np.median(d):.2f} / {np.quantile(d, .9):.2f} / {np.quantile(d, .99):.2f} | "
              f"{s15 / minutes:.1f} | {s5 / minutes:.1f} | {st15 / max(st_min, 1e-9):.1f} | {flip / minutes:.2f} | "
              f"{flick / minutes:.2f} |")
        for k, v in (("minutes", minutes), ("s15", s15), ("s5", s5), ("st15", st15), ("st_min", st_min),
                     ("flip", flip), ("flick", flick)):
            tot[k] += v
        tot["d"].append(d)
    d = np.concatenate(tot["d"])
    m = tot["minutes"]
    print(f"| 四段 | {m:.1f} | {np.median(d):.2f} / {np.quantile(d, .9):.2f} / {np.quantile(d, .99):.2f} | "
          f"{tot['s15'] / m:.1f} | {tot['s5'] / m:.1f} | {tot['st15'] / tot['st_min']:.1f} | {tot['flip'] / m:.2f} | "
          f"{tot['flick'] / m:.2f} |\n")


def masks(cache, every):
    print("## 路面掩码闪烁（2026-11-19 缓存：转向阶段收到的掩码）\n")
    print("| 录像 | 帧数 | 单帧闪烁像素 / 路面像素 | 与上一帧 IoU 中位 / 10% |\n|---|---:|---:|---|")
    for video in ("云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"):
        prev2 = prev = None
        flick = road = 0
        ious = []
        n = 0
        for path in sorted(glob.glob(str(Path(cache) / video / "chunk_*.pkl")))[::every]:
            with open(path, "rb") as stream:
                chunk = pickle.load(stream)
            prev2 = prev = None
            for f in chunk:
                shape = f["mask_shape"]
                m = np.unpackbits(f["mask"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
                if prev is not None:
                    union = (m | prev).sum()
                    if union:
                        ious.append((m & prev).sum() / union)
                if prev2 is not None:
                    flick += int(((prev != prev2) & (m == prev2)).sum())
                    road += int(prev.sum())
                prev2, prev = prev, m
                n += 1
        ious = np.array(ious)
        print(f"| {video} | {n} | {100. * flick / max(road, 1):.2f}% | {np.median(ious):.3f} / {np.quantile(ious, .1):.3f} |")
    print()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("--cache", default=r"D:/codex_paper/output/clear-road-20261119/cache_base")
    a.add_argument("--every", type=int, default=1, help="use every n-th chunk of 400 frames for the masks")
    args = a.parse_args()
    with args.full.open("rb") as stream:
        full = pickle.load(stream)
    steering(full)
    masks(args.cache, args.every)


if __name__ == "__main__":
    main()
