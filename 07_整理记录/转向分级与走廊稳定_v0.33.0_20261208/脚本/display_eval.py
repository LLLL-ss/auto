"""Displayed steering suggestion against the recorded car, on the four recordings (what the driver sees on screen).

  python display_eval.py NAME=full.pkl [NAME=full.pkl ...] [--per-video]

full.pkl: replay_full.py of 小弯转向输出_v0.32.6_20261204 (any --app). Reference: the steering the recorded car really
used, from the yaw rate measured in the picture and the speed (turn_onset.reference, front wheel deg, x ratio 15 =
steering wheel deg). It is an estimate from the same video, not a sensor; only speed > 3 m/s.

Columns
- 直道显示转弯：calm straight = reference below 3 deg (wheel) for 1 s on both sides; share of those frames where the
  displayed suggestion is 10 deg or more (shown as a turn by v0.32.6), and 20 deg or more.
- 直道误报段：on calm straight, runs of 0.5 s or more where the display is 10 deg or more on one side; count / total s.
- 弯道 |显示−原车|：frames with reference 7.5 deg or more; mean absolute difference, deg (wheel).
- 全程 |显示−原车|：all frames with both values.
- 弯道同向：share of bend frames where the display is on the side of the car, 3 deg or more.
- 直道抖动：on calm straight, median |frame-to-frame change| of the display, deg.
- 方向切换/分钟：changes of the sign of the display (0 counts as its own state) per minute of valid display.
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


def runs(mask, side, fps, min_s=.5):
    out, k = [], 0
    while k < len(mask):
        if not mask[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(mask) and mask[j + 1] and side[j + 1] == side[k]:
            j += 1
        if (j - k + 1) / fps >= min_s:
            out.append((k, j, (j - k + 1) / fps))
        k = j + 1
    return out


def score(videos, label):
    a = dict(calm=0, s10=0, s20=0, ep=[], bend=[], allerr=[], same=[0, 0], jit=[], flips=0, minutes=0.)
    for name, data in videos.items():
        rec = data["records"]
        fps = float(data.get("fps", 16.))
        t = np.array([r["t"] for r in rec])
        ref = reference(rec) * RATIO
        disp = np.array([r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else np.nan for r in rec])
        w = int(round(fps))
        quiet = np.nan_to_num(np.abs(ref), nan=99.) < 3.
        calm = np.convolve(quiet.astype(float), np.ones(2 * w + 1), "same") >= 2 * w + 1
        both = np.isfinite(ref) & np.isfinite(disp)
        c = calm & both
        a["calm"] += int(c.sum())
        a["s10"] += int((c & (np.abs(disp) >= 10.)).sum())
        a["s20"] += int((c & (np.abs(disp) >= 20.)).sum())
        side = np.sign(np.nan_to_num(disp)) * (np.abs(np.nan_to_num(disp)) >= 10.)
        a["ep"] += [r[2] for r in runs(c & (side != 0), side, fps)]
        bend = both & (np.abs(np.nan_to_num(ref)) >= 7.5)
        a["bend"] += list(np.abs(disp - ref)[bend])
        a["allerr"] += list(np.abs(disp - ref)[both])
        a["same"][0] += int((bend & (disp * np.sign(ref) >= 3.)).sum())
        a["same"][1] += int(bend.sum())
        d = np.abs(np.diff(disp))
        cc = c[1:] & c[:-1]
        a["jit"] += list(d[cc & np.isfinite(d)])
        valid = np.isfinite(disp)
        state = np.sign(np.where(np.abs(np.nan_to_num(disp)) < .005, 0., np.nan_to_num(disp)))
        pair = valid[1:] & valid[:-1]
        a["flips"] += int((pair & (state[1:] != state[:-1])).sum())
        a["minutes"] += valid.sum() / fps / 60.
    pct = lambda x, n: 100. * x / max(n, 1)
    return (f"| {label} | {pct(a['s10'], a['calm']):.2f}% / {pct(a['s20'], a['calm']):.2f}% | "
            f"{len(a['ep'])} / {sum(a['ep']):.0f} s | {np.mean(a['bend']):.2f} | {np.mean(a['allerr']):.2f} | "
            f"{pct(*a['same']):.1f}% | {np.median(a['jit']):.3f} | {a['flips'] / max(a['minutes'], 1e-9):.1f} |")


HEAD = ("| 方案 | 直道显示≥10° / ≥20° | 直道误报段（≥0.5 s）：段/总时长 | 弯道 |显示−原车|（°） | 全程 |显示−原车|（°） | "
        "弯道同向 | 直道抖动（°/帧，中位） | 方向切换/分钟 |\n|---|---:|---:|---:|---:|---:|---:|---:|")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="NAME=FULL_PKL")
    p.add_argument("--per-video", action="store_true")
    args = p.parse_args()
    loaded = []
    for item in args.runs:
        name, path = item.split("=", 1)
        with open(path, "rb") as stream:
            run = pickle.load(stream)
        print(f"{name}: ruralav {run['version']} {' '.join(run.get('sets', []))}")
        loaded.append((name, run["videos"]))
    print("\n### 四段合计\n")
    print(HEAD)
    for name, videos in loaded:
        print(score(videos, name))
    if args.per_video:
        for video in loaded[0][1]:
            print(f"\n### {video}\n")
            print(HEAD)
            for name, videos in loaded:
                print(score({video: videos[video]}, name))


if __name__ == "__main__":
    main()
