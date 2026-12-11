"""The frames in which the suggestion is far from the driven angle: how long do they last, what is the estimator
doing, and which evidence is weak in them?

  python off_frames.py base.pkl [--list N]
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from simulate import OFF_DEG, OFF_SHARE, motion_support, rolling
from steer_calib import error_of
from steer_stats import FPS, runs, series


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    lengths = Counter()
    frames_by_length = Counter()
    status = Counter()
    evidence = Counter()
    flagged = {key: Counter() for key in ("current", "candidate")}
    listed = []
    for name, rows in data.items():
        s = series(rows)
        error = error_of(s)
        ref = np.abs(s["ref"])
        ok = s["valid"]
        with np.errstate(invalid="ignore"):
            off = ok & np.isfinite(error) & (error > np.maximum(OFF_DEG, OFF_SHARE * np.where(np.isfinite(ref), ref, 0.)))
        road = np.array([np.nan if r["frame_score"] is None else r["frame_score"] for r in rows], float)
        support = motion_support(rows)
        candidate = rolling(rows, np.fmax(road, support))
        current = s["confidence"]
        for start, length in runs(off):
            key = "<=0.25 s" if length <= 4 else "0.25-0.5 s" if length <= 8 else "0.5-1 s" if length <= 16 else "1-2 s" if length <= 32 else ">2 s"
            lengths[key] += 1
            frames_by_length[key] += length
            part = slice(start, start + length)
            flagged["current"][key] += int((current[part] < .5).sum())
            flagged["candidate"][key] += int((candidate[part] < .5).sum())
            listed.append((length, name, rows[start]["frame"], float(np.nanmean(s["speed"][part])) * 3.6,
                           float(np.nanmean(s["angle"][part])), float(np.nanmean(s["ref"][part])),
                           Counter(r["status"] for r in rows[part]).most_common(1)[0][0],
                           Counter(r["corridor_source"] for r in rows[part]).most_common(1)[0][0],
                           float((current[part] < .5).mean()), float((candidate[part] < .5).mean()),
                           float(np.nanmean(road[part])), float(np.nanmean(support[part])) if np.isfinite(support[part]).any() else float("nan")))
        for i in np.flatnonzero(off):
            status[rows[i]["status"]] += 1
            weak_road = not road[i] >= .5
            weak_motion = not support[i] >= .5
            evidence[("road evidence < 0.5" if weak_road else "road evidence >= 0.5",
                      "no support" if not np.isfinite(support[i]) else "support < 0.5" if weak_motion else "support >= 0.5")] += 1
    total = sum(frames_by_length.values())
    print(f"suggestion off: {total} frames in {sum(lengths.values())} episodes")
    for key in ("<=0.25 s", "0.25-0.5 s", "0.5-1 s", "1-2 s", ">2 s"):
        n = frames_by_length[key]
        print(f"  {key:11s} {lengths[key]:4d} episodes {n:5d} frames ({100. * n / total:4.1f}%)  banner on: current {100. * flagged['current'][key] / max(1, n):5.1f}%"
              f"  candidate {100. * flagged['candidate'][key] / max(1, n):5.1f}%")
    print("status of the suggestion in the off frames: " + ", ".join(f"{k} {v}" for k, v in status.most_common()))
    print("this frame's evidence in the off frames:")
    for key, count in evidence.most_common():
        print(f"  {count:5d}  {key[0]:22s} {key[1]}")
    if args.list:
        print("\nlongest off episodes: frames, speed, suggestion, driven, status, source, banner share current/candidate, road evidence, motion support")
        for row in sorted(listed, reverse=True)[:args.list]:
            length, name, frame, speed, angle, ref, state, source, cur, cand, road, support = row
            print(f"  {name} {frame}..{frame + length - 1} ({length / FPS:4.1f} s) v={speed:3.0f} km/h shown {angle:+7.1f} driven {ref:+7.1f} {state:17s} {source[:26]:26s} "
                  f"banner {cur:4.0%}/{cand:4.0%} road {road:.2f} support {support:.2f}")


if __name__ == "__main__":
    main()
