"""What the low-confidence banner still consists of after the change, and which banner frames were cleared.

  python remaining.py before.pkl after.pkl [--list N]

A banner frame has confidence < 0.5 (median of the frame scores of the last second). Each is put in one group by
this frame's own evidence: why there is no support by the measured turn, or why that support is weak.
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from simulate import OFF_DEG, OFF_SHARE, observed
from steer_calib import describe, error_of
from steer_stats import FPS, pct, runs, series


def group(r):
    if (r["frame_score"] or 0.) >= .5:
        return "this frame is supported (median of the last second still low)"
    if r["support"] is not None:
        return "measured turn differs from the displayed angle (or is noisy)"
    seen = (r["p_valid"] and r["p_source"] == "constant_speed_yaw" and r["p_status"] == "observed"
            and r["p_yaw"] is not None and r["p_speed"] is not None and (r["p_conf"] or 0.) >= .45)
    if seen and r["p_speed"] <= 2.:
        return "no support: speed at most 7.2 km/h"
    if not seen:
        slow = r["p_speed"] is not None and r["p_speed"] <= 2.
        return ("no support: speed at most 7.2 km/h" if slow else
                "no support: wiper sweep, motion bridged" if r["p_guard"] else
                "no support: no motion observation in this frame")
    if r["p_std"] is None:
        return "no support: yaw-rate noise unknown"
    return "no support: fewer than three observations within the last 0.3 s"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("before", type=Path)
    a.add_argument("after", type=Path)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    with args.before.open("rb") as stream:
        before = pickle.load(stream)
    with args.after.open("rb") as stream:
        after = pickle.load(stream)
    groups = defaultdict(list)
    cleared, kept, added = [], [], []
    cleared_off = kept_off = added_off = valid = 0
    changed_angle = 0
    episodes = []
    for name, rows in after.items():
        old = before[name]
        s, s_old = series(rows), series(old)
        error = error_of(s)
        ref = np.abs(s["ref"])
        ok = s["valid"]
        valid += int(ok.sum())
        low = ok & (s["confidence"] < .5)
        low_old = s_old["valid"] & (s_old["confidence"] < .5)
        with np.errstate(invalid="ignore"):
            off = ok & np.isfinite(error) & (error > np.maximum(OFF_DEG, OFF_SHARE * np.where(np.isfinite(ref), ref, 0.)))
        changed_angle += sum(1 for x, y in zip(rows, old) if x["valid"] != y["valid"] or x["angle"] != y["angle"]
                             or x["direction"] != y["direction"] or x["status"] != y["status"])
        for i in np.flatnonzero(low):
            groups[group(rows[i])].append(error[i])
        cleared.append(error[low_old & ~low])
        kept.append(error[low_old & low])
        added.append(error[~low_old & low])
        cleared_off += int((low_old & ~low & off).sum())
        kept_off += int((low_old & low & off).sum())
        added_off += int((~low_old & low & off).sum())
        for start, length in runs(low):
            part = rows[start:start + length]
            errors = error[start:start + length]
            errors = errors[np.isfinite(errors)]
            kinds = defaultdict(int)
            for r in part:
                kinds[group(r)] += 1
            episodes.append((length, name, part[0]["frame"], float(np.nanmean(s["speed"][start:start + length])) * 3.6,
                             float(np.nanmean(np.abs(s["angle"][start:start + length]))),
                             float(np.median(errors)) if len(errors) else float("nan"),
                             max(kinds.items(), key=lambda item: item[1])[0]))
    cleared, kept, added = (np.concatenate(v) for v in (cleared, kept, added))
    total = len(kept) + len(added)
    print(f"{valid} frames with a suggestion; frames whose suggestion (availability, angle, direction, status) differs: {changed_angle}")
    print(f"banner before {len(cleared) + len(kept)} frames, after {total} frames ({pct(total, valid).strip()})")
    print(f"  cleared {len(cleared)}: suggestion off in {cleared_off} ({pct(cleared_off, len(cleared)).strip()}); error {describe(cleared)}")
    print(f"  kept    {len(kept)}: suggestion off in {kept_off} ({pct(kept_off, len(kept)).strip()}); error {describe(kept)}")
    print(f"  new     {len(added)}: suggestion off in {added_off}")
    print("\nbanner frames after the change, by this frame's evidence")
    for key, values in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"  {len(values):5d} ({pct(len(values), total).strip():>6s})  {key:66s} error {describe(np.array(values))}")
    lengths = [e[0] for e in episodes]
    print(f"\n{len(episodes)} banner episodes ({len(episodes) / (sum(len(rows) for rows in after.values()) / FPS / 60.):.1f}/min), "
          f"median {np.median(lengths) / FPS:.2f} s, at most 0.5 s: {sum(l <= 8 for l in lengths)}, longer than 2 s: {sum(l > 32 for l in lengths)}")
    for length, name, frame, speed, angle, error, kind in sorted(episodes, reverse=True)[:args.list]:
        print(f"  {name} {frame}..{frame + length - 1} ({length / FPS:5.1f} s) v={speed:3.0f} km/h |angle| {angle:5.1f} error {error:5.1f}  {kind}")


if __name__ == "__main__":
    main()
