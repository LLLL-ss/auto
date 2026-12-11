"""What the remaining low-confidence banner consists of.

  python steer_low.py steer_cand.pkl [--video V] [--list N]

Groups the banner frames by what limited the evidence of the frame itself (source of the corridor and limiting factor),
with the error against the driven angle per group, and lists the longest episodes.
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from steer_calib import describe, error_of
from steer_stats import FPS, pct, runs, series


def cause(r):
    score = r.get("frame_score")
    score = r["confidence"] if score is None else score
    if score is not None and score >= .5:
        return "(frame itself confident)"
    source = {"visible_road_guidance": "road", "pavement_supported_motion_preview": "motion+pavement",
              "motion_trend_guidance": "motion trend", "wiper_road_guidance": "wiper carry"}.get(r["corridor_source"], r["corridor_source"])
    reason = r["confidence_reason"] or ("partial/limited" if r["g_partial"] else "source cap")
    return f"{source}: {reason[:22]}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    pooled = defaultdict(list)
    frames_all = valid_all = 0
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        s = series(rows)
        error = error_of(s)
        low = s["valid"] & (s["confidence"] < .5)
        valid = int(s["valid"].sum())
        valid_all += valid
        groups = defaultdict(list)
        for i in np.flatnonzero(low):
            groups[cause(rows[i])].append(error[i])
            pooled[cause(rows[i])].append(error[i])
        print(f"\n===== {name}: banner on {int(low.sum())} of {valid} valid frames ({pct(low.sum(), valid).strip()})")
        for key, values in sorted(groups.items(), key=lambda item: -len(item[1]))[:10]:
            print(f"  {pct(len(values), valid)} of valid  {key:44s} error {describe(np.array(values))}")
        if args.list:
            for start, length in sorted(runs(low), key=lambda e: -e[1])[:args.list]:
                part = rows[start:start + length]
                kinds = Counter(cause(r) for r in part).most_common(2)
                status = Counter(r["status"] for r in part).most_common(1)[0][0]
                errors = error[start:start + length]
                errors = errors[np.isfinite(errors)]
                angle = np.nanmean(np.abs(s["angle"][start:start + length]))
                print(f"    {part[0]['frame']}..{part[-1]['frame']} ({length / FPS:5.1f} s) v={np.nanmean(s['speed'][start:start + length]) * 3.6:3.0f} km/h "
                      f"|angle| {angle:5.1f} error {np.median(errors) if len(errors) else float('nan'):5.1f} {status:17s} "
                      + "; ".join(f"{k} x{v}" for k, v in kinds))
    print(f"\nALL videos ({valid_all} valid frames):")
    for key, values in sorted(pooled.items(), key=lambda item: -len(item[1]))[:14]:
        print(f"  {pct(len(values), valid_all)} of valid  {key:44s} error {describe(np.array(values))}")


if __name__ == "__main__":
    main()
