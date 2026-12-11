"""Where does the drawn corridor differ from the measured arc, and which of the two is nearer the driven path?

  python corr_vs_arc.py final_try\\steer_base.pkl [--video 29729_1]

Per station (8, 12, 16, 20, 24 m) and group (steady / changing as in corridor_acc.py):
  |corridor - arc|            median / p90
  corridor nearer the driven path than the arc: share of frames, and the median gain (m) where it is / is not
and the same split by the corridor's source and by the driven steering angle now (straight, bend).
"""
import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

import corridor_acc as acc
from steer_stats import series


def line(label, corridor, arc, truth, keep):
    cells = []
    for k in range(len(acc.XS)):
        ok = keep & np.isfinite(corridor[:, k]) & np.isfinite(arc[:, k]) & np.isfinite(truth[:, k])
        if ok.sum() < 30:
            cells.append("        -        ")
            continue
        apart = np.abs(corridor[ok, k]-arc[ok, k])
        ec, ea = np.abs(corridor[ok, k]-truth[ok, k]), np.abs(arc[ok, k]-truth[ok, k])
        cells.append(f"{np.median(apart):4.2f}/{np.percentile(apart, 90):4.2f} c<a {100.*np.mean(ec < ea):3.0f}% "
                     f"{np.median(ec):4.2f}:{np.median(ea):4.2f}")
    print(f"    {label:22s} " + " | ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    print("cells: |corridor-arc| median/p90, share of frames where the corridor is nearer the driven path, "
          "median error corridor:arc; stations " + ", ".join(f"{x:.0f} m" for x in acc.XS))
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        yaw, smooth = acc.smooth_yaw(rows)
        truth = acc.driven(rows, smooth)
        ref = series(rows)["ref"]
        n = len(rows)
        change = np.full(n, np.nan)
        for i in range(n):
            part = ref[i:i+int(2*acc.FPS)+1]
            if len(part) and np.isfinite(part).all():
                change[i] = np.max(np.abs(part-part[0]))
        corridor = np.array([r["g_y"] if r["g_valid"] else np.full(len(acc.XS), np.nan) for r in rows], float)
        arc = acc.arc_now(rows, yaw)
        sources = np.array([r["g_source"] if r["g_valid"] else "-" for r in rows])
        print(f"\n===== {name}: {n} frames; sources {dict(Counter(sources).most_common(6))}")
        steady, changing = np.isfinite(change) & (change < 4.), np.isfinite(change) & (change >= 4.)
        line("steady", corridor, arc, truth, steady)
        line("changing", corridor, arc, truth, changing)
        for source, _ in Counter(sources).most_common(5):
            if source != "-":
                line("changing "+source[:13], corridor, arc, truth, changing & (sources == source))
        angle = np.abs(np.where(np.isfinite(ref), ref, np.nan))
        line("changing, now <5 deg", corridor, arc, truth, changing & (angle < 5.))
        line("changing, now 5-20", corridor, arc, truth, changing & (angle >= 5.) & (angle < 20.))
        line("changing, now >20", corridor, arc, truth, changing & (angle >= 20.))
        print("    record keys:", sorted(rows[0].keys()))


if __name__ == "__main__":
    main()
