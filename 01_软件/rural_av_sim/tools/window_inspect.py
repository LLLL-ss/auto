"""Print per-frame rows of a `window_report.py` run (causes of flicker, obstacle rows)."""
from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--video")
    parser.add_argument("--start", type=int)
    parser.add_argument("--obstacles", action="store_true")
    args = parser.parse_args()
    with open(args.run, "rb") as handle:
        run = pickle.load(handle)
    for window in run["windows"]:
        if (args.video and window["video"] != args.video) or (args.start is not None and window["start"] != args.start):
            continue
        print(f"== {window['video']} {window['start']}")
        previous = None
        for r in window["frames"]:
            mask = None
            if r["mask"] is not None:
                mask = np.unpackbits(r["mask"], axis=1)[:, :r["mask_shape"][1]].astype(bool)
            change = (np.count_nonzero(mask != previous) / max(np.count_nonzero(mask | previous), 1)
                      if mask is not None and previous is not None else math.nan)
            previous = mask
            t = r["timing"]
            flags = "".join(c if t.get(k) else "-" for c, k in (
                ("R", "refinement_attempted"), ("A", "refinement_adopted"), ("T", "turn_specialist_adopted"),
                ("V", "visible_verge_geometry"), ("W", "wiper_active"), ("M", "motion_guided_path"),
                ("N", "near_pavement_recovered_fraction"), ("S", "surface_recovered_fraction")))
            line = (f"{r['frame']:6d} {t.get('pipeline', 0):6.0f}ms d{t.get('detect', 0):4.0f} s{t.get('segment', 0):4.0f} "
                    f"r{t.get('road', 0):4.0f} p{t.get('plan', 0):4.0f} w{t.get('wiper', 0):3.0f} | {flags} "
                    f"area={0 if mask is None else mask.mean():.3f} chg={change:.3f} {r['road_status']:4s} "
                    f"{r['road_conf']:.2f} {r['road_source'][:14]:14s} | turn={r['turn_deg']:+7.2f} tgt={r['turn_target']:+7.2f} "
                    f"yaw={r['yaw_rate']:+6.2f} {r['guidance_source'][:18]:18s} L={r['guidance_len']:4.1f}")
            if args.obstacles:
                line += " | " + "; ".join(
                    f"{o['cls']}#{o['id']} {o['score']:.2f} {o['src'][:4]} "
                    f"[{o['box'][0]:.0f},{o['box'][1]:.0f},{o['box'][2]:.0f},{o['box'][3]:.0f}] "
                    f"{o['dist']:.1f} {o['status']}" for o in r["obstacles"])
            print(line)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
