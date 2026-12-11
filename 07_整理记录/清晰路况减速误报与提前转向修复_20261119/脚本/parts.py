"""Confidence parts of the road geometry by status / reason.

  python parts.py --cache cache_base_slim [--video 29415_1] [--rows 12]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze import load


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--video", default=None)
    a.add_argument("--rows", type=int, default=0)
    a.add_argument("--start", type=int, default=0)
    args = a.parse_args()
    data = load(args.cache, args.video)
    keys = Counter()
    groups = defaultdict(list)
    for name, rows in data.items():
        for r in rows:
            road = r["road"]
            keys.update(road["parts"].keys())
            reason = road["reason"].split("；")[0][:20]
            groups[(road["status"], reason)].append(road)
    print("part keys:", dict(keys))
    names = [k for k, _ in keys.most_common()]
    print(f"{'status':5s} {'n':>6s} {'conf':>5s} " + " ".join(f"{k[:9]:>9s}" for k in names) + "  reason")
    for (status, reason), roads in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        conf = np.median([r["confidence"] for r in roads])
        cells = []
        for k in names:
            values = [r["parts"][k] for r in roads if k in r["parts"]]
            cells.append(f"{np.median(values):9.2f}" if values else f"{'-':>9s}")
        print(f"{status:5s} {len(roads):6d} {conf:5.2f} " + " ".join(cells) + "  " + reason)
    if args.rows:
        for name, rows in data.items():
            print("\n", name)
            for r in rows[args.start:args.start + args.rows]:
                road = r["road"]
                print(r["frame"], road["status"], f"{road['confidence']:.2f}", road["source"], road["reason"][:40],
                      {k: round(v, 2) for k, v in road["parts"].items()}, "|", r["adv"][0], r["adv"][1][:30])


if __name__ == "__main__":
    main()
