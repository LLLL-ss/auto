"""Which frames lose the road warning with the candidate rule, by kind of road evidence; sample frames to look at.

  python removed.py --base fsm_base.pkl --cand fsm_cand.pkl [--video V] [--pick KIND --count 6]

Kinds: measured (geometry measured this frame, status low only by a completion cap), corridor-low/hold/fail (geometry
not measured, corridor checked on this frame's pavement), standing, brief (weak evidence, not sustained).
--pick prints `count` evenly spread frame numbers of that kind for sheet.py --frames.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fsm_replay import APP, kind, load, pct, verified


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, default=Path("cache_base_slim"))
    a.add_argument("--base", type=Path, required=True)
    a.add_argument("--cand", type=Path, required=True)
    a.add_argument("--video", default=None)
    a.add_argument("--pick", default=None)
    a.add_argument("--count", type=int, default=6)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    sys.path.insert(0, str(APP))
    with args.base.open("rb") as stream:
        base = pickle.load(stream)
    with args.cand.open("rb") as stream:
        cand = pickle.load(stream)
    weights = {"coverage": 1.0, "bilateral": 0.8, "fit": 1.0, "inlier": 0.8, "seg": 0.6, "range": 0.8, "temporal": 1.0}

    def measured(parts, confidence):
        keys = [k for k in parts if k in weights]
        if not keys:
            return confidence
        return float(np.exp(sum(weights[k] * np.log(max(parts[k], 1e-3)) for k in keys) / sum(weights[k] for k in keys)))

    for name, (rows, _) in load(args.cache, args.video).items():
        n = min(len(rows), len(base[name]["result"]), len(cand[name]["result"]))
        kinds, frames = Counter(), {}
        for row, old, new in zip(rows[:n], base[name]["result"][:n], cand[name]["result"][:n]):
            was = kind(*old).endswith("道路置信度") or old[0] == "LOST"
            now = kind(*new).endswith("道路置信度") or new[0] == "LOST"
            if not was or now:
                if now and not was:
                    kinds["ADDED"] += 1
                    frames.setdefault("ADDED", []).append(row["frame"])
                continue
            road, speed = row["road"], row["fsm"]["speed"]
            good = road["status"] == "ok" or (road["status"] == "low" and measured(road["parts"], road["confidence"]) >= .45)
            if np.isfinite(speed) and speed <= .8:
                label = "standing"
            elif good:
                label = "measured" if road["status"] == "low" else "release"      # 'release': the old advice was only waiting to clear
            elif verified(row):
                label = f"corridor-{road['status']}"
            else:
                label = "brief"
            kinds[label] += 1
            frames.setdefault(label, []).append(row["frame"])
        total = sum(v for k, v in kinds.items() if k != "ADDED")
        print(f"{name}: {n} frames; road warning removed on {total} ({pct(total, n)}): " +
              " ".join(f"{k}={v} ({pct(v, n).strip()})" for k, v in kinds.most_common()))
        if args.pick and args.pick in frames:
            chosen = np.random.default_rng(args.seed).choice(frames[args.pick], size=min(args.count, len(frames[args.pick])), replace=False)
            print("  frames:", ",".join(str(int(v)) for v in sorted(chosen)))


if __name__ == "__main__":
    main()
