"""How often the optional networks run, from the timing stored in the cache rows.

  python refine_usage.py [--cache cache_base]

Per video: share of frames in which the larger road model was read (refinement, shadow review, loss review),
the turn specialist and the depth model; and how well 'used in the previous frame' predicts 'used in this one'.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", default="cache_base")
    args = a.parse_args()
    for folder in sorted(Path(args.cache).iterdir()):
        if not folder.is_dir():
            continue
        rows = []
        for f in sorted(folder.glob("chunk_*.pkl")):
            with f.open("rb") as stream:
                rows.extend(r.get("timing") or {} for r in pickle.load(stream))
        n = len(rows)
        if not n:
            continue
        def col(key):
            return np.array([float(r.get(key, 0.) or 0.) for r in rows])
        refine, shadow, loss = col("refinement_attempted") > 0, col("shadow_model") > 0, col("loss_model") > 0
        larger = refine | shadow | loss
        turn = col("turn_specialist_attempted") > 0
        ms = col("refinement")
        print(f"\n{folder.name}: {n} frames")
        print(f"  larger road model read: {100.*larger.mean():5.1f}% of frames  (refinement {100.*refine.mean():.1f}%, shadow review {100.*shadow.mean():.1f}%, loss review {100.*loss.mean():.1f}%)")
        print(f"  turn specialist read  : {100.*turn.mean():5.1f}%   refinement adopted {100.*(col('refinement_adopted') > 0).mean():.1f}%")
        if refine.any():
            print(f"  refinement time when attempted (under load): median {np.median(ms[refine]):.0f} ms")
        previous, current = larger[:-1], larger[1:]
        hit = (previous & current).sum()
        print(f"  rule 'start it when it was read in the previous frame': started on {100.*previous.mean():.1f}% of frames, "
              f"covers {100.*hit/max(1, current.sum()):.1f}% of the reads, wasted on {100.*(previous & ~current).sum()/max(1, len(current)):.1f}% of frames")
        for window in (4, 16):
            recent = np.array([larger[max(0, i-window):i].any() for i in range(1, n)])
            hit = (recent & current).sum()
            print(f"  rule 'read within the last {window} frames': started on {100.*recent.mean():.1f}%, covers {100.*hit/max(1, current.sum()):.1f}% of the reads, "
                  f"wasted on {100.*(recent & ~current).sum()/max(1, len(current)):.1f}% of frames")


if __name__ == "__main__":
    main()
