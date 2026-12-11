"""How often the larger segmentation model is requested, and how predictable that is from the previous frame.

  python timing.py --cache cache_base_slim
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analyze import load, pct


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    args = a.parse_args()
    for name, rows in load(args.cache).items():
        n = len(rows)
        get = lambda key: np.array([r["timing"].get(key, 0.) for r in rows], float)
        used = (get("refinement_attempted") > 0) | (get("shadow_model") > 0) | (get("loss_model") > 0)
        specialist = get("turn_specialist_attempted") > 0
        print(f"\n{name}: {n} frames; larger model requested {pct(used.sum(), n)} (refinement {pct((get('refinement_attempted') > 0).sum(), n)}, "
              f"adopted {pct((get('refinement_adopted') > 0).sum(), n)}, shadow {pct((get('shadow_model') > 0).sum(), n)}, loss {pct((get('loss_model') > 0).sum(), n)}); "
              f"specialist {pct(specialist.sum(), n)}")
        previous, current = used[:-1], used[1:]
        hit = np.sum(previous & current)
        print(f"  predict 'same as previous frame': requested and predicted {pct(hit, current.sum())} of requests; "
              f"predicted but not requested {pct(np.sum(previous & ~current), n)} of frames")
        for window in (4, 16):
            recent = np.array([used[max(0, i - window):i].any() for i in range(1, n)])
            print(f"  predict 'any of last {window}': covers {pct(np.sum(recent & current), current.sum())} of requests; wasted {pct(np.sum(recent & ~current), n)} of frames")
        keys = ["pipeline", "road", "plan", "detect", "refinement", "segment", "motion", "road_preview", "wiper", "turn_specialist_ms", "ranging", "signal", "bypass", "person_review"]
        print("  mean ms (GPU shared with other jobs while cached):", " ".join(f"{k}={get(k).mean():.1f}" for k in keys))


if __name__ == "__main__":
    main()
