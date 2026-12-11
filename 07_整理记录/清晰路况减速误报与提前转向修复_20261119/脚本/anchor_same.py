"""Does the recomputed corridor (steer_replay.py --anchor) equal the corridor stored in the cache?

  python anchor_same.py <recomputed.pkl> <from cache.pkl>

Compares, on the frames both files hold, whether a corridor was drawn, its lateral offsets at 8..24 m,
its length and the steering suggestion.
"""
import pickle
import sys

import numpy as np


def load(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def main():
    mine, cached = load(sys.argv[1]), load(sys.argv[2])
    for name in sorted(mine):
        if name not in cached:
            continue
        a = {r["frame"]: r for r in mine[name]}
        b = {r["frame"]: r for r in cached[name]}
        frames = sorted(set(a) & set(b))
        drawn = offsets = length = angle = 0
        worst = 0.
        for f in frames:
            x, y = a[f], b[f]
            drawn += x["g_valid"] != y["g_valid"]
            p, q = np.asarray(x["g_y"], float), np.asarray(y["g_y"], float)
            both = np.isfinite(p) & np.isfinite(q)
            different = bool((np.isfinite(p) != np.isfinite(q)).any() or (both.any() and np.abs(p[both]-q[both]).max() > 1e-6))
            offsets += different
            if both.any():
                worst = max(worst, float(np.abs(p[both]-q[both]).max()))
            length += (x["g_length"] is None) != (y["g_length"] is None) or (
                x["g_length"] is not None and abs(x["g_length"]-y["g_length"]) > 1e-6)
            angle += x["valid"] != y["valid"] or (x["valid"] and abs((x["angle"] or 0.)-(y["angle"] or 0.)) > 1e-6)
        print(f"{name}: frames {len(frames)}, drawn differs {drawn}, offsets differ {offsets} (largest {worst:.4f} m), "
              f"length differs {length}, suggested angle differs {angle}")


if __name__ == "__main__":
    main()
