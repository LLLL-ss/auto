"""Are two obstacle caches (cache_obstacle_inputs.py / cache_vkitti.py) identical frame by frame?

  python same_obstacle_cache.py DIR_A DIR_B [--videos a,b]

Compares per frame: the obstacles (every dataclass field, NaN equal to NaN), the raw detector rows, the depth patches
(float16 arrays) and the scalar fields (t, speed, wiper, pitch).
"""
import argparse
import dataclasses
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"))


def same_value(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


def same_obstacle(a, b):
    return all(same_value(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))


def frames(folder):
    for chunk in sorted(folder.glob("chunk_*.pkl")):
        with chunk.open("rb") as stream:
            yield from pickle.load(stream)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("a", type=Path)
    a.add_argument("b", type=Path)
    a.add_argument("--videos")
    args = a.parse_args()
    videos = args.videos.split(",") if args.videos else sorted(p.name for p in args.a.iterdir() if (p / "meta.pkl").exists())
    all_same = True
    for video in videos:
        n = bad = 0
        first = None
        for x, y in zip(frames(args.a / video), frames(args.b / video)):
            n += 1
            ok = (x["frame"] == y["frame"] and same_value(x["t"], y["t"]) and same_value(x["speed"], y["speed"])
                  and x["wiper"] == y["wiper"] and same_value(x["pitch"], y["pitch"])
                  and np.array_equal(x["raw"], y["raw"], equal_nan=True)
                  and len(x["obstacles"]) == len(y["obstacles"])
                  and all(same_obstacle(p, q) for p, q in zip(x["obstacles"], y["obstacles"]))
                  and x["patches"].keys() == y["patches"].keys()
                  and all(x["patches"][k][:2] == y["patches"][k][:2]
                          and np.array_equal(x["patches"][k][2], y["patches"][k][2], equal_nan=True) for k in x["patches"]))
            if not ok:
                bad += 1
                first = first if first is not None else x["frame"]
        all_same &= bad == 0
        print(f"{video}: {n} frames compared, {bad} differ" + (f" (first at frame {first})" if bad else ""))
    print("ALL IDENTICAL" if all_same else "DIFFERENT")


if __name__ == "__main__":
    main()
