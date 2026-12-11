"""cProfile the pipeline over every measured frame of several windows (not just one)."""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--starts", type=int, nargs="+", default=[1160, 9950, 14100, 17400, 18690])
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--top", type=int, default=60)
    a = p.parse_args()
    src = VideoSource(a.video)
    pipe = Pipeline(load_config(None), a.video, src.width, src.height)
    prof = cProfile.Profile()
    wall = 0.0
    n = 0
    for start in a.starts:
        pipe.reset()
        src.seek(start)
        for i in range(a.frames + a.warmup):
            idx, frame = src.read()
            if frame is None:
                break
            if i >= a.warmup:
                prof.enable()
                t = time.perf_counter()
            pipe.process(idx, src.time_of(idx), frame)
            if i >= a.warmup:
                wall += time.perf_counter() - t
                prof.disable()
                n += 1
    src.close()
    prof.dump_stats(a.out)
    print(f"frames={n} mean_ms={wall / max(n, 1) * 1e3:.1f}")
    st = pstats.Stats(a.out)
    st.sort_stats("tottime").print_stats(a.top)
    st.sort_stats("cumulative").print_stats(a.top)


if __name__ == "__main__":
    main()
