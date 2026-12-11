"""Profile the pipeline over several windows: stage timings without the profiler, then cProfile.

  python prof.py --video 29415_1 --starts 2850 9000 15000 --frames 96 --out prof_base [--app tree] [--no-cprofile]
"""
from __future__ import annotations

import argparse
import cProfile
import collections
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--video", required=True)
    a.add_argument("--starts", type=int, nargs="+", required=True)
    a.add_argument("--frames", type=int, default=96)
    a.add_argument("--warmup", type=int, default=24)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--no-cprofile", action="store_true")
    a.add_argument("--top", type=int, default=70)
    args = a.parse_args()
    args.out = args.out.resolve()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(args.app))
    os.chdir(args.app)
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    name = args.video if args.video.startswith("云E") else "云E" + args.video
    video = VIDEOS / (name + ".mp4")
    source = VideoSource(video)
    pipe = Pipeline(load_config(str(args.app / "configs" / "default.yaml") if args.app != APP else None),
                    video, source.width, source.height)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for label, profiled in (("plain", False), ("cprofile", True)):
        if profiled and args.no_cprofile:
            continue
        profiler = cProfile.Profile() if profiled else None
        stages = collections.defaultdict(list)
        wall = []
        for start in args.starts:
            pipe.reset()
            source.seek(max(0, start - args.warmup))
            index, frame = source.read()
            while frame is not None and index < start + args.frames:
                measured = index >= start
                if measured and profiler:
                    profiler.enable()
                began = time.perf_counter()
                result = pipe.process(index, source.time_of(index), frame)
                elapsed = time.perf_counter() - began
                if measured and profiler:
                    profiler.disable()
                if measured:
                    wall.append(elapsed * 1e3)
                    for key, value in (getattr(result, "timing_ms", None) or {}).items():
                        if isinstance(value, (int, float)):
                            stages[key].append(float(value))
                index, frame = source.read()
        wall = np.array(wall)
        summary = dict(frames=int(len(wall)), mean_ms=float(wall.mean()), median_ms=float(np.median(wall)),
                       p90_ms=float(np.quantile(wall, .9)), fps=float(1e3 / wall.mean()),
                       stages={k: [float(np.mean(v)), float(np.median(v)), len(v)] for k, v in stages.items()})
        report[label] = summary
        print(f"[{label}] frames={len(wall)} mean={wall.mean():.1f} ms median={np.median(wall):.1f} p90={np.quantile(wall, .9):.1f} fps={1e3 / wall.mean():.2f}")
        if not profiled:
            for key, value in sorted(stages.items(), key=lambda kv: -np.mean(kv[1])):
                if np.mean(value) >= .3:
                    print(f"   {key:<30} mean={np.mean(value):8.2f} median={np.median(value):8.2f}")
        else:
            profiler.dump_stats(str(args.out / "profile.pstats"))
            for order in ("tottime", "cumulative"):
                stream = io.StringIO()
                pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(order).print_stats(args.top)
                (args.out / f"top_{order}.txt").write_text(stream.getvalue(), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    print("done")


if __name__ == "__main__":
    main()
