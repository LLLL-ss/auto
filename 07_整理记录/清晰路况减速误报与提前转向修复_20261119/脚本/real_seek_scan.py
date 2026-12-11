"""Cold starts of the real pipeline (networks included): what the software shows at one frame after a jump.

  python real_seek_scan.py --out seek_real\\base.txt [--app TREE] [--video 29415_1] [--frame 2907]
                           [--first 2850] [--last 2906]

For every start frame S the pipeline is reset and the frames S .. frame are processed in order: the first
gui.seek_warmup_frames of them without look-ahead and the rest with it, as PlaybackWorker._seek and _advance
do after a jump to S + warm-up while playing. One line per start with what is shown at `frame`. Unlike
seek_scan.py (steering stage restarted on the cached results of an uninterrupted run), the whole pipeline
starts cold here, which is what a jump in the GUI does.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", default=None)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--frame", type=int, default=2907)
    a.add_argument("--first", type=int, default=2850)
    a.add_argument("--last", type=int, default=2906)
    args = a.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    app = Path(args.app).resolve() if args.app else APP
    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)
    import torch
    import ruralav
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = config.load_config(str(app / "configs" / "default.yaml") if app != APP else None)
    warm = int(cfg["gui"]["seek_warmup_frames"])
    source = VideoSource(video)
    pipe = Pipeline(cfg, video, source.width, source.height, front_process=True)
    lines = [f"version {ruralav.__version__} | source tree {app} | {video.stem} | shown at frame {args.frame} | warm-up {warm} frames"]
    counts = {}
    began = time.perf_counter()
    for start in range(args.first, args.last + 1):
        source.seek(start)
        pipe.reset()
        ahead, result = None, None
        while True:
            idx, img = ahead if ahead is not None else source.read()
            ahead = None
            if img is None or idx > args.frame:
                break
            following = source.read() if idx - start >= warm else (None, None)
            if following[1] is not None:
                ahead = following
                result = pipe.process(idx, source.time_of(idx), img, (following[0], source.time_of(following[0]), following[1]))
            else:
                result = pipe.process(idx, source.time_of(idx), img)
            if idx == args.frame:
                break
        if result is None or result.frame_idx != args.frame:
            lines.append(f"start {start}: frame {args.frame} not reached")
            continue
        turn, guidance = result.vehicle_turn, result.road_guidance
        shown = turn.direction if turn.valid else "none"
        counts[shown] = counts.get(shown, 0) + 1
        jump = start + warm
        lines.append(
            f"start {start} ({'jump to ' + str(jump) if jump <= args.frame else 'no jump in the GUI shows this frame'}): "
            f"{shown} {turn.angle_deg:+.2f} deg, valid {int(turn.valid)}, confidence {turn.confidence:.2f}, source {turn.source}"
            f" | guidance {guidance.source if guidance is not None else '-'} "
            f"{(guidance.distance_m if guidance is not None and guidance.valid else float('nan')):.1f} m"
            f" | road {result.road.status} {result.road.confidence:.2f}"
            f" | advice {result.advisory.state} {result.advisory.reason}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines.append(f"shown at frame {args.frame} over {sum(counts.values())} cold starts: "
                 + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    lines.append(f"seconds {time.perf_counter() - began:.0f}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    source.close()
    pipe.close()
    print(lines[-2])


if __name__ == "__main__":
    main()
