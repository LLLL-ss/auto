"""Record actual motion evidence and end-to-end rendering cost for turn recovery."""
from __future__ import annotations

import argparse
import cProfile
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="before")
    parser.add_argument("--frames", type=int, default=768)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--video", default="云E29415_1")
    args = parser.parse_args()
    record = ROOT.parents[1] / "07_整理记录/转向回正与显示优化_v0.5.7"
    record.mkdir(parents=True, exist_ok=True)
    video = ROOT.parents[1] / "02_原始数据/行车录像" / (args.video + ".mp4")
    source = VideoSource(video)
    source.seek(args.start)
    pipe = Pipeline(load_config(), video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    tracker = pipe.motion_tracker
    accept = tracker._accept
    current = {}

    def capture(result, dt):
        current.update(raw_rate=result.yaw_rate_deg_s, step=result.turn_angle_deg, dt=dt,
                       sd=result.sd_rate_deg_s, confidence=result.confidence, inliers=result.n_inliers)
        return accept(result, dt)

    tracker._accept = capture
    rows, snapshots = [], {}
    profiler = cProfile.Profile()
    layers = {**DEFAULT_LAYERS, "hud": False, "bev": False}
    try:
        for k in range(args.frames):
            started = time.perf_counter()
            idx, img = source.read()
            if img is None:
                break
            decoded = time.perf_counter()
            current.clear()
            result = pipe.process(idx, source.time_of(idx), img)
            inferred = time.perf_counter()
            if idx in (672, 688, 704):
                profiler.enable()
            vis = renderer.draw(img, result, layers)
            renderer.draw_bev(result, (300, 300))
            profiler.disable()
            ended = time.perf_counter()
            turn = result.vehicle_turn
            row = dict(frame=idx, time=result.t_s, valid=turn.valid, direction=turn.direction,
                       angle=turn.angle_deg if turn.valid else None,
                       rate=result.motion.yaw_rate_deg_s if turn.valid else None,
                       observation=dict(current), note=result.motion.note,
                       timing={**result.timing_ms, "decode": (decoded-started)*1000,
                               "render": (ended-inferred)*1000, "wall": (ended-started)*1000})
            rows.append(row)
            if idx in (480, 560, 600, 624, 640, 656, 672, 688, 704, 720, 736):
                cv2.imencode(".jpg", vis)[1].tofile(str(record / f"{args.label}_{idx}.jpg"))
                snapshots[idx] = (img, result)
            if k % 64 == 0:
                print(args.label, idx, turn.direction, row["angle"], flush=True)
    finally:
        source.close()
    tag = f"{args.label}_{args.video}_{args.start}"
    report = dict(video=str(video), pipeline=pipe.describe(), frames=rows)
    (record / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (record / f"{tag}_snapshots.pkl").open("wb") as handle:
        pickle.dump(snapshots, handle)
    profiler.dump_stats(str(record / f"{tag}_render.prof"))
    sample = rows[16:]
    summary = {key: float(np.median([r["timing"][key] for r in sample])) for key in ("pipeline", "render", "wall")}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
