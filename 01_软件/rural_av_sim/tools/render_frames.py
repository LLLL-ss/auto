"""Render the reported problem frames with the current pipeline.

Each frame is processed with a short run-up so tracking and steering state are
real, then the rendered frame is saved for inspection.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS, Renderer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--runup", type=int, default=24)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = VideoSource(a.video)
    pipe = Pipeline(load_config(None), a.video, src.width, src.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    for target in a.frames:
        pipe.reset()
        src.seek(max(0, target - a.runup))
        result = None
        while True:
            idx, frame = src.read()
            if frame is None or idx > target:
                break
            result = pipe.process(idx, src.time_of(idx), frame)
            if idx == target:
                drawn = renderer.draw(frame, result, {**DEFAULT_LAYERS, "hud": True, "bev": False})
                cv2.imencode(".jpg", drawn)[1].tofile(str(out / f"r{idx}.jpg"))
                print(idx, result.road.status, round(result.road.confidence, 2),
                      result.vehicle_turn.status,
                      None if not result.vehicle_turn.valid else round(result.vehicle_turn.angle_deg, 1),
                      [(o.cls, round(o.score, 2), o.zone) for o in result.obstacles])
    src.close()


if __name__ == "__main__":
    main()
