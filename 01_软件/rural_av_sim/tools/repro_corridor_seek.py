"""Reproduce GUI-style seek/playback and log every corridor stage per frame.

The GUI resets the pipeline on a seek and silently warms up only
``gui.seek_warmup_frames`` frames, so its history differs from a long
continuous validation run.  This tool replays exactly that path on the
original video and records the primary/preview/motion/selected outputs.

Usage:
  python tools/repro_corridor_seek.py --video 云E29729_1 --start 221 --end 300 --out <dir>
  (``--start`` is the first frame processed after reset; set it to the
   seek target minus the warm-up count to mimic a GUI seek.)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]


def summary(g):
    pts = np.asarray(g.center_ground, float) if g.center_ground is not None else None
    ok = pts is not None and pts.ndim == 2 and len(pts) >= 2
    return dict(valid=bool(g.valid), source=g.source, reason=g.reason,
                near=[round(float(pts[0, 0]), 2), round(float(pts[0, 1]), 2)] if ok else None,
                far=[round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2)] if ok else None,
                length=round(float(g.distance_m), 2) if g.valid else None,
                partial=bool(getattr(g, "partially_visible", False)),
                bottom_px=(None if g.polygon_px is None else
                           [round(float(v), 1) for v in _bottom(np.asarray(g.polygon_px, float))]))


def _bottom(px):
    n = len(px)//2
    # first centre sample's two side vertices: index 0 and 2n-1
    return [*px[0], *px[2*n-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render", default="", help="comma separated frames to render")
    args = parser.parse_args()
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    torch.manual_seed(0)
    np.random.seed(0)
    video = ROOT/"02_原始数据/行车录像"/(args.video+".mp4")
    source = VideoSource(video)
    pipe = Pipeline(config.load_config(), video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    stages = {}
    for key, tracker in (("primary", pipe.road_guidance_primary), ("preview", pipe.road_guidance),
                         ("motion", pipe.pavement_motion_guidance)):
        original = tracker.update
        def wrapped(*a, _key=key, _original=original, **k):
            out = _original(*a, **k)
            stages[_key] = out
            return out
        tracker.update = wrapped
    render = {int(v) for v in args.render.split(",") if v}
    args.out.mkdir(parents=True, exist_ok=True)
    pipe.reset()
    source.seek(args.start)
    rows = []
    for index in range(args.start, args.end):
        frame, pixels = source.read()
        assert frame == index and pixels is not None
        stages.clear()
        started = time.perf_counter()
        result = pipe.process(frame, source.time_of(frame), pixels)
        g = result.road_guidance
        turn = result.steering_wheel_turn
        row = dict(frame=frame, t=round(result.t_s, 4), ms=round((time.perf_counter()-started)*1e3, 1),
                   road_status=result.road.status, road_conf=round(float(result.road.confidence), 3),
                   speed=round(float(getattr(result.prediction, "speed_mps", float("nan"))), 2),
                   yaw=round(float(getattr(result.prediction, "yaw_rate_deg_s", float("nan"))), 2),
                   pred_valid=bool(getattr(result.prediction, "valid", False)),
                   steer_valid=bool(getattr(turn, "valid", False)),
                   steer=round(float(getattr(turn, "angle_deg", float("nan"))), 2),
                   shown=summary(g), **{k: summary(v) for k, v in stages.items()})
        rows.append(row)
        s = row["shown"]
        print(frame, "SHOWN" if s["valid"] else "----", s["source"][:18], s["near"], s["length"],
              "| P", row["primary"]["valid"], row["primary"]["reason"][:16],
              "| V", row["preview"]["valid"], row["preview"]["reason"][:16],
              "| M", row["motion"]["valid"], row["motion"]["reason"][:20],
              "| road", row["road_status"], row["road_conf"], "yaw", row["yaw"], flush=True)
        if frame in render:
            import cv2
            image = renderer.draw(pixels, result, {"bev": False})
            ok, buf = cv2.imencode(".png", image)
            buf.tofile(str(args.out/f"frame_{frame:06d}.png"))
    (args.out/"stages.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    source.close()


if __name__ == "__main__":
    main()
