"""Cache current-frame depth/detections to audit near-vehicle ranging changes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(val) for val in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--start", type=int, default=864)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-frames", type=int, nargs="*", default=[968, 969, 970])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = VideoSource(args.video)
    pipe = Pipeline(load_config(), args.video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    original = pipe.metric_depth.submit
    current = {}

    def submit(*values):
        value = original(*values)
        current["depth"] = value
        return value

    pipe.metric_depth.submit = submit
    rows = []
    source.seek(args.start)
    try:
        for _ in range(args.frames):
            current.clear()
            idx, frame = source.read()
            if frame is None:
                break
            result = pipe.process(idx, source.time_of(idx), frame)
            if "depth" in current:
                np.savez_compressed(args.out / f"depth_{idx}.npz",
                                    depth=current["depth"].cpu().numpy().astype(np.float16))
            rows.append(clean({"frame": idx, "t": result.t_s, "camera": asdict(pipe.cam),
                               "obstacles": [asdict(o) for o in result.obstacles],
                               "timing_ms": result.timing_ms, "turn": asdict(result.vehicle_turn)}))
            if idx % 16 == 0 or idx in args.save_frames:
                cv2.imencode(".jpg", frame)[1].tofile(str(args.out / f"raw_{idx}.jpg"))
                cv2.imencode(".jpg", renderer.draw(frame, result, {"hud": False, "bev": False}))[1].tofile(
                    str(args.out / f"before_{idx}.jpg"))
            if (idx - args.start + 1) % 32 == 0:
                print(idx, [(o.track_id, o.distance_text, o.distance_source,
                             round(o.distance_ground_m, 2), round(o.distance_depth_m, 2))
                            for o in result.obstacles], flush=True)
        (args.out / "observations.json").write_text(json.dumps(clean({"pipeline": pipe.describe(),
            "config": pipe.cfg, "calibration": pipe.calib, "selfcal": pipe.selfcal, "frames": rows}),
            ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    finally:
        source.close()


if __name__ == "__main__":
    main()
