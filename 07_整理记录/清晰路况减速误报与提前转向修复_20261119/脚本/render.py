"""Render selected frames with the standard overlay plus the fitted centre line, reference line and steering target.

  python render.py --video 29415_1 --start 2860 --frames 60 --pick 2889,2895,2901,2907 --out shots [--app tree]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def line(image, points, color, thickness=2):
    if points is None:
        return
    points = np.asarray(points, float)
    ok = np.isfinite(points).all(axis=1)
    if ok.sum() >= 2:
        cv2.polylines(image, [np.rint(points[ok]).astype(np.int32).reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--video", required=True)
    a.add_argument("--start", type=int, required=True)
    a.add_argument("--frames", type=int, default=60)
    a.add_argument("--warmup", type=int, default=48)
    a.add_argument("--pick", default="")
    a.add_argument("--every", type=int, default=0)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--width", type=int, default=1100)
    a.add_argument("--layers", default="")
    a.add_argument("--plain", action="store_true")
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
    from ruralav.viz.render import LAYERS, Renderer

    name = args.video if args.video.startswith("云E") else "云E" + args.video
    video = VIDEOS / (name + ".mp4")
    source = VideoSource(video)
    config = str(args.app / "configs" / "default.yaml") if args.app != APP else None
    cfg = load_config(config)
    pipe = Pipeline(cfg, video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    picks = {int(v) for v in args.pick.split(",") if v}
    layers = {key: key in args.layers.split(",") for key in LAYERS} if args.layers else {}
    args.out.mkdir(parents=True, exist_ok=True)
    source.seek(max(0, args.start - args.warmup))
    index, frame = source.read()
    while frame is not None and index < args.start + args.frames:
        result = pipe.process(index, source.time_of(index), frame)
        wanted = index in picks or (args.every and index >= args.start and (index - args.start) % args.every == 0)
        if wanted:
            image = renderer.draw(frame, result, layers or None)
            plain = image.copy()
            road, turn, g = result.road, result.vehicle_turn, result.road_guidance
            line(image, road.center_px, (255, 255, 255), 2)
            line(image, road.ref_px, (255, 0, 255), 2)
            if g is not None and g.valid and math.isfinite(g.target_x_m):
                for camera in (pipe.visible_verge.cam, pipe.cam):
                    try:
                        scale = float(pipe.selfcal.get("cam_height_m")) / camera.height_m
                        u, v = camera.ground_to_image(np.array([g.target_x_m / scale]), np.array([g.target_y_m / scale]))
                        cv2.circle(image, (int(u[0]), int(v[0])), 9, (0, 0, 255) if camera is pipe.cam else (0, 140, 255), 2, cv2.LINE_AA)
                    except Exception:
                        pass
            cv2.line(image, (int(pipe.cam.cx), int(pipe.H * .55)), (int(pipe.cam.cx), pipe.H - 1), (200, 200, 200), 1)
            text = [f"{index} road={road.status} {road.confidence:.2f} src={road.geometry_source} deg={road.conf_parts.get('fit_degree', '-')}",
                    f"turn={turn.angle_deg:+.2f} raw={turn.raw_angle_deg:+.2f} tx={turn.corridor_target_x_m:.1f} ty={turn.corridor_target_y_m:+.2f} {turn.corridor_source}",
                    f"adv={result.advisory.state} yaw={result.motion.yaw_rate_deg_s:+.2f} wiper={int(result.wiper_active)}"]
            for row, value in enumerate(text):
                cv2.putText(image, value, (int(source.width * .38), 40 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, value, (int(source.width * .38), 40 + 30 * row), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2, cv2.LINE_AA)
            if args.plain:
                image = plain
            scale = args.width / image.shape[1]
            small = cv2.resize(image, (args.width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(args.out / f"{args.video}_{index:06d}.jpg"))
        index, frame = source.read()
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    print("done", args.out)


if __name__ == "__main__":
    main()
