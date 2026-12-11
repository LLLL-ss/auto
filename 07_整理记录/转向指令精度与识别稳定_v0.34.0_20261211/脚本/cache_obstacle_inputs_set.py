"""[v0.34.0 record copy of tools/cache_obstacle_inputs.py: identical except --app (the source tree) and --obstacles
KEY=VALUE overrides of obstacles.* after the camera profile, e.g. classification.hold_frames=0.]

Cache per-frame obstacle observations (tracked boxes + per-box depth samples) for a whole video.

Detection and metric depth cost ~0.15 s per frame; the range fusion/filter costs
microseconds. Caching what the ranger receives lets every change to it be
replayed on all four development videos in seconds (tools/replay_ranging.py).
Only the detector, tracker, wiper detector and depth network run here.

Stored per frame: time, OSD speed, wiper flag, live camera pitch, every tracked
obstacle (id, class, score, box, source, wiper flags) and, per detector box, the
depth map cropped to that box (float16), so the ranger sees exactly what it
would see in the full pipeline. Raw detector boxes below the tracker threshold
are stored too (for the near-vehicle miss analysis).

Usage: python tools/cache_obstacle_inputs.py --video 云E29729_1 --out <dir> [--start 0 --end N]
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
ROOT = APP.parents[1]
CHUNK = 400


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--app", type=Path, default=None)
    parser.add_argument("--obstacles", action="append", default=[])
    args = parser.parse_args()
    global APP
    if args.app is not None:
        APP = args.app.resolve()
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    import torch
    from ruralav import config
    from ruralav.config import apply_camera_profile, resolve_device
    from ruralav.geometry.calibration import build_camera, load_calibration
    from ruralav.geometry.horizon import load_or_estimate
    from ruralav.perception.metric_depth import build_metric_depth
    from ruralav.perception.obstacles import ObstacleDetector
    from ruralav.perception.occlusion_support import mark_obstacles
    from ruralav.perception.wiper import WiperOcclusion
    from ruralav.selfcalib.store import load_selfcal
    from ruralav.speed import SpeedSource
    from ruralav.video import VideoSource
    torch.manual_seed(0)
    np.random.seed(0)
    video = ROOT/"02_原始数据/行车录像"/(args.video+".mp4")
    source = VideoSource(video)
    W, H = source.width, source.height
    end = source.frame_count if args.end < 0 else min(args.end, source.frame_count)
    cfg, profile = apply_camera_profile(config.load_config(), video)
    import yaml
    for item in args.obstacles:
        key, value = item.split("=", 1)
        node = cfg["obstacles"]
        *parents, leaf = key.split(".")
        for name in parents:
            node = node[name]
        node[leaf] = yaml.safe_load(value)
    print("obstacles overrides:", args.obstacles, "classification:", cfg["obstacles"].get("classification"), flush=True)
    device = resolve_device(cfg)
    calib = load_calibration(cfg)
    # The cached horizon estimate is reused; no segmenter is needed when it exists.
    vp = load_or_estimate(cfg, video, None, None, None)
    selfcal = load_selfcal(cfg, profile, W, H)
    cam = build_camera(cfg, W, H, calib, vp, selfcal)
    detector = ObstacleDetector(cfg, device)
    wiper = WiperOcclusion(cfg, W, H)
    depth_model = build_metric_depth(cfg, device)
    speed = SpeedSource(cfg, video)
    raw = {}
    original = detector.weak.update

    def weak(detections):
        raw["rows"] = detections.copy()
        return original(detections)
    detector.weak.update = weak
    out = args.out/args.video
    out.mkdir(parents=True, exist_ok=True)
    with (out/"meta.pkl").open("wb") as stream:
        pickle.dump(dict(cfg=cfg, camera=copy.deepcopy(cam), selfcal=selfcal, calib=calib, width=W, height=H,
                         video=args.video, names=dict(detector.names), fps=source.fps), stream)
    source.seek(args.start)
    rows, first = [], args.start
    started = time.perf_counter()

    def flush():
        nonlocal rows
        if rows:
            tmp = out/f"chunk_{first:06d}.tmp"
            with tmp.open("wb") as stream:
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(out/f"chunk_{first:06d}.pkl")
        rows = []

    for index in range(args.start, end):
        frame, pixels = source.read()
        if pixels is None:
            break
        t = source.time_of(frame)
        w = wiper.update(pixels, t)
        occlusion = w.mask if w.active else None
        obstacles = detector.detect(pixels, t, occlusion_mask=occlusion) if occlusion is not None else detector.detect(pixels, t)
        mark_obstacles(obstacles, occlusion)
        patches = {}
        if depth_model is not None and any(ob.detection_source == "detector" for ob in obstacles):
            depth = depth_model.submit(pixels, cam.fx).cpu().numpy()
            if occlusion is not None:
                from ruralav.perception.occlusion_support import resized_mask
                depth = depth.copy()
                depth[resized_mask(occlusion, depth.shape)] = np.nan
            for k, ob in enumerate(obstacles):
                x1, y1, x2, y2 = ob.box
                a, c = max(0, int(x1)), min(W, int(np.ceil(x2))+1)
                b, d = max(0, int(y1)), min(H, int(np.ceil(y2))+1)
                if c > a and d > b:
                    patches[k] = (a, b, depth[b:d, a:c].astype(np.float16))
        if not rows:
            first = frame
        v, source_name = speed.observed_at(t)
        rows.append(dict(frame=frame, t=float(t), speed=float(v), wiper=bool(w.active), pitch=float(cam.pitch),
                         obstacles=copy.deepcopy(obstacles), patches=patches,
                         raw=raw.get("rows", np.empty((0, 6), np.float32)).astype(np.float32)))
        raw.clear()
        if len(rows) >= CHUNK:
            flush()
            rate = (index-args.start+1)/(time.perf_counter()-started)
            print(f"{args.video} {index+1}/{end} {rate:.1f} fps", flush=True)
    flush()
    source.close()
    print("DONE", args.video, flush=True)


if __name__ == "__main__":
    main()
