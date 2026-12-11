"""tools/cache_obstacle_inputs.py for a Virtual KITTI 2 image sequence (evaluation only, nothing in the app changes).

  python cache_vkitti.py --scene Scene01 --out <dir> [--app <source tree>] [--variant clone]

Same per-frame work and cache layout as tools/cache_obstacle_inputs.py of the given tree (detector + tracker, wiper
detector, metric depth patches per box, raw detector rows), so tools/replay_ranging.py replays the ranger on it. The
differences are only where the input comes from:
  - frames: datasets/vkitti2/data/<scene>/<variant>/frames/rgb/Camera_0/rgb_*.jpg read directly (no video codec), 10 Hz;
  - camera: the VKITTI2 intrinsics of the scene (textgt intrinsic.txt, constant per scene), pitch 0 and camera height
    from the scene's own ground truth (median camera_space_Y of the object bottoms; VKITTI2 pose.txt), no self
    calibration, no camera profile, no horizon estimate;
  - speed: none (NaN), there is no speed overlay.
The camera height and pitch are written to meta.pkl so the evaluation can state them. They come from the dataset's
ground truth, i.e. this camera is better calibrated than the rural recordings' camera ever was.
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

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA = PROJECT / "datasets" / "vkitti2"
CHUNK = 400


def scene_camera(scene, variant):
    gt = DATA / "textgt" / scene / variant
    rows = [line.split() for line in (gt / "intrinsic.txt").read_text().splitlines()[1:] if line.strip()]
    fx, fy, cx, cy = (float(x) for x in next(r for r in rows if r[1] == "0")[2:6])
    pose = [line.split() for line in (gt / "pose.txt").read_text().splitlines()[1:] if line.strip()]
    ys = np.array([float(r[14]) for r in pose if r[1] == "0" and 2. < float(r[15]) < 40.])
    return dict(fx=fx, fy=fy, cx=cx, cy=cy, camera_height_m=float(np.median(ys)), n_height=int(len(ys)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--variant", default="clone")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--app", type=Path, default=PROJECT / "01_软件" / "rural_av_sim")
    parser.add_argument("--obstacles", action="append", default=[], metavar="KEY=VALUE",
                        help="override obstacles.<KEY> (dotted below obstacles), e.g. observed_vehicle_width=true")
    args = parser.parse_args()
    app = args.app.resolve()
    os.environ["RURALAV_RESOURCE_DIR"] = str(app)
    sys.path.insert(0, str(app))
    import cv2
    import torch
    from ruralav import config
    from ruralav.config import resolve_device
    from ruralav.geometry.calibration import build_camera
    from ruralav.perception.metric_depth import build_metric_depth
    from ruralav.perception.obstacles import ObstacleDetector
    from ruralav.perception.occlusion_support import mark_obstacles
    from ruralav.perception.wiper import WiperOcclusion
    torch.manual_seed(0)
    np.random.seed(0)
    frames = sorted((DATA / "data" / args.scene / args.variant / "frames" / "rgb" / "Camera_0").glob("rgb_*.jpg"))
    first = cv2.imread(str(frames[0]))
    H, W = first.shape[:2]
    intr = scene_camera(args.scene, args.variant)
    cfg = config.load_config()
    cfg["camera_profiles"] = []
    cfg["camera"]["use_selfcal"] = False
    cfg["camera"]["auto_horizon"] = False
    cfg["camera"]["focal_px"] = intr["fx"]
    cfg["obstacles"]["distance"]["reference_scale"] = 1.0
    cfg["obstacles"]["distance"]["camera_height_m"] = intr["camera_height_m"]
    import yaml
    for item in args.obstacles:
        key, value = item.split("=", 1)
        node = cfg["obstacles"]
        *parents, leaf = key.split(".")
        for name in parents:
            node = node[name]
        node[leaf] = yaml.safe_load(value)
    calib = dict(image_size=[W, H], verified=False, _path=f"vkitti2 {args.scene} intrinsic.txt",
                 intrinsics=dict(fx=intr["fx"], fy=intr["fy"], cx=intr["cx"], cy=intr["cy"]),
                 extrinsics=dict(camera_height_m=intr["camera_height_m"], pitch_deg=0., yaw_deg=0.))
    device = resolve_device(cfg)
    cam = build_camera(cfg, W, H, calib, None, None)
    detector = ObstacleDetector(cfg, device)
    wiper = WiperOcclusion(cfg, W, H)
    depth_model = build_metric_depth(cfg, device)
    raw = {}
    original = detector.weak.update

    def weak(detections):
        raw["rows"] = detections.copy()
        return original(detections)
    detector.weak.update = weak
    name = f"vkitti2_{args.scene}_{args.variant}"
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "meta.pkl").open("wb") as stream:
        pickle.dump(dict(cfg=cfg, camera=copy.deepcopy(cam), selfcal=None, calib=calib, width=W, height=H, video=name,
                         names=dict(detector.names), fps=10., vkitti=dict(scene=args.scene, variant=args.variant, **intr)),
                    stream)
    rows, first_frame = [], 0
    started = time.perf_counter()

    def flush():
        nonlocal rows
        if rows:
            tmp = out / f"chunk_{first_frame:06d}.tmp"
            with tmp.open("wb") as stream:
                pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(out / f"chunk_{first_frame:06d}.pkl")
        rows = []

    for index, path in enumerate(frames):
        pixels = cv2.imread(str(path))
        frame = int(path.stem.split("_")[1])
        t = frame / 10.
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
                a, c = max(0, int(x1)), min(W, int(np.ceil(x2)) + 1)
                b, d = max(0, int(y1)), min(H, int(np.ceil(y2)) + 1)
                if c > a and d > b:
                    patches[k] = (a, b, depth[b:d, a:c].astype(np.float16))
        if not rows:
            first_frame = frame
        rows.append(dict(frame=frame, t=float(t), speed=float("nan"), wiper=bool(w.active), pitch=float(cam.pitch),
                         obstacles=copy.deepcopy(obstacles), patches=patches,
                         raw=raw.get("rows", np.empty((0, 6), np.float32)).astype(np.float32)))
        raw.clear()
        if len(rows) >= CHUNK:
            flush()
    flush()
    print(f"DONE {name}: {len(frames)} frames, {time.perf_counter() - started:.0f} s; camera height "
          f"{intr['camera_height_m']:.3f} m from {intr['n_height']} objects; fx {intr['fx']}", flush=True)


if __name__ == "__main__":
    main()
