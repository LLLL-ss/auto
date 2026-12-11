"""Render cached frames with the old (red outline) and current (blue fill) display corridor.

Usage: python tools/render_anchor_replay.py --cache <dir> --video 云E29729_1 --frames 229,266 --out <png>
       [--around 3] [--cols 4] [--set key=value]
The stage is replayed from the start of the chunk before the first requested
frame so its temporal state matches a continuous run closely.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))


def main():
    import yaml
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.video import VideoSource
    from ruralav.types import RoadGuidanceOutput
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--before", type=Path, help="source tree of the previous version (red outline)")
    args = parser.parse_args()
    wanted = sorted({int(v) for v in args.frames.split(",") if v})
    folder = args.cache/args.video
    with (folder/"meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    cfg = meta["cfg"]
    current = yaml.safe_load((APP/"configs/default.yaml").read_text(encoding="utf-8"))
    cfg["road_guidance"]["vehicle_anchor"] = dict(current["road_guidance"].get("vehicle_anchor", {}))
    for item in args.set:
        key, value = item.split("=", 1)
        cfg["road_guidance"]["vehicle_anchor"][key] = yaml.safe_load(value)
    cameras = meta["cameras"]
    stage = VehicleAnchoredGuidance(cfg, cameras, meta["selfcal"], meta["vehicle"])
    before = None
    if args.before:
        import copy
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ruralav.planning.anchored_guidance_before", args.before/"ruralav/planning/anchored_guidance.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old_cfg = copy.deepcopy(cfg)
        old_cfg["road_guidance"]["vehicle_anchor"] = yaml.safe_load(
            (args.before/"configs/default.yaml").read_text(encoding="utf-8"))["road_guidance"].get("vehicle_anchor", {})
        before = module.VehicleAnchoredGuidance(old_cfg, cameras, meta["selfcal"], meta["vehicle"])
    chunks = sorted(folder.glob("chunk_*.pkl"))
    starts = [int(c.stem.split("_")[1]) for c in chunks]
    source = VideoSource(ROOT/"02_原始数据/行车录像"/(args.video+".mp4"))
    tiles = []
    loaded, frames = None, {}
    position = None
    for target in wanted:
        index = max(0, int(np.searchsorted(starts, target, side="right"))-1)
        first = max(0, index-1) if loaded is None or index > loaded+1 else None
        if loaded is None or index > loaded:
            begin = first if first is not None else loaded+1
            if first is not None:
                stage.reset()
                if before is not None:
                    before.reset()
                frames = {}
            for k in range(begin, index+1):
                with chunks[k].open("rb") as stream:
                    for f in pickle.load(stream):
                        frames[f["frame"]] = f
            loaded = index
            position = min(frames) if first is not None else position
        if target not in frames:
            continue
        for number in range(position, target+1):
            f = frames[number]
            for camera, (pitch, yaw, height_m) in zip(cameras, f["cams"]):
                camera.pitch, camera.yaw, camera.height_m = pitch, yaw, height_m
            mask = np.unpackbits(f["mask"])[:f["mask_shape"][0]*f["mask_shape"][1]].reshape(f["mask_shape"])
            g = stage.update(f["guidance"], f["prediction"], f["t"], mask, f["speed"], boxes=f.get("boxes"))
            old = before.update(f["guidance"], f["prediction"], f["t"], mask, f["speed"]) if before is not None else None
        position = target+1
        frames = {k: v for k, v in frames.items() if k >= position}
        source.seek(target)
        number, image = source.read()
        assert number == target, (number, target)
        H, W = image.shape[:2]
        road = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        image[road] = (.75*image[road]+.25*np.array([60, 200, 60])).astype(np.uint8)
        if g.valid and g.polygon_px is not None:
            polygon = np.rint(np.asarray(g.polygon_px)).astype(np.int32)
            layer = image.copy()
            colour = (0, 160, 255) if g.pavement_unverified else (235, 150, 40)
            cv2.fillPoly(layer, [polygon], colour)
            image = cv2.addWeighted(layer, .45, image, .55, 0)
            cv2.polylines(image, [polygon], True, (120, 40, 0), 2, cv2.LINE_AA)
        if old is None:
            old = RoadGuidanceOutput(valid=False)
        if old.valid and old.polygon_px is not None:
            cv2.polylines(image, [np.rint(np.asarray(old.polygon_px)).astype(np.int32)], True, (40, 40, 255), 2, cv2.LINE_AA)
        for x1, y1, x2, y2 in f.get("boxes", []):
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 1)
        p = f["prediction"]
        text = (f"{target} v{f['speed']:.1f} yaw{getattr(p, 'yaw_rate_deg_s', float('nan')):.1f} "
                f"{(g.source[:7] if g.valid else 'NONE')}{' UNVER' if g.valid and g.pavement_unverified else ''} "
                f"L{g.distance_m:.0f} old:{'Y' if old.valid else '-'}")
        cv2.rectangle(image, (0, H-44), (W, H), (0, 0, 0), -1)
        cv2.putText(image, text, (10, H-12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(image, (W//2, H//2), interpolation=cv2.INTER_AREA))
    source.close()
    if not tiles:
        print("no frames")
        return
    cols = min(args.cols, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(args.out))
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
