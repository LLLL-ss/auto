"""Render cached obstacle observations with displayed ranges at given frames (contact sheet).

White box: tracked obstacle with its displayed range (current ranger code);
grey box: tracked but no range; yellow thin box: raw detector box that is not a
tracked obstacle (score shown). With ``--before`` a second source tree is run
on the same cache and its range is printed after a slash.

Usage: python tools/render_ranging_replay.py --cache <dir> --video 云E29729_1 --frames 745,760 --out <jpg>
       [--before <source tree>] [--cols 4] [--set key=value]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
sys.path.insert(0, str(APP))


def _iou(a, b):
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(hi-lo, 0.)))
    return inter/max(float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter), 1e-6)


def _ranger(tree, cfg, meta, overrides=None):
    import yaml
    spec = importlib.util.spec_from_file_location(f"ranging_{abs(hash(str(tree)))}", Path(tree)/"ruralav/perception/ranging.py",
                                                  submodule_search_locations=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "ruralav.perception"
    sys.modules[spec.name] = module          # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    cfg = copy.deepcopy(cfg)
    cfg["obstacles"]["distance"] = yaml.safe_load((Path(tree)/"configs/default.yaml").read_text(encoding="utf-8"))["obstacles"]["distance"]
    cfg["obstacles"]["distance"].update(overrides or {})
    return module.ObstacleRanger(cfg, copy.deepcopy(meta["camera"]), meta["calib"], meta["selfcal"])


def main():
    import yaml
    from ruralav.video import VideoSource
    from ruralav.perception.obstacles import provisional_obstacles
    instant = yaml.safe_load((APP/"configs/default.yaml").read_text(encoding="utf-8"))["obstacles"].get("instant_near", {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in args.set)}
    wanted = sorted({int(v) for v in args.frames.split(",") if v})
    folder = args.cache/args.video
    with (folder/"meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    W, H = meta["width"], meta["height"]
    rangers = [_ranger(APP, meta["cfg"], meta, overrides)]
    if args.before:
        rangers.append(_ranger(args.before, meta["cfg"], meta))
    chunks = sorted(folder.glob("chunk_*.pkl"))
    starts = [int(c.stem.split("_")[1]) for c in chunks]
    source = VideoSource(ROOT/"02_原始数据/行车录像"/(args.video+".mp4"))
    depth = np.full((H, W), np.nan, np.float32)
    tiles, loaded, frames, position = [], None, {}, None
    for target in wanted:
        index = max(0, int(np.searchsorted(starts, target, side="right"))-1)
        if loaded is None or index > loaded:
            fresh = loaded is None or index > loaded+1
            begin = max(0, index-1) if fresh else loaded+1
            if fresh:
                frames = {}
                for r in rangers:
                    r.reset()
            for k in range(begin, index+1):
                with chunks[k].open("rb") as stream:
                    for f in pickle.load(stream):
                        frames[f["frame"]] = f
            loaded = index
            if fresh:
                position = min(frames)
        if target not in frames:
            continue
        outputs = None
        for number in range(position, target+1):
            f = frames[number]
            outputs = []
            for index_r, r in enumerate(rangers):
                r.cam.pitch = f["pitch"]
                obstacles = copy.deepcopy(f["obstacles"])
                if index_r == 0:      # current tree: confident near detections are shown at once
                    obstacles += provisional_obstacles(f["raw"], meta["names"], obstacles, W, H, instant)
                used = []
                for k, (a, b, patch) in f["patches"].items():
                    depth[b:b+patch.shape[0], a:a+patch.shape[1]] = patch
                    used.append((a, b, patch.shape))
                if "speed_mps" in r.update.__code__.co_varnames:
                    r.update(obstacles, f["t"], depth if used else None, speed_mps=f["speed"])
                else:
                    r.update(obstacles, f["t"], depth if used else None)
                for a, b, shape in used:
                    depth[b:b+shape[0], a:a+shape[1]] = np.nan
                outputs.append(obstacles)
        position = target+1
        frames = {k: v for k, v in frames.items() if k >= position}
        source.seek(target)
        number, image = source.read()
        assert number == target, (number, target)
        tracked = [np.array(ob.box) for ob in outputs[0]]
        for row in f["raw"]:
            if row[4] >= .15 and not any(_iou(row[:4], b) >= .3 for b in tracked):
                x1, y1, x2, y2 = (int(v) for v in row[:4])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 1)
                cv2.putText(image, f"{meta['names'][int(row[5])][:4]} {row[4]:.2f}", (x1, max(12, y1-3)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1, cv2.LINE_AA)
        before = {ob.track_id: ob for ob in outputs[1]} if len(outputs) > 1 else {}
        for ob in outputs[0]:
            x1, y1, x2, y2 = (int(v) for v in ob.box)
            colour = (255, 255, 255) if ob.distance_valid else (150, 150, 150)
            if ob.detection_source != "detector":
                colour = (255, 160, 60)
            elif ob.track_id is None:
                colour = (120, 255, 120)       # shown at once, not yet numbered by the tracker
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            text = f"#{ob.track_id} {ob.cls[:3]} " + (f"{ob.distance_m:.1f}" if ob.distance_valid else "--")
            if before:
                old = before.get(ob.track_id)
                text += "/" + (f"{old.distance_m:.1f}" if old is not None and old.distance_valid else "--")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
            ty = y1-6 if y1 > 24 else y2+th+6
            cv2.rectangle(image, (x1, ty-th-4), (x1+tw+4, ty+4), (0, 0, 0), -1)
            cv2.putText(image, text, (x1+2, ty), cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, H-40), (W, H), (0, 0, 0), -1)
        cv2.putText(image, f"{args.video[-7:]} f{target} t{f['t']:.1f}s v{f['speed']*3.6:.0f}km/h"
                    + (" new/old" if before else ""), (10, H-11), cv2.FONT_HERSHEY_SIMPLEX, 1., (255, 255, 255), 2, cv2.LINE_AA)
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
