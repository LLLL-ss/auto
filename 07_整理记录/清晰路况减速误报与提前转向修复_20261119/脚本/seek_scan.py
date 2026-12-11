"""What does a frame show when playback started cold (after a jump) at different earlier frames?

  python seek_scan.py --cache cache_base --video 29415_1 --frame 2907 --first 2860 [--app tree\\cand]

For every start frame from --first to --frame the corridor stage and the steering stage are created new and fed
the cached inputs from the start frame on (as steer_replay.py --anchor --start does); printed is the suggestion at
--frame. The perception inputs are those of the continuous cached run, so this is the display stages' cold start
only, not a full re-run of the software after a jump.
"""
import argparse
import copy
import inspect
import math
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", required=True)
    a.add_argument("--frame", type=int, required=True)
    a.add_argument("--first", type=int, required=True)
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav import config
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    current = config.load_config(str(tree / "configs" / "default.yaml")) if tree != APP else None
    folder = next(p for p in sorted(args.cache.iterdir()) if p.is_dir() and p.name.endswith(args.video))
    with (folder / "meta.pkl").open("rb") as stream:
        meta = pickle.load(stream)
    cfg = copy.deepcopy(meta["cfg"])
    if current is not None:
        cfg["road_guidance"] = copy.deepcopy(current["road_guidance"])
        cfg["steering_wheel"] = copy.deepcopy(current["steering_wheel"])
    rows = []
    for chunk in sorted(folder.glob("chunk_*.pkl")):
        begin = int(chunk.stem.split("_")[1])
        if begin + 400 <= args.first or begin > args.frame:
            continue
        with chunk.open("rb") as stream:
            rows.extend(pickle.load(stream))
    rows = [f for f in rows if args.first <= f["frame"] <= args.frame]
    print("start | at frame %d: direction angle confidence corridor_m source" % args.frame)
    for start in range(args.first, args.frame + 1):
        cameras = copy.deepcopy(meta["cameras"])
        stage = VehicleAnchoredGuidance(cfg, cameras, meta["selfcal"], meta["vehicle"])
        takes_boxes = "boxes" in inspect.signature(stage.update).parameters
        steering = CorridorSteeringEstimator(cfg, folder.name, meta["vehicle"])
        steering.view_half_angle = math.atan(.5 * meta["width"] / cameras[0].fx)
        turn = g = None
        for f in rows:
            if f["frame"] < start or "guidance" not in f:
                continue
            for camera, (pitch, yaw, height_m) in zip(cameras, f["cams"]):
                camera.pitch, camera.yaw, camera.height_m = pitch, yaw, height_m
            mask = np.unpackbits(f["mask"])[:f["mask_shape"][0] * f["mask_shape"][1]].reshape(f["mask_shape"])
            g = (stage.update(copy.deepcopy(f["guidance"]), f["prediction"], f["t"], mask, f["speed"], boxes=f["boxes"])
                 if takes_boxes else stage.update(copy.deepcopy(f["guidance"]), f["prediction"], f["t"], mask, f["speed"]))
            if not f.get("steer_guidance_same", True) and g is not None and f.get("steer_evidence") is not None:
                g = replace(g, verge_evidence=f["steer_evidence"])
            turn = steering.update(f["prediction"], f["t"], g)
        if turn is None:
            continue
        length = getattr(g, "distance_m", None)
        shown = f"{turn.direction:9s} {turn.angle_deg:+7.2f} {turn.confidence:.2f}" if turn.valid else "none            -    -"
        print(f"{start:5d} | {shown} {length if length is None else round(float(length), 1)!s:>5s} {getattr(g, 'source', '')}")


if __name__ == "__main__":
    main()
