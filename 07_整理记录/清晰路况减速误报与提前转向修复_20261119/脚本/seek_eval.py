"""Turn indication right after a jump (cold start of the corridor and steering stages), over many jump targets.

  python seek_eval.py --cache cache_base --app tree\\base --steer final\\steer_base.pkl [--list 10]

Jump targets: 8 per cached chunk of 400 frames (every 48 frames). As in the software, processing starts 8 frames
before the target; looked at are the target frame and the 16 frames after it (1 s).
  false turn  a turn of 6 deg or more is shown in a frame where the vehicle drives straight
              (driven steering angle below 2.5 deg, from the measured yaw rate and speed in --steer)
  missed      the vehicle turns 10 deg or more during the whole second, 1 s after the jump the suggestion is
              still below 3 deg or absent
  none@0      no suggestion in the target frame itself
The perception inputs are those of the continuous cached run: this is the cold start of the two display stages,
not a full re-run of the software after a jump. No ground truth: the reference is the driven path.
"""
import argparse
import copy
import inspect
import math
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from steer_stats import series

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
LEAD, AFTER, EVERY = 8, 16, 48


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--steer", type=Path, required=True, help="continuous replay (for the driven angle)")
    a.add_argument("--video", default=None)
    a.add_argument("--limit", type=int, default=0, help="chunks per video")
    a.add_argument("--list", type=int, default=0, help="print this many false-turn targets per video")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav import config
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    current = config.load_config(str(tree / "configs" / "default.yaml")) if tree != APP else None
    with args.steer.open("rb") as stream:
        continuous = pickle.load(stream)
    total = np.zeros(4, int)
    started = time.perf_counter()
    print(f"{'video':8s} targets  false turn      missed   none@0")
    for folder in sorted(p for p in args.cache.iterdir() if p.is_dir()):
        name = folder.name[2:] if folder.name.startswith("云E") else folder.name
        if (args.video and name != args.video) or name not in continuous:
            continue
        records = continuous[name]
        ref = dict(zip((r["frame"] for r in records), series(records)["ref"]))
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        cfg = copy.deepcopy(meta["cfg"])
        if current is not None:
            cfg["road_guidance"] = copy.deepcopy(current["road_guidance"])
            cfg["steering_wheel"] = copy.deepcopy(current["steering_wheel"])
        counts, examples = np.zeros(4, int), []
        chunks = sorted(folder.glob("chunk_*.pkl"))
        if args.limit:
            chunks = chunks[:args.limit]
        for chunk in chunks:
            with chunk.open("rb") as stream:
                rows = {f["frame"]: f for f in pickle.load(stream)}
            if not rows:
                continue
            first = min(rows)
            for target in range(first + LEAD, first + 400 - AFTER, EVERY):
                window = [rows.get(k) for k in range(target - LEAD, target + AFTER + 1)]
                if any(f is None or "guidance" not in f for f in window):
                    continue
                cameras = copy.deepcopy(meta["cameras"])
                stage = VehicleAnchoredGuidance(cfg, cameras, meta["selfcal"], meta["vehicle"])
                takes_boxes = "boxes" in inspect.signature(stage.update).parameters
                steering = CorridorSteeringEstimator(cfg, folder.name, meta["vehicle"])
                steering.view_half_angle = math.atan(.5 * meta["width"] / cameras[0].fx)
                shown = []
                for f in window:
                    for camera, (pitch, yaw, height_m) in zip(cameras, f["cams"]):
                        camera.pitch, camera.yaw, camera.height_m = pitch, yaw, height_m
                    mask = np.unpackbits(f["mask"])[:f["mask_shape"][0] * f["mask_shape"][1]].reshape(f["mask_shape"])
                    g = (stage.update(copy.deepcopy(f["guidance"]), f["prediction"], f["t"], mask, f["speed"], boxes=f["boxes"])
                         if takes_boxes else stage.update(copy.deepcopy(f["guidance"]), f["prediction"], f["t"], mask, f["speed"]))
                    if not f.get("steer_guidance_same", True) and g is not None and f.get("steer_evidence") is not None:
                        g = replace(g, verge_evidence=f["steer_evidence"])
                    turn = steering.update(f["prediction"], f["t"], g)
                    if f["frame"] >= target:
                        angle = float(turn.angle_deg) if turn.valid and turn.direction in ("left", "right") else (
                            0. if turn.valid else math.nan)
                        shown.append((f["frame"], angle, ref.get(f["frame"], math.nan)))
                counts[0] += 1
                false = [(frame, angle, driven) for frame, angle, driven in shown
                         if math.isfinite(angle) and abs(angle) >= 6. and math.isfinite(driven) and abs(driven) < 2.5]
                if false:
                    counts[1] += 1
                    examples.append((target, false[0]))
                driven = np.array([d for _, _, d in shown])
                last = shown[-1][1]
                if np.isfinite(driven).all() and np.abs(driven).min() >= 10. and (not math.isfinite(last) or abs(last) < 3.):
                    counts[2] += 1
                if not math.isfinite(shown[0][1]):
                    counts[3] += 1
        total += counts
        n = max(int(counts[0]), 1)
        print(f"{name:8s} {counts[0]:7d}  {counts[1]:4d} ({100. * counts[1] / n:4.1f}%)  {counts[2]:4d} ({100. * counts[2] / n:4.1f}%)  "
              f"{counts[3]:4d} ({100. * counts[3] / n:4.1f}%)   ({time.perf_counter() - started:.0f} s)", flush=True)
        for target, (frame, angle, driven) in examples[:args.list]:
            print(f"      jump to {target}: frame {frame} shows {angle:+.1f} deg, driven {driven:+.1f} deg")
    n = max(int(total[0]), 1)
    print(f"{'ALL':8s} {total[0]:7d}  {total[1]:4d} ({100. * total[1] / n:4.1f}%)  {total[2]:4d} ({100. * total[2] / n:4.1f}%)  "
          f"{total[3]:4d} ({100. * total[3] / n:4.1f}%)")


if __name__ == "__main__":
    main()
