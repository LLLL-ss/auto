"""Replay the vehicle-anchored corridor and the steering suggestion of a source tree on the cached inputs.

  python steer_replay.py --cache cache_base --out steer_base.pkl [--app tree\\cand] [--video 29415_1] [--anchor]
                         [--set key=value ...] [--steer key=value ...] [--limit N]

Without --anchor the steering stage receives the cached anchored corridor (with the tree that made the cache the
result must equal the cached suggestion: printed as 'same as cache'). With --anchor the anchored corridor is
recomputed first by the tree under test.
Output: one record per frame (suggestion, corridor target, corridor lateral offsets, measured yaw and speed).
"""
from __future__ import annotations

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

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
XS = np.array([8., 12., 16., 20., 24.])


def lateral(points):
    if points is None or len(points) < 2:
        return np.full(len(XS), np.nan, np.float32)
    p = np.asarray(points, float)
    order = np.argsort(p[:, 0])
    x, y = p[order, 0], p[order, 1]
    out = np.interp(XS, x, y)
    out[(XS < x[0] - 1e-6) | (XS > x[-1] + 1e-6)] = np.nan
    return out.astype(np.float32)


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def parse(items):
    import yaml
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = yaml.safe_load(value)
    return out


def put(node, key, value):
    *path, last = key.split(".")
    for part in path:
        node = node.setdefault(part, {})
    node[last] = value


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default=None)
    a.add_argument("--anchor", action="store_true")
    a.add_argument("--set", nargs="*", default=[], help="road_guidance.vehicle_anchor overrides")
    a.add_argument("--steer", nargs="*", default=[], help="steering_wheel.corridor_control overrides")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--start", type=int, default=0, help="begin cold at this frame (as after a seek)")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav import config
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    current = config.load_config(str(tree / "configs" / "default.yaml")) if tree != APP else None
    result = {}
    started = time.perf_counter()
    for folder in sorted(p for p in args.cache.iterdir() if p.is_dir()):
        name = folder.name[2:] if folder.name.startswith("云E") else folder.name
        if args.video and name != args.video:
            continue
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        cfg = copy.deepcopy(meta["cfg"])
        if current is not None:
            cfg["road_guidance"] = copy.deepcopy(current["road_guidance"])
            cfg["steering_wheel"] = copy.deepcopy(current["steering_wheel"])
        for key, value in parse(args.set).items():
            put(cfg["road_guidance"].setdefault("vehicle_anchor", {}), key, value)
        for key, value in parse(args.steer).items():
            put(cfg["steering_wheel"].setdefault("corridor_control", {}), key, value)
        cameras = meta["cameras"]
        stage = VehicleAnchoredGuidance(cfg, cameras, meta["selfcal"], meta["vehicle"])
        takes_boxes = "boxes" in inspect.signature(stage.update).parameters
        steering = CorridorSteeringEstimator(cfg, folder.name, meta["vehicle"])
        steering.view_half_angle = math.atan(.5 * meta["width"] / cameras[0].fx)
        records, same, compared, previous = [], 0, 0, None
        chunks = sorted(folder.glob("chunk_*.pkl"))
        if args.limit:
            chunks = chunks[:args.limit]
        for chunk in chunks:
            with chunk.open("rb") as stream:
                rows = pickle.load(stream)
            for f in rows:
                if f["frame"] < args.start:
                    continue
                if previous is not None and f["frame"] != previous + 1:
                    stage.reset()
                    steering.reset()
                previous = f["frame"]
                if "guidance" not in f:
                    continue
                for camera, (pitch, yaw, height_m) in zip(cameras, f["cams"]):
                    camera.pitch, camera.yaw, camera.height_m = pitch, yaw, height_m
                prediction = f["prediction"]
                if args.anchor:
                    mask = np.unpackbits(f["mask"])[:f["mask_shape"][0] * f["mask_shape"][1]].reshape(f["mask_shape"])
                    g = (stage.update(copy.deepcopy(f["guidance"]), prediction, f["t"], mask, f["speed"], boxes=f["boxes"])
                         if takes_boxes else stage.update(copy.deepcopy(f["guidance"]), prediction, f["t"], mask, f["speed"]))
                else:
                    g = f["old"]
                if not f.get("steer_guidance_same", True) and g is not None and f.get("steer_evidence") is not None:
                    # The pipeline replaced the evidence between the two stages (primary check / lost road note).
                    g = replace(g, verge_evidence=f["steer_evidence"])
                turn = steering.update(prediction, f["t"], g)
                cached = f["turn"]
                if not args.anchor:
                    compared += 1
                    same += int(bool(turn.valid) == cached["valid"] and (not turn.valid or (
                        abs(turn.angle_deg - (cached["angle"] or 0.)) < 1e-9 and turn.direction == cached["direction"]
                        and abs(turn.confidence - (cached["confidence"] or 0.)) < 1e-9)))
                source = f["guidance"]
                records.append(dict(
                    frame=f["frame"], t=f["t"], speed=f["speed"], yaw=f["motion_yaw"] if f["motion_valid"] else None,
                    wiper=f["wiper"], road_status=f["road_status"], road_conf=f["road_conf"],
                    valid=bool(turn.valid), angle=number(turn.angle_deg), raw=number(turn.raw_angle_deg),
                    direction=turn.direction, status=turn.status, confidence=number(turn.confidence),
                    confidence_reason=turn.confidence_reason, corridor_source=turn.corridor_source, frame_score=number(getattr(turn, "evidence_score", None)),
                    weight=number(turn.road_preview_weight), target=(number(turn.corridor_target_x_m), number(turn.corridor_target_y_m)),
                    note=turn.note if not turn.valid else "",
                    g_valid=bool(g is not None and g.valid), g_source=getattr(g, "source", ""),
                    g_conf=number(getattr(g, "confidence", None)), g_partial=bool(getattr(g, "partially_visible", False)),
                    g_length=number(getattr(g, "distance_m", None)),
                    g_y=lateral(g.center_ground) if g is not None and g.valid else lateral(None),
                    s_valid=bool(source is not None and source.valid), s_source=getattr(source, "source", ""),
                    s_y=lateral(source.center_ground) if source is not None and source.valid else lateral(None),
                    s_target=(number(getattr(source, "target_x_m", None)), number(getattr(source, "target_y_m", None))),
                    evidence=None if g is None or getattr(g, "verge_evidence", None) is None else True))
        result[name] = records
        line = f"{name}: {len(records)} frames"
        if not args.anchor:
            line += f", same as cache {same}/{compared}"
        print(line, f"({time.perf_counter() - started:.0f} s)", flush=True)
    with args.out.open("wb") as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
