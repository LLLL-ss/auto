"""Replay the steering suggestion of a source tree on the cached per-frame inputs of the four recordings.

  python diag_replay.py --out base.pkl [--app tree\\base] [--video 29415_1] [--steer key=value ...] [--fsm fsm.pkl]

The cache (D:\\codex_paper\\output\\clear-road-20261119\\cache_base) holds, for every frame, what the steering stage
received in a continuous run of the software: the vehicle-anchored road guidance, the motion prediction and the
single-verge evidence. Record keys are those of the earlier steer_replay.py (so steer_stats.py, steer_eval.py,
banner_by_turn.py ... read the output), plus what the confidence is built from:

  frame_score   evidence score of this frame (VehicleTurn.evidence_score)
  road_score    road evidence of this frame (v0.32.1: VehicleTurn.road_evidence_score; before: the evidence score)
  support       support of the displayed angle by the measured turn (v0.32.1; None: none in this frame / older code)
  road_raw      steering angle of this frame's road target, before the measured turn is blended in
  m_angle       steering angle of the measured turn handed to the blend (None: no current motion observation)
  share         share of the road geometry in the corridor-line target (1 = road only)
  weight        road weight left by the bend fusion (VehicleTurn.road_preview_weight)
  p_*           motion prediction: valid, source, observation status, wiper guard, confidence, yaw rate and its std
  g_*           road guidance: source, confidence, partially visible, pavement unverified, age, near connector

--fsm: advice replay of the current code (fsm_replay.py --save). The cache was made by v0.27.1, whose advice was
LOST far more often; the evidence flag primary_lost is taken from the given replay instead of the cached advice.
"""
from __future__ import annotations

import argparse
import copy
import math
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
CACHE = Path(r"D:\codex_paper\output\clear-road-20261119\cache_base")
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
    return {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in items)}


def put(node, key, value):
    *path, last = key.split(".")
    for part in path:
        node = node.setdefault(part, {})
    node[last] = value


def instrument(steering, seen):
    """Record what the blend received in this frame without changing it."""
    line, fuse = steering._line, steering._fuse

    def traced_line(raw, distance, source, measured):
        out = line(raw, distance, source, measured)
        seen.update(road_raw=raw, m_angle=None if measured is None else measured[0], share=out[1])
        return out

    def traced_fuse(raw, lookahead, source, measured):
        out = fuse(raw, lookahead, source, measured)
        seen.update(fuse_weight=out[1])
        return out

    steering._line, steering._fuse = traced_line, traced_fuse


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cache", type=Path, default=CACHE)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default=None)
    a.add_argument("--steer", nargs="*", default=[], help="steering_wheel.corridor_control overrides")
    a.add_argument("--fsm", type=Path, default=None)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--start", type=int, default=0, help="begin cold at this frame (as after a seek)")
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    from ruralav import config
    from ruralav.planning import corridor_steering
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    print("steering module:", corridor_steering.__file__, flush=True)
    current = config.load_config(str(tree / "configs" / "default.yaml"))
    lost = None
    if args.fsm:
        with args.fsm.open("rb") as stream:
            lost = {name: {frame: state == "LOST" for frame, (state, _) in zip(v["frames"], v["result"])}
                    for name, v in pickle.load(stream).items()}
    result = {}
    started = time.perf_counter()
    for folder in sorted(p for p in args.cache.iterdir() if p.is_dir()):
        name = folder.name[2:] if folder.name.startswith("云E") else folder.name
        if args.video and name != args.video:
            continue
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        cfg = copy.deepcopy(meta["cfg"])
        cfg["road_guidance"] = copy.deepcopy(current["road_guidance"])
        cfg["steering_wheel"] = copy.deepcopy(current["steering_wheel"])
        for key, value in parse(args.steer).items():
            put(cfg["steering_wheel"].setdefault("corridor_control", {}), key, value)
        cameras = meta["cameras"]
        steering = CorridorSteeringEstimator(cfg, folder.name, meta["vehicle"])
        steering.view_half_angle = math.atan(.5 * meta["width"] / cameras[0].fx)
        seen = {}
        instrument(steering, seen)
        records, previous, relabelled = [], None, 0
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
                    steering.reset()
                previous = f["frame"]
                if "guidance" not in f:
                    continue
                p, g = f["prediction"], f["old"]
                if not f.get("steer_guidance_same", True) and g is not None and f.get("steer_evidence") is not None:
                    # The pipeline replaced the evidence between the two stages (primary check / lost road note).
                    g = replace(g, verge_evidence=f["steer_evidence"])
                evidence = getattr(g, "verge_evidence", None)
                if lost is not None and evidence is not None:
                    now = bool(lost[name].get(f["frame"], evidence.primary_lost))
                    if now != bool(evidence.primary_lost):
                        relabelled += 1
                        g = replace(g, verge_evidence=replace(evidence, primary_lost=now))
                seen.clear()
                turn = steering.update(p, f["t"], g)
                source = f["guidance"]
                records.append(dict(
                    frame=f["frame"], t=f["t"], speed=f["speed"], yaw=f["motion_yaw"] if f["motion_valid"] else None,
                    wiper=f["wiper"], road_status=f["road_status"], road_conf=f["road_conf"],
                    valid=bool(turn.valid), angle=number(turn.angle_deg), raw=number(turn.raw_angle_deg),
                    direction=turn.direction, status=turn.status, confidence=number(turn.confidence),
                    confidence_reason=turn.confidence_reason, corridor_source=turn.corridor_source,
                    frame_score=number(getattr(turn, "evidence_score", None)),
                    weight=number(turn.road_preview_weight),
                    target=(number(turn.corridor_target_x_m), number(turn.corridor_target_y_m)),
                    note=turn.note,
                    road_raw=number(seen.get("road_raw")), m_angle=number(seen.get("m_angle")),
                    share=number(seen.get("share")),
                    road_score=number(getattr(turn, "road_evidence_score", getattr(turn, "evidence_score", None))),
                    support=number(getattr(turn, "motion_support_score", None)),
                    p_valid=bool(p is not None and p.valid), p_source=getattr(p, "source", ""),
                    p_status=getattr(p, "motion_observation_status", ""), p_guard=bool(getattr(p, "wiper_guard_active", False)),
                    p_conf=number(getattr(p, "confidence", None)), p_yaw=number(getattr(p, "yaw_rate_deg_s", None)),
                    p_std=number(getattr(p, "yaw_rate_std_deg_s", None)), p_speed=number(getattr(p, "speed_mps", None)),
                    p_speed_source=getattr(p, "speed_source", ""), p_age=number(getattr(p, "motion_observation_age_s", None)),
                    g_valid=bool(g is not None and g.valid), g_source=getattr(g, "source", ""),
                    g_conf=number(getattr(g, "confidence", None)), g_partial=bool(getattr(g, "partially_visible", False)),
                    g_unverified=bool(getattr(g, "pavement_unverified", False)),
                    g_age=number(getattr(g, "observation_age_s", None)), g_near=bool(getattr(g, "near_connected", False)),
                    g_length=number(getattr(g, "distance_m", None)),
                    g_y=lateral(g.center_ground) if g is not None and g.valid else lateral(None),
                    s_valid=bool(source is not None and source.valid), s_source=getattr(source, "source", ""),
                    s_y=lateral(source.center_ground) if source is not None and source.valid else lateral(None),
                    s_target=(number(getattr(source, "target_x_m", None)), number(getattr(source, "target_y_m", None))),
                    evidence=None if evidence is None else True))
        result[name] = records
        valid = sum(r["valid"] for r in records)
        low = sum(r["valid"] and (r["confidence"] or 0.) < .5 for r in records)
        print(f"{name}: {len(records)} frames, {valid} with a suggestion, confidence below 0.5 on {low} "
              f"({100. * low / max(1, valid):.1f}%); primary_lost relabelled {relabelled} "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    with args.out.open("wb") as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
