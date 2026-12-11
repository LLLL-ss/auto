"""Per-frame steering suggestion of the four recordings, replayed on the cached inputs of a continuous run.

  python replay_targets.py --out targets.pkl [--app <source tree>] [--video 29415_1]

The cache (D:\\codex_paper\\output\\clear-road-20261119\\cache_base) holds, for every frame of the four recordings,
what the steering stage received in a continuous run of the software: the road guidance, the motion prediction and
the single-verge evidence. The steering suggestion of the given source tree is replayed on it exactly as the
diag_replay.py of 转向置信度提示修复_v0.32.1_20261202 does (same configuration, same reset on gaps, same relabelling
of primary_lost from the advice replay fsm_cand.pkl).

Saved per frame, for simulate_output.py: what vehicle.mapping.target_from_result reads from a frame result (the
suggestion's valid, angle_deg, measurement_kind, steering_ratio and the speed reading raw_speed_mps), the advice of the
advice replay (None where it has no entry), and for the reference "steering the recorded car really used" the
measured yaw rate and the speed (steer_stats.py of v0.32.1).

The steering stage does not feed back into perception, and the vehicle output reads its result without changing it,
so one replay serves the command state machines of both source trees.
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

APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
CACHE = Path(r"D:\codex_paper\output\clear-road-20261119\cache_base")
FSM = Path(r"D:\codex_paper\output\clear-road-20261119\final\fsm_cand.pkl")


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cache", type=Path, default=CACHE)
    a.add_argument("--fsm", type=Path, default=FSM)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default=None)
    args = a.parse_args()
    tree = args.app.resolve()
    sys.path.insert(0, str(tree))
    import ruralav
    from ruralav import config
    from ruralav.planning import corridor_steering
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    print(f"ruralav {ruralav.__version__}; steering module: {corridor_steering.__file__}", flush=True)
    current = config.load_config(str(tree / "configs" / "default.yaml"))
    with args.fsm.open("rb") as stream:
        fsm = pickle.load(stream)
    advice = {name: dict(zip(v["frames"], (state for state, _ in v["result"]))) for name, v in fsm.items()}
    result, started = {}, time.perf_counter()
    for folder in sorted(p for p in args.cache.iterdir() if p.is_dir()):
        name = folder.name[2:] if folder.name.startswith("云E") else folder.name
        if args.video and name != args.video:
            continue
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        cfg = copy.deepcopy(meta["cfg"])
        cfg["road_guidance"] = copy.deepcopy(current["road_guidance"])
        cfg["steering_wheel"] = copy.deepcopy(current["steering_wheel"])
        steering = CorridorSteeringEstimator(cfg, folder.name, meta["vehicle"])
        steering.view_half_angle = math.atan(.5 * meta["width"] / meta["cameras"][0].fx)
        states = advice.get(name, {})
        records, previous, relabelled, skipped, resets = [], None, 0, 0, 0
        for chunk in sorted(folder.glob("chunk_*.pkl")):
            with chunk.open("rb") as stream:
                rows = pickle.load(stream)
            for f in rows:
                if previous is not None and f["frame"] != previous + 1:
                    steering.reset()
                    resets += 1
                previous = f["frame"]
                if "guidance" not in f:
                    skipped += 1
                    continue
                p, g = f["prediction"], f["old"]
                if not f.get("steer_guidance_same", True) and g is not None and f.get("steer_evidence") is not None:
                    g = replace(g, verge_evidence=f["steer_evidence"])
                evidence = getattr(g, "verge_evidence", None)
                if evidence is not None:
                    now = bool(states[f["frame"]] == "LOST") if f["frame"] in states else bool(evidence.primary_lost)
                    if now != bool(evidence.primary_lost):
                        relabelled += 1
                        g = replace(g, verge_evidence=replace(evidence, primary_lost=now))
                turn = steering.update(p, f["t"], g)
                records.append(dict(
                    frame=f["frame"], t=f["t"], valid=bool(turn.valid), angle_deg=number(turn.angle_deg),
                    kind=turn.measurement_kind, ratio=number(turn.steering_ratio),
                    raw_speed_mps=number(getattr(p, "raw_speed_mps", None)), advice=states.get(f["frame"]),
                    yaw=f["motion_yaw"] if f["motion_valid"] else None, speed=number(f["speed"])))
        result[name] = dict(fps=float(meta.get("fps", 16.)), records=records)
        valid = sum(r["valid"] for r in records)
        print(f"{name}: {len(records)} frames ({skipped} without steering-stage input, {resets} resets), "
              f"{valid} with a suggestion; primary_lost relabelled {relabelled} "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    with args.out.open("wb") as stream:
        pickle.dump(dict(version=ruralav.__version__, videos=result), stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
