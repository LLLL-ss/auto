"""Reduce cache_all.py chunks to the small per-frame records the analyses need (no masks, no deep objects).

  python slim.py --cache cache_base            # converts every chunk that has no slim file yet
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def line(points, limit=24):
    if points is None:
        return None
    p = np.asarray(points, np.float32)
    if p.ndim != 2 or len(p) < 2:
        return None
    if len(p) > limit:
        p = p[np.unique(np.linspace(0, len(p) - 1, limit).round().astype(int))]
    return p


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def guidance_summary(g):
    if g is None:
        return None
    return dict(valid=bool(g.valid), source=str(g.source), confidence=number(g.confidence), reason=str(g.reason),
                centre=line(getattr(g, "center_ground", None)) if g.valid else None,
                target=(number(g.target_x_m), number(g.target_y_m)), length=number(g.distance_m),
                unverified=bool(getattr(g, "pavement_unverified", False)), partial=bool(getattr(g, "partially_visible", False)),
                age=number(getattr(g, "observation_age_s", None)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--budget", type=float, default=1e9, help="stop after this many seconds")
    args = a.parse_args()
    sys.path.insert(0, str(APP))
    started = time.perf_counter()
    done = 0
    for folder in sorted(p for p in args.cache.iterdir() if p.is_dir()):
        out = Path(str(args.cache) + "_slim") / folder.name
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "meta.pkl").exists() and (folder / "meta.pkl").exists():
            (out / "meta.pkl").write_bytes((folder / "meta.pkl").read_bytes())
        for chunk in sorted(folder.glob("chunk_*.pkl")):
            target = out / chunk.name
            if target.exists():
                continue
            if time.perf_counter() - started > args.budget:
                print("budget reached", done, flush=True)
                return
            with chunk.open("rb") as stream:
                rows = pickle.load(stream)
            slim = []
            for row in rows:
                fsm = row.get("fsm") or {}
                slim.append(dict(
                    frame=row["frame"], t=row.get("t", fsm.get("t")), speed=row.get("speed", fsm.get("speed")),
                    yaw=row["motion_yaw"], yaw_valid=row["motion_valid"], wiper=row["wiper"],
                    road=row["road"], adv=row["adv"], turn=row["turn"], fsm=row.get("fsm"),
                    stages=row.get("stages"), source=guidance_summary(row.get("guidance")),
                    anchored=guidance_summary(row.get("old")), same=row.get("steer_guidance_same"),
                    timing=row["timing"]))
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(slim, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(target)
            done += 1
    print("slim done", done, f"{time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
