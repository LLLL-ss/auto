"""Replay the advice state machine of a source tree on the cached inputs of every frame.

  python fsm_replay.py --cache cache_base_slim [--app tree\\cand] [--video 29415_1] [--save out.pkl] [--list N]
                       [--set key=value ...]

With the tree that made the cache the replay must reproduce the cached advice exactly (printed as 'same as cache').
--list N: the N longest episodes of 'slow because of the road' and of 'road evidence insufficient' per video.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def runs(flags):
    flags = np.asarray(flags, bool)
    edge = np.diff(np.r_[0, flags.astype(np.int8), 0])
    start, stop = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    return list(zip(start.tolist(), (stop - start).tolist()))


def pct(part, whole):
    return f"{100. * part / max(whole, 1):5.1f}%"


def load(cache: Path, video=None):
    out = {}
    for folder in sorted(p for p in cache.iterdir() if p.is_dir()):
        name = folder.name[2:] if folder.name.startswith("云E") else folder.name
        if video and name != video:
            continue
        rows = []
        for chunk in sorted(folder.glob("chunk_*.pkl")):
            with chunk.open("rb") as stream:
                rows.extend(pickle.load(stream))
        rows.sort(key=lambda r: r["frame"])
        with (folder / "meta.pkl").open("rb") as stream:
            meta = pickle.load(stream)
        if rows:
            out[name] = (rows, meta)
    return out


def verified(row):
    """The corridor handed to the advice was checked on this frame's pavement (as pipeline.py passes it)."""
    g = row.get("anchored")
    return bool(g and g["valid"] and not g["unverified"] and not (g["age"] or 0.) > 0.)


def confirm_blocked(obstacles, t, seen, confirm, window):
    """The cached obstacles with "blocked" turned into "pending" while the track's observations span < confirm."""
    out = []
    for ob in obstacles:
        if getattr(ob, "clear_kind", ""):
            history = seen.setdefault(ob.track_id, [])
            if history and not 0 <= t - history[-1] <= window:
                history.clear()
            history.append(t)
            while t - history[0] > window:
                history.pop(0)
            if ob.clear_kind == "blocked" and t - history[0] < confirm - 1e-6:
                ob = copy.copy(ob)
                ob.clear_kind, ob.clear_note = "pending", ""
        out.append(ob)
    return out


def replay(rows, cfg, module, types):
    fsm = module.AdvisoryFSM(cfg)
    extra = "corridor_verified" in inspect.signature(fsm.update).parameters
    hazard = (cfg.get("advisory") or {}).get("hazard") or {}
    confirm, window, seen = float(hazard.get("block_confirm_s", 0.)), float(hazard.get("window_s", 1.5)), {}
    out = []
    for row in rows:
        f, road = row["fsm"], row["road"]
        obstacles = confirm_blocked(f["obs"], f["t"], seen, confirm, window) if confirm > 0 else f["obs"]
        geometry = types.RoadGeometry(status=road["status"], confidence=road["confidence"], reason=road["reason"],
                                      conf_parts=dict(road["parts"]))
        named = dict(signal=f["signal"], speed_mps=f["speed"], corridor_available=f["corridor_available"],
                     yaw_rate_deg_s=f["yaw"])
        if extra:
            named["corridor_verified"] = verified(row)
        adv = fsm.update(geometry, obstacles, f["t"], f["calibrated"], **named)
        out.append((adv.state, adv.reason))
    return out


def kind(state, reason):
    if state == "CRUISE":
        return "CRUISE"
    if reason.startswith("道路几何") or reason.startswith("道路识别"):
        return f"{state}:道路置信度"
    head = reason.split("（")[0].split("#")[0].split("：")[0]
    for word in ("红灯", "黄灯", "落石", "石土堆", "路面异物", "已持续", "正前方", "行驶中道路识别", "道路被"):
        if word in head[:14]:
            return f"{state}:{word}"
    return f"{state}:{head[:8]}"


def summarize(name, rows, result, cached=None, listed=0):
    n = len(rows)
    minutes = n / 16. / 60.
    state = np.array([s for s, _ in result])
    kinds = Counter(kind(s, why) for s, why in result)
    print(f"\n===== {name}: {n} frames, {minutes:.1f} min")
    if cached is not None:
        same = sum(a == b for a, b in zip(result, cached))
        print(f"same as cache: {same}/{n}" + ("" if same == n else "   <-- differs"))
    print("states :", " ".join(f"{k}={pct(v, n)}" for k, v in Counter(state).most_common()))
    print("causes :", " | ".join(f"{k} {pct(v, n)}" for k, v in kinds.most_common(12)))
    geo = np.array([kind(s, why).endswith("道路置信度") for s, why in result])
    lost = state == "LOST"
    lengths = [length for _, length in runs(geo)]
    lost_runs = runs(lost)
    changes = int(np.sum(state[1:] != state[:-1]))
    print(f"road-confidence slow: {pct(geo.sum(), n)} of frames, {len(lengths)} episodes ({len(lengths) / minutes:.1f}/min), "
          f"median {np.median(lengths) / 16. if lengths else 0:.2f} s, <1 s: {sum(l < 16 for l in lengths)}; "
          f"road evidence insufficient: {pct(lost.sum(), n)}, {len(lost_runs)} episodes; advice changes {changes / minutes:.1f}/min")
    if listed:
        for label, flags in (("slow(road)", geo), ("insufficient", lost)):
            for start, length in sorted(runs(flags), key=lambda e: -e[1])[:listed]:
                part = rows[start:start + length]
                speed = np.nanmean([r["fsm"]["speed"] for r in part])
                roads = Counter(f"{r['road']['status']}:{r['road']['reason'][:16]}" for r in part).most_common(2)
                corridor = Counter((r["anchored"] or {}).get("source", "-") if (r["anchored"] or {}).get("valid") else "-" for r in part).most_common(2)
                print(f"    {label:12s} frames {part[0]['frame']}..{part[-1]['frame']} ({length / 16.:5.1f} s) v={speed * 3.6:4.0f} km/h "
                      f"verified {pct(sum(verified(r) for r in part), length)} wiper {pct(sum(r['wiper'] for r in part), length)} | "
                      + "; ".join(f"{k} x{v}" for k, v in roads) + " | " + "; ".join(f"{k} x{v}" for k, v in corridor))
    return dict(n=n, geo=int(geo.sum()), episodes=len(lengths), changes=changes, lost=int(lost.sum()),
                lost_episodes=len(lost_runs))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default=None)
    a.add_argument("--save", type=Path, default=None)
    a.add_argument("--list", type=int, default=0)
    a.add_argument("--set", nargs="*", default=[], help="advisory.<key>=<value> overrides, e.g. road_evidence.window_s=1.5")
    args = a.parse_args()
    sys.path.insert(0, str(args.app.resolve()))
    from ruralav import types
    from ruralav.planning import advisory
    print("advisory module:", advisory.__file__)
    saved = {}
    total = Counter()
    for name, (rows, meta) in load(args.cache, args.video).items():
        cfg = copy.deepcopy(meta["cfg"])
        if args.app.resolve() != APP:
            from ruralav import config
            fresh = config.load_config(str(args.app.resolve() / "configs" / "default.yaml"))
            cfg["advisory"] = copy.deepcopy(fresh["advisory"])
        for item in args.set:
            key, value = item.split("=", 1)
            node = cfg["advisory"]
            *path, last = key.split(".")
            for part in path:
                node = node.setdefault(part, {})
            node[last] = {"true": True, "false": False}.get(value.lower(), None)
            if node[last] is None:
                node[last] = float(value)
        result = replay(rows, cfg, advisory, types)
        cached = [tuple(r["adv"]) for r in rows]
        stats = summarize(name, rows, result, cached, args.list)
        total.update(stats)
        saved[name] = dict(frames=[r["frame"] for r in rows], result=result, cached=cached)
    if total["n"]:
        print(f"\nALL: road-confidence slow {pct(total['geo'], total['n'])} of {total['n']} frames, {total['episodes']} episodes; "
              f"road evidence insufficient {pct(total['lost'], total['n'])}, {total['lost_episodes']} episodes; "
              f"advice changes {total['changes'] / (total['n'] / 960.):.1f}/min")
    if args.save:
        with args.save.open("wb") as stream:
            pickle.dump(saved, stream)


if __name__ == "__main__":
    main()
