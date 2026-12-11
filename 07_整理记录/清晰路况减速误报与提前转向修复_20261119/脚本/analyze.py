"""Statistics over the slim caches: advice states, road confidence, steering banner.

  python analyze.py --cache cache_base_slim [--video 29415_1] > out.txt
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def load(cache: Path, video: str | None = None):
    sys.path.insert(0, str(APP))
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
        if rows:
            out[name] = rows
    return out


def runs(flags):
    """(start, length) of each run of True."""
    flags = np.asarray(flags, bool)
    edge = np.diff(np.r_[0, flags.astype(np.int8), 0])
    start, stop = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    return list(zip(start.tolist(), (stop - start).tolist()))


def pct(part, whole):
    return f"{100. * part / max(whole, 1):5.1f}%"


def bins(lengths, edges=(1, 2, 5, 9, 17, 49)):
    lengths = np.asarray(lengths)
    labels = []
    for i, low in enumerate(edges):
        high = edges[i + 1] if i + 1 < len(edges) else None
        count = int(np.sum((lengths >= low) & ((lengths < high) if high else True)))
        labels.append(f"{low}{'-' + str(high - 1) if high and high - 1 > low else '+' if not high else ''}:{count}")
    return " ".join(labels)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--video", default=None)
    args = a.parse_args()
    data = load(args.cache, args.video)
    for name, rows in data.items():
        n = len(rows)
        minutes = n / 16. / 60.
        print(f"\n===== {name}: {n} frames ({rows[0]['frame']}..{rows[-1]['frame']}), {minutes:.1f} min")
        state = np.array([r["adv"][0] for r in rows])
        reason = [r["adv"][1] for r in rows]
        status = np.array([r["road"]["status"] for r in rows])
        conf = np.array([r["road"]["confidence"] for r in rows])
        wiper = np.array([r["wiper"] for r in rows])
        speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in rows], float)
        print("advice  :", " ".join(f"{k}={pct(v, n)}" for k, v in Counter(state).most_common()))
        print("road    :", " ".join(f"{k}={pct(v, n)}" for k, v in Counter(status).most_common()),
              f"wiper={pct(wiper.sum(), n)}", f"speed median={np.nanmedian(speed):.1f} m/s moving={pct(np.sum(speed > .8), n)}")
        low = status == "low"
        print("low conf:", f"n={low.sum()}", f"<0.45={pct(np.sum(low & (conf < .45)), low.sum())}",
              f"=0.55={pct(np.sum(low & (np.abs(conf - .55) < 1e-6)), low.sum())}",
              f"=0.60={pct(np.sum(low & (np.abs(conf - .60) < 1e-6)), low.sum())}",
              f"other>=0.45={pct(np.sum(low & (conf >= .45) & (np.abs(conf - .55) > 1e-6) & (np.abs(conf - .60) > 1e-6)), low.sum())}")
        for kind in ("low", "hold", "fail"):
            picked = [r["road"]["reason"] for r in rows if r["road"]["status"] == kind]
            top = Counter(picked).most_common(6)
            print(f"  {kind} reasons:", " | ".join(f"{v} {k[:44]}" for k, v in top))
        geo = np.array([s == "SLOW" and why.startswith("道路几何") for s, why in zip(state, reason)])
        waiting = np.array(["等待解除" in why for why in reason])
        print("slow by road confidence:", pct(geo.sum(), n), f"of all frames ({geo.sum()}), of which release wait {pct(np.sum(geo & waiting), geo.sum())};",
              f"share of SLOW frames {pct(geo.sum(), np.sum(state == 'SLOW'))}")
        episodes = [length for _, length in runs(geo)]
        print(f"  episodes={len(episodes)} ({len(episodes) / minutes:.1f}/min) frames/episode: {bins(episodes)}")
        raw = [length for _, length in runs((status == 'low') | (status == 'hold'))]
        print(f"  raw low/hold runs={len(raw)} ({len(raw) / minutes:.1f}/min) lengths: {bins(raw)}")
        ok_runs = [length for _, length in runs(status == 'ok')]
        print(f"  ok runs={len(ok_runs)} lengths: {bins(ok_runs)}")
        changes = int(np.sum(state[1:] != state[:-1]))
        print(f"advice changes: {changes} ({changes / minutes:.1f}/min)")
        other = Counter()
        for s, why in zip(state, reason):
            if s != "CRUISE" and not why.startswith("道路几何"):
                key = why.split("（")[0].split("#")[0][:18]
                other[(s, key)] += 1
        print("other advice reasons:", " | ".join(f"{s}:{k} {v}" for (s, k), v in other.most_common(10)))
        turn_valid = np.array([bool(r["turn"]["valid"]) for r in rows])
        turn_conf = np.array([np.nan if r["turn"]["confidence"] is None else r["turn"]["confidence"] for r in rows], float)
        direction = Counter(r["turn"]["direction"] for r in rows)
        turn_status = Counter(r["turn"]["status"][:26] for r in rows)
        print("turn    :", f"valid={pct(turn_valid.sum(), n)}", f"conf<0.5 among valid={pct(np.sum(turn_valid & (turn_conf < .5)), turn_valid.sum())}",
              "direction:", " ".join(f"{k or '-'}={pct(v, n)}" for k, v in direction.most_common()))
        print("  status:", " | ".join(f"{v} {k}" for k, v in turn_status.most_common(8)))
        src = Counter((r["turn"]["source"] or "-")[:30] for r in rows)
        print("  source:", " | ".join(f"{v} {k}" for k, v in src.most_common(8)))


if __name__ == "__main__":
    main()
