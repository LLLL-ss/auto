"""Shown corridor label and amber of planning.corridor_display on the cached corridors of 2026-11-19, against the
per-frame truth, for several option sets in one pass over the cache.

  python display_hold_eval.py [--cache DIR] [--app TREE] --case name:key=value,key=value ... [--case ...]

Per case, while moving (OSD speed > 2 m/s) and the corridor is valid:
- 来源切换/分钟, 琥珀色切换/分钟: changes of the shown source / amber.
- 说高: share of frames whose shown source ranks above this frame's source (claims more road than seen), and
  the longest such stretch; 少说: ranks below. Ranks: corridor_display.SOURCE_RANK.
- 琥珀色漏显: this frame is unverified but no amber is shown; 多显: amber shown on a verified frame.
Options not given in a case come from configs/default.yaml of --app.
"""
from __future__ import annotations

import argparse
import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2] / "01_软件" / "rural_av_sim"
CACHE = Path(r"D:\codex_paper\output\clear-road-20261119\cache_base")
FPS = 16.


def longest(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--app", type=Path, default=APP)
    p.add_argument("--case", action="append", required=True)
    p.add_argument("--coarse", action="store_true",
                   help="label groups instead of sources: visible / wiper / pavement-supported preview -> road, "
                        "motion trend -> motion (filtered and scored on the groups)")
    p.add_argument("--groups", action="store_true",
                   help="score the label groups of the tree (RoadGuidanceOutput.shown_group) instead of sources")
    args = p.parse_args()
    from dataclasses import replace
    COARSE = {"visible_road_guidance": "road", "wiper_road_guidance": "road",
              "pavement_supported_motion_preview": "road", "motion_trend_guidance": "motion"}
    sys.path.insert(0, str(args.app.resolve()))
    from ruralav.config import load_config
    from ruralav.planning import corridor_display as cd
    base = dict(load_config(str(args.app / "configs" / "default.yaml")).get("road_guidance", {}).get("display_filter") or {})
    cases = []
    for item in args.case:
        name, _, sets = item.partition(":")
        options = dict(base)
        for kv in filter(None, sets.split(",")):
            k, v = kv.split("=", 1)
            options[k] = yaml.safe_load(v)
        cases.append((name, options))
    rank = getattr(cd, "source_rank", lambda s: {"visible_road_guidance": 3, "wiper_road_guidance": 2,
                                                  "pavement_supported_motion_preview": 2,
                                                  "motion_trend_guidance": 1}.get(s, 0))
    if args.groups:
        rank = lambda s: {"pavement": 3, "wiper": 2, "motion": 1}.get(s, 0)  # noqa: E731
    if args.coarse:
        rank = lambda s: {"road": 2, "motion": 1}.get(s, 0)  # noqa: E731
        cd.SOURCE_RANK.clear()
        cd.SOURCE_RANK.update(road=2, motion=1)
    videos = []
    for folder in sorted(x for x in args.cache.iterdir() if x.is_dir()):
        rows = []
        for chunk in sorted(glob.glob(str(folder / "chunk_*.pkl"))):
            with open(chunk, "rb") as s:
                rows += pickle.load(s)
        videos.append((folder.name[2:], rows))
    print("| 方案 | 选项 | 来源切换/分钟 | 琥珀色切换/分钟 | 说高：帧占比 / 最长（s） | 少说：帧占比 | "
          "琥珀色漏显：帧占比 / 最长（s） | 琥珀色多显：帧占比 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, options in cases:
        tot = dict(minutes=0., n=0, sw=0, amb=0, high=0, low=0, miss=0, extra=0)
        high_run = miss_run = 0
        for _, rows in videos:
            flt = cd.CorridorDisplayFilter(options)
            previous = None
            shown_src, raw_src, shown_amb, raw_amb, use = [], [], [], [], []
            for f in rows:
                g = f["old"]
                if previous is not None and f["frame"] != previous + 1:
                    flt.reset()
                previous = f["frame"]
                speed = f["speed"] if f["speed"] is not None else float("nan")
                if args.coarse and g is not None and g.valid:
                    g = replace(g, source=COARSE.get(g.source, g.source))
                g = flt.update(g, f["t"], speed)
                ok = g is not None and g.valid
                use.append(bool(ok and speed > 2.))
                if args.groups:
                    shown_src.append(g.shown_group if ok else "")
                    raw_src.append(cd.display_group(g.source) if ok else "")
                else:
                    shown_src.append(g.shown_source if ok else "")
                    raw_src.append(g.source if ok else "")
                shown_amb.append(bool(g.shown_unverified) if ok else False)
                raw_amb.append(bool(g.pavement_unverified) if ok else False)
            use = np.array(use)
            sr = np.array([rank(s) for s in shown_src])
            rr = np.array([rank(s) for s in raw_src])
            sa, ra = np.array(shown_amb), np.array(raw_amb)
            both = use[1:] & use[:-1]
            tot["sw"] += int((both & (np.array(shown_src[1:]) != np.array(shown_src[:-1]))).sum())
            tot["amb"] += int((both & (sa[1:] != sa[:-1])).sum())
            high, miss = use & (sr > rr), use & ra & ~sa
            tot["high"] += int(high.sum())
            tot["low"] += int((use & (sr < rr)).sum())
            tot["miss"] += int(miss.sum())
            tot["extra"] += int((use & sa & ~ra).sum())
            tot["n"] += int(use.sum())
            tot["minutes"] += use.sum() / FPS / 60.
            high_run, miss_run = max(high_run, longest(high)), max(miss_run, longest(miss))
        n, m = max(tot["n"], 1), tot["minutes"]
        shown_opts = ", ".join(f"{k}={v}" for k, v in options.items() if k != "enabled")
        print(f"| {name} | {shown_opts} | {tot['sw'] / m:.1f} | {tot['amb'] / m:.1f} | "
              f"{100. * tot['high'] / n:.2f}% / {high_run / FPS:.2f} | {100. * tot['low'] / n:.2f}% | "
              f"{100. * tot['miss'] / n:.2f}% / {miss_run / FPS:.2f} | {100. * tot['extra'] / n:.2f}% |", flush=True)


if __name__ == "__main__":
    main()
