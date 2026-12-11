"""Turn wording shown to the driver, v0.32.6 versus the graded wording of v0.33.0, on the same angle series.

  python wording_eval.py full.pkl [--app <tree>]

full.pkl: replay_full.py. The old wording: any non-zero shown angle reads 左转/右转 (or 轻微左转/右转). The new one:
planning.turn_wording.TurnWording of the tree on the shown angle and frame time. Reference: the recorded car
(turn_onset.reference x 15, steering-wheel deg; an estimate from the same video, speed > 3 m/s).
- car straight: reference below 3 deg for 1 s on both sides (as display_eval.py).
- car turning: reference 15 deg or more.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "小弯转向输出_v0.32.6_20261204" / "脚本"))
from turn_onset import reference  # noqa: E402

APP = HERE.parents[2] / "01_软件" / "rural_av_sim"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("full")
    p.add_argument("--app", type=Path, default=APP)
    p.add_argument("--set", action="append", default=[], help="key=value override of steering_wheel.wording")
    args = p.parse_args()
    sys.path.insert(0, str(args.app.resolve()))
    from ruralav.config import load_config
    from ruralav.planning.turn_wording import TurnWording
    options = dict(load_config(str(args.app / "configs" / "default.yaml"))["steering_wheel"].get("wording") or {})
    for item in args.set:
        key, value = item.split("=", 1)
        options[key] = float(value)
    print("wording options:", options)
    with open(args.full, "rb") as stream:
        run = pickle.load(stream)
    totals = dict(straight=Counter(), turning=Counter(), all=Counter())
    flips = Counter()
    minutes = 0.
    for name, data in run["videos"].items():
        rec = data["records"]
        fps = float(data.get("fps", 16.))
        ref = reference(rec) * 15.
        w = int(round(fps))
        quiet = np.nan_to_num(np.abs(ref), nan=99.) < 3.
        calm = np.convolve(quiet.astype(float), np.ones(2 * w + 1), "same") >= 2 * w + 1
        wording = TurnWording(options)
        old_prev = new_prev = None
        history = {"old": [], "new": []}       # (t, text) at each change, for quick returns to the text before
        for i, r in enumerate(rec):
            a = r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else float("nan")
            grade = wording.update(a, r["t"], bool(r["valid"]))
            if not np.isfinite(a):
                old_prev = new_prev = None
                continue
            old = "straight" if abs(a) < .005 else "turn_word"
            old_text = old if old == "straight" else ("L" if a > 0 else "R")
            new_text = grade if grade == "straight" else f"{grade}{'L' if a > 0 else 'R'}"
            for key, text, prev in (("old", old_text, old_prev), ("new", new_text, new_prev)):
                if prev is not None and text != prev:
                    flips[key] += 1
                    h = history[key]
                    h.append((r["t"], text))
                    # back to the text of two changes ago within 1 s: a flicker, not a bend passing through
                    if len(h) >= 3 and h[-1][1] == h[-3][1] and h[-1][0] - h[-3][0] <= 1.:
                        flips[key + "_bounce"] += 1
                elif prev is None:
                    history[key] = [(r["t"], text)]
            old_prev, new_prev = old_text, new_text
            minutes += 1. / fps / 60.
            groups = ["all"]
            if calm[i] and np.isfinite(ref[i]):
                groups.append("straight")
            if np.isfinite(ref[i]) and abs(ref[i]) >= 15.:
                groups.append("turning")
            for g in groups:
                totals[g]["n"] += 1
                totals[g]["old_turn_word"] += old != "straight"
                totals[g][grade] += 1
                totals[g]["same_side"] += (grade != "straight" and np.isfinite(ref[i])
                                           and np.sign(a) == np.sign(ref[i]))
    print(f"\nshown minutes {minutes:.1f}")
    for g, c in totals.items():
        n = max(c["n"], 1)
        grades = " / ".join(f"{k} {100. * c[k] / n:.1f}%" for k in ("straight", "slight", "gentle", "turn", "sharp"))
        print(f"{g}: {c['n']} frames; old wording says turn {100. * c['old_turn_word'] / n:.1f}%; new: {grades}")
    print(f"text changes per minute: old {flips['old'] / minutes:.1f}, new {flips['new'] / minutes:.1f}; "
          f"back to the text before within 1 s: old {flips['old_bounce']}, new {flips['new_bounce']} "
          f"({flips['old_bounce'] / minutes:.2f} / {flips['new_bounce'] / minutes:.2f} per minute)")


if __name__ == "__main__":
    main()
