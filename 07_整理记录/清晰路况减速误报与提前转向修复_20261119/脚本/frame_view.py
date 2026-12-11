"""A stretch of frames before / after, one line per frame (or every --step frames).

  python frame_view.py --dir final --video 29415_1 --first 2880 --last 2960 [--step 4] [--reason]
  python frame_view.py --base seek_base.pkl --cand seek_cand.pkl --video 29415_1 --first 2900 --last 2960

--dir reads <dir>\\steer_base.pkl, steer_cand.pkl (steer_replay.py) and fsm_base.pkl, fsm_cand.pkl
(fsm_replay.py --save). With --base / --cand only the two steering replays are read (no advice columns).
Columns: frame, speed km/h, driven steering angle (deg, from the measured yaw rate and speed; + = left),
then for before and after: shown direction (L / R / - straight / x none), suggested angle, confidence,
advice state; with --reason also the advice reasons.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

from steer_stats import series

ARROW = {"left": "L", "right": "R", "straight": "-", "": " "}


def load(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", type=Path, default=None)
    a.add_argument("--base", type=Path, default=None)
    a.add_argument("--cand", type=Path, default=None)
    a.add_argument("--video", required=True)
    a.add_argument("--first", type=int, required=True)
    a.add_argument("--last", type=int, required=True)
    a.add_argument("--step", type=int, default=1)
    a.add_argument("--reason", action="store_true")
    args = a.parse_args()
    files = (args.base, args.cand) if args.base else (args.dir / "steer_base.pkl", args.dir / "steer_cand.pkl")
    steer = [load(path)[args.video] for path in files]
    advice = [{}, {}]
    if not args.base:
        advice = []
        for k in ("base", "cand"):
            data = load(args.dir / f"fsm_{k}.pkl")
            key = args.video if args.video in data else next(v for v in data if v.endswith(args.video))
            advice.append(dict(zip(data[key]["frames"], data[key]["result"])))
    ref = series(steer[0])["ref"]
    index = [{r["frame"]: i for i, r in enumerate(rows)} for rows in steer]
    print("frame  km/h driven |  before: dir angle conf advice |  after: dir angle conf advice")
    for frame in range(args.first, args.last + 1, args.step):
        if frame not in index[0] or frame not in index[1]:
            continue
        i = index[0][frame]
        row = steer[0][i]
        speed = "   -" if row["speed"] is None else f"{3.6 * row['speed']:4.0f}"
        driven = "     -" if not np.isfinite(ref[i]) else f"{ref[i]:+6.1f}"
        cells = []
        for rows, lookup, states in zip(steer, index, advice):
            r = rows[lookup[frame]]
            state = states.get(frame, ("", ""))
            if r["valid"]:
                cells.append(f"{ARROW.get(r['direction'], '?'):>3s} {r['angle']:+6.1f} {r['confidence']:.2f} {state[0]:6s}")
            else:
                cells.append(f"  x      -    - {state[0]:6s}")
        print(f"{frame:5d}  {speed} {driven} |         {cells[0]} |        {cells[1]}")
        if args.reason:
            for label, states in zip(("before", "after "), advice):
                print(f"         {label}: {states.get(frame, ('', ''))[1][:110]}")


if __name__ == "__main__":
    main()
