"""Real run of the changed software against what the replay predicted, frame by frame.

  python full_run_check.py --real full_after --replay final [--video 29415_1]

--real    folder with exports of the software itself (main.py process ... --video off): <video>_<time>_<frames>/frames.csv
--replay  folder of final_eval.ps1: fsm_cand.pkl (advice) and steer_cand.pkl (steering) replayed with the changed
          source on the perception cached from the software before the changes.
The two agree exactly only if the perception of the real run equals the cached one (the two speed changes leave
results unchanged, and the networks give the same output twice). Printed per video: frames compared, frames whose
advice state / steering validity / direction differ, the angle and confidence differences, the longest stretches
with another advice, and the frames per second of the export.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def runs(mask):
    start = None
    for k, flag in enumerate(list(mask)+[False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            yield start, k-start
            start = None


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--real", type=Path, required=True)
    a.add_argument("--replay", type=Path, required=True)
    a.add_argument("--video", default=None)
    args = a.parse_args()
    with (args.replay / "fsm_cand.pkl").open("rb") as stream:
        advice = pickle.load(stream)
    with (args.replay / "steer_cand.pkl").open("rb") as stream:
        steer = pickle.load(stream)
    folders = sorted(p for p in args.real.iterdir() if p.is_dir() and (p / "frames.csv").is_file())
    if not folders:
        raise SystemExit(f"no export with frames.csv in {args.real}")
    for folder in folders:
        name = next((v for v in advice if v in folder.name), None)
        if name is None or (args.video and args.video != name):
            continue
        with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            real = {int(r["frame"]): r for r in csv.DictReader(stream)}
        predicted_advice = dict(zip(advice[name]["frames"], advice[name]["result"]))
        predicted_steer = {int(r["frame"]): r for r in steer[name]}
        frames = sorted(set(real) & set(predicted_advice) & set(predicted_steer))
        summary = {}
        if (folder / "summary.json").is_file():
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        print(f"\n===== {name}: export {folder.name}: {len(real)} frames, {summary.get('throughput_fps', '?')} frames per second; "
              f"compared {len(frames)}")
        if not frames:
            continue
        state = np.array([real[f]["advisory"] != predicted_advice[f][0] for f in frames])
        valid_real = np.array([real[f]["vehicle_turn_valid"] == "1" for f in frames])
        valid_pred = np.array([bool(predicted_steer[f]["valid"]) for f in frames])
        both = valid_real & valid_pred
        direction = np.array([real[f]["vehicle_turn_direction"] != str(predicted_steer[f]["direction"]) for f in frames]) & both
        angle = np.array([abs(number(real[f]["vehicle_turn_angle_deg"])-float(predicted_steer[f]["angle"] or 0.))
                          if ok else np.nan for f, ok in zip(frames, both)])
        confidence = np.array([abs(number(real[f]["vehicle_turn_confidence"])-float(predicted_steer[f]["confidence"] or 0.))
                               if ok else np.nan for f, ok in zip(frames, both)])
        n = len(frames)
        print(f"  advice state differs      : {int(state.sum()):6d} frames ({100.*state.mean():.2f}%)")
        print(f"  steering shown/not differs: {int((valid_real != valid_pred).sum()):6d} frames ({100.*(valid_real != valid_pred).mean():.2f}%)")
        print(f"  direction differs         : {int(direction.sum()):6d} frames ({100.*direction.sum()/max(1, both.sum()):.2f}% of {int(both.sum())} with a suggestion in both)")
        if both.any():
            print(f"  angle difference          : median {np.nanmedian(angle):.3f}, 99th percentile {np.nanpercentile(angle, 99):.2f}, "
                  f"above 0.5 deg {int(np.nansum(angle > .5))} frames, above 3 deg {int(np.nansum(angle > 3.))} frames")
            print(f"  confidence difference     : median {np.nanmedian(confidence):.3f}, above 0.05 {int(np.nansum(confidence > .05))} frames")
        listed = sorted(runs(state), key=lambda item: -item[1])[:8]
        for begin, length in sorted(listed):
            f = frames[begin]
            print(f"      frames {f}..{frames[begin+length-1]} ({length}): software {real[f]['advisory']} "
                  f"({real[f]['advisory_reason'][:40]}) | replay {predicted_advice[f][0]} ({str(predicted_advice[f][1])[:40]})")
        if n != len(real):
            print(f"  frames of the export without a replayed counterpart: {len(real)-n}")


if __name__ == "__main__":
    main()
