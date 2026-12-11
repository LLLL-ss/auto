"""How often the advice changes, between which states, and which stretches are short.

  python advice_flicker.py --result fsm_cand10.pkl [--video 29729_1] [--short 1.0] [--list]
A stretch is a run of frames with the same advice state. Printed per video: number of stretches per state,
how many are shorter than --short seconds, the transitions between states (count), and with --list every
short stretch with the states before and after it and its reason.
"""
import argparse
import pickle
import re
from collections import Counter
from pathlib import Path

FPS = 16.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=Path, default=Path("fsm_cand10.pkl"))
    ap.add_argument("--video", default=None)
    ap.add_argument("--short", type=float, default=1.)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    results = pickle.loads(args.result.read_bytes())
    for video, entry in results.items():
        if args.video and video != args.video:
            continue
        runs = []
        for frame, (state, reason) in zip(entry["frames"], entry["result"]):
            if runs and runs[-1][0] == state and frame == runs[-1][2]+1:
                runs[-1][2] = frame
            else:
                runs.append([state, frame, frame, re.sub(r"（等待解除 \d+/\d+）$", "", reason)])
        minutes = len(entry["frames"])/FPS/60.
        per_state = Counter(run[0] for run in runs)
        short = Counter(run[0] for run in runs if (run[2]-run[1]+1)/FPS < args.short)
        moves = Counter((a[0], b[0]) for a, b in zip(runs, runs[1:]))
        print(f"== {video}: {len(entry['frames'])} frames, {len(runs)-1} changes ({(len(runs)-1)/minutes:.1f}/min)")
        print("   stretches: " + "  ".join(f"{state} {n} (short {short.get(state, 0)})" for state, n in per_state.most_common()))
        print("   changes:   " + "  ".join(f"{a}>{b} {n}" for (a, b), n in moves.most_common()))
        if args.list:
            for i, run in enumerate(runs):
                length = (run[2]-run[1]+1)/FPS
                if length >= args.short or run[0] == "CRUISE":
                    continue
                before = runs[i-1][0] if i else "-"
                after = runs[i+1][0] if i+1 < len(runs) else "-"
                print(f"     {run[1]:6d}-{run[2]:6d} {length:4.2f} s {before:>6s} > {run[0]:6s} > {after:6s} | {run[3][:70]}")


if __name__ == "__main__":
    main()
