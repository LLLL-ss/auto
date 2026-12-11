"""Bend exits that the new steering follows later than v0.32.4 did: where was it when the suggestion stepped back?

  python exit_check.py targets.pkl before.pkl after.pkl

Same steps and delays as compare_output.py (the rounded suggestion steps towards zero and keeps that for 0.5 s, both
runs rolling). For the exits the new steering reaches later, or not within 2 s, compares how far each run's steering
was from the new value at the step. Farther means it had followed the suggestion further the other way before (a
short excursion v0.32.4 did not follow); coming back from it waits for the reversal hysteresis.
"""
import sys

import numpy as np

from compare_output import delays, load, steps

TICK = .01


def main():
    targets, before, after = load(sys.argv[1])["videos"], load(sys.argv[2]), load(sys.argv[3])
    counts = dict(events=0, faster=0, same=0, slower=0, farther=0, missed=0, missed_farther=0)
    gaps = []
    for video in targets:
        b, a = before["videos"][video], after["videos"][video]
        s = b["suggested"].astype(float)
        cb, ca = b["commanded"].astype(float), a["commanded"].astype(float)
        common = b["rolling"] & a["rolling"] & np.isfinite(s)
        back = [e for e in steps(s, common, TICK) if abs(e[2]) <= abs(e[1])]
        db, da = delays(back, cb, TICK), delays(back, ca, TICK)
        counts["events"] += len(back)
        for (k, previous, value), x, y in zip(back, db, da):
            farther = bool(abs(ca[k] - value) > abs(cb[k] - value))
            if y > x + 1e-9:
                counts["slower"] += 1
                counts["farther"] += farther
                if np.isinf(y):
                    counts["missed"] += 1
                    counts["missed_farther"] += farther
                else:
                    gaps.append(y - x)
            elif y < x - 1e-9:
                counts["faster"] += 1
            else:
                counts["same"] += 1
    print(f"bend exits (the rounded suggestion steps towards zero): {counts['events']}")
    print(f"  followed sooner than v0.32.4: {counts['faster']}, at the same moment: {counts['same']}, "
          f"later: {counts['slower']}")
    print(f"  of the later ones, the new steering was farther from the new value at the step: {counts['farther']}")
    print(f"  of the later ones, not reached within 2 s by the new steering: {counts['missed']} "
          f"(farther at the step: {counts['missed_farther']})")
    if gaps:
        print(f"  later but within 2 s ({len(gaps)}): median {np.median(gaps):.2f} s, max {np.max(gaps):.2f} s")


if __name__ == "__main__":
    main()
