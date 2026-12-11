"""Do the extra steering commands hold up releasing the throttle, braking or the gears? (two simulate_output.py runs)

  python brake_check.py before.pkl after.pkl

Every command after another waits one command interval (0.1 s), the emergency stop excepted. For each command of
the kinds below in the first run, the same kind nearest in time in the second run (within 0.5 s) is taken as the
same command; prints how many go out at the same moment, later (and by how much) or earlier.
"""
import sys

import numpy as np

from compare_output import load

KINDS = ("AT+Y254", "AT+X200", "AT+B1", "AT+B249", "AT+D249", "AT+C200")


def times(run, text):
    return np.array([t for t, x, _ in run["sent"] if x == text])


def main():
    before, after = load(sys.argv[1]), load(sys.argv[2])
    print(f"{before['version']} {' '.join(before['sets'])} -> {after['version']} {' '.join(after['sets'])}".strip())
    for text in KINDS:
        gaps, unmatched, counts = [], 0, [0, 0]
        for video in before["videos"]:
            b, a = times(before["videos"][video], text), times(after["videos"][video], text)
            counts[0] += len(b)
            counts[1] += len(a)
            for t in b:
                gap = a[np.argmin(np.abs(a - t))] - t if len(a) else np.inf
                if abs(gap) <= .5:
                    gaps.append(gap)
                else:
                    unmatched += 1
        gaps = np.array(gaps)
        later = gaps[gaps > 1e-6]
        print(f"{text}: {counts[0]} / {counts[1]} sent; same moment {int(np.sum(np.abs(gaps) <= 1e-6))}, "
              f"later {len(later)}" + (f" (by {np.median(later):.2f} s median, {later.max():.2f} s at most)"
                                       if len(later) else "")
              + f", earlier {int(np.sum(gaps < -1e-6))}, without a match within 0.5 s {unmatched}")
    for video in before["videos"]:
        # Gear commands are as many in both runs; where one goes out at another moment, what went out before it?
        sb, sa = before["videos"][video]["sent"], after["videos"][video]["sent"]
        ib = [i for i, x in enumerate(sb) if x[1] in ("AT+B249", "AT+D249")]
        ia = [i for i, x in enumerate(sa) if x[1] in ("AT+B249", "AT+D249")]
        for i, j in zip(ib, ia):
            if sb[i][:2] != sa[j][:2]:
                print(f"{video} {sb[i][1]} at {sb[i][0]:.2f} s / {sa[j][0]:.2f} s; the commands before it:")
                print("   first run: ", "  ".join(f"{t:.2f} {x}" for t, x, _ in sb[max(0, i - 4):i]))
                print("   second run:", "  ".join(f"{t:.2f} {x}" for t, x, _ in sa[max(0, j - 4):j]))


if __name__ == "__main__":
    main()
