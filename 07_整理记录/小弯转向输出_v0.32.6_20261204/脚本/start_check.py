"""Every start (AT+C200) before and after, paired by time; for the ones that moved, the commands around them.

  python start_check.py before.pkl after.pkl
"""
import pickle
import sys

import numpy as np


def load(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)["videos"]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    moved = []
    for video in a:
        x = np.array([t for t, text, _ in a[video]["sent"] if text == "AT+C200"])
        y = np.array([t for t, text, _ in b[video]["sent"] if text == "AT+C200"])
        print(f"{video}: {len(x)} / {len(y)} starts")
        for t in x:
            gap = y[np.argmin(np.abs(y - t))] - t if len(y) else np.inf
            if abs(gap) > .05:
                moved.append((video, t, gap))
        for t in y:
            if not len(x) or np.min(np.abs(x - t)) > .5:
                print(f"  only after: {t:.2f} s")
    print(f"\nstarts that moved by more than 0.05 s: {len(moved)}")
    for video, t, gap in moved:
        print(f"\n{video} start at {t:.2f} s before, {gap:+.2f} s after")
        for name, run in (("before", a), ("after", b)):
            near = [f"{u:.2f} {text}" for u, text, _ in run[video]["sent"]
                    if t - 2.5 <= u <= t + max(1., gap + 1.) and text != "AT+STA"]
            print(f"  {name}: " + "  ".join(near))


if __name__ == "__main__":
    main()
