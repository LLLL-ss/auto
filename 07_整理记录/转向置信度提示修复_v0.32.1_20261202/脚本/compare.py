"""Before/after summary of the low-confidence banner on replays made by diag_replay.py.

  python compare.py before.pkl after.pkl [more.pkl ...]

For each file: share of frames with the banner (confidence < 0.5), number of banner episodes, share by how much
the vehicle is turning, and how the banner relates to the frames in which the suggestion is far from the driven
angle (see simulate.py for that definition). Then per recording.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from simulate import report


def replayed(name, rows):
    return np.array([np.nan if r["confidence"] is None else r["confidence"] for r in rows], float)


def main():
    files = [Path(p) for p in sys.argv[1:]]
    loaded = []
    for path in files:
        with path.open("rb") as stream:
            loaded.append((path.stem, pickle.load(stream)))
    for label, data in loaded:
        report(f"===== {label}: all four recordings", data, replayed)
    for name in loaded[0][1]:
        for label, data in loaded:
            report(f"----- {label}: {name}", {name: data[name]}, replayed)


if __name__ == "__main__":
    main()
