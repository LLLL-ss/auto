"""Corridor variants side by side: distance to the driven path, frame-to-frame movement, availability.

  python anchor_eval.py anchor\\a0.pkl anchor\\tau15.pkl ...

One line per file, pooled over its videos (frames where the first file and this file both drew a corridor are
used for the accuracy columns, so the variants are compared on the same frames):
  drawn      frames with a corridor
  steady / changing at 8-12-16-20-24 m: median lateral distance (m) to the path driven afterwards
  p90        the same, 90th percentile, at 12 and 20 m, changing
  move       90th percentile of the frame-to-frame change of the corridor centre (m) at 12 and 20 m
             (the vehicle's own motion is included, the same for every variant)
  len        median drawn length (m)
Reference path and the steady / changing split: see corridor_acc.py.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

import corridor_acc as acc
from steer_stats import series


def load(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def main():
    files = [Path(p) for p in sys.argv[1:]]
    data = [load(p) for p in files]
    first = data[0]
    truth, groups = {}, {}
    for name, rows in first.items():
        yaw, smooth = acc.smooth_yaw(rows)
        truth[name] = acc.driven(rows, smooth)
        ref = series(rows)["ref"]
        n = len(rows)
        change = np.full(n, np.nan)
        for i in range(n):
            part = ref[i:i+int(2*acc.FPS)+1]
            if len(part) and np.isfinite(part).all():
                change[i] = np.max(np.abs(part-part[0]))
        groups[name] = (np.isfinite(change) & (change < 4.), np.isfinite(change) & (change >= 4.))

    def corridor(rows):
        return np.array([r["g_y"] if r["g_valid"] else np.full(len(acc.XS), np.nan) for r in rows], float)

    base = {name: corridor(rows) for name, rows in first.items()}
    print(f"{'file':10s} {'drawn':>6s} | steady  8    12    16    20    24 | changing 8    12    16    20    24 | p90 12   20 "
          f"| move 12   20 | len")
    for path, videos in zip(files, data):
        errors = {"steady": [], "changing": []}
        moves, drawn, lengths = [], 0, []
        for name, rows in videos.items():
            if name not in first or len(rows) != len(first[name]):
                continue
            mine = corridor(rows)
            drawn += int(np.isfinite(mine[:, 2]).sum())
            both = np.isfinite(mine) & np.isfinite(base[name])
            error = np.where(both, np.abs(mine-truth[name]), np.nan)
            for label, keep in zip(("steady", "changing"), groups[name]):
                errors[label].append(error[keep])
            frames = np.array([r["frame"] for r in rows])
            step = np.abs(np.diff(mine, axis=0))
            step[np.diff(frames) != 1] = np.nan
            moves.append(step)
            lengths.extend(r["g_length"] for r in rows if r["g_valid"] and r["g_length"] is not None)
        cells = []
        for label in ("steady", "changing"):
            error = np.vstack(errors[label])
            cells.append(" ".join(f"{np.nanmedian(error[:, k]):5.2f}" if np.isfinite(error[:, k]).sum() >= 30 else "    -"
                                  for k in range(len(acc.XS))))
        changing = np.vstack(errors["changing"])
        move = np.vstack(moves)
        print(f"{path.stem:10s} {drawn:6d} |   {cells[0]} |    {cells[1]} | {np.nanpercentile(changing[:, 1], 90):6.2f} "
              f"{np.nanpercentile(changing[:, 3], 90):5.2f} | {np.nanpercentile(move[:, 1], 90):6.3f} {np.nanpercentile(move[:, 3], 90):5.3f} "
              f"| {np.median(lengths) if lengths else float('nan'):4.1f}")


if __name__ == "__main__":
    main()
