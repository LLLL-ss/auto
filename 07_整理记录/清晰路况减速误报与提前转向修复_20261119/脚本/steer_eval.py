"""One line per replay file: turn indications against the driven steering, pooled over the videos.

  python steer_eval.py steer_base.pkl steer_cand.pkl ...

Columns
  early      turn of 6 deg or more shown while the vehicle drives straight and a turn to that side follows 1-5 s later
  unfounded  the same, but no such turn follows
  late10     vehicle turning 10 deg or more for 0.5 s, suggestion still below 3 deg
  late6      the same from 6 deg (includes gentle bends that the display deliberately shows as straight)
  d0 d+.5 d+1  mean |suggestion - driven angle| near turns, against the driven angle now, 0.5 s later, 1 s later
               (now: partly circular once the measured turn is part of the suggestion; later: not known at that time)
  banner     share of valid frames whose confidence is below 0.5
  blank      frames without a suggestion
Each cell: share of frames with a suggestion (%) / number of episodes.
"""
from __future__ import annotations

import contextlib
import io
import pickle
import sys
from pathlib import Path

import numpy as np

from steer_lead import FPS, analyse
from steer_stats import series


def differences(rows, lags):
    s = series(rows)
    ref = s["ref"]
    value = np.array([(r["angle"] if r["valid"] and r["angle"] is not None else np.nan) for r in rows], float)
    n = len(rows)
    finite = np.isfinite(ref)
    big = np.where(finite, np.abs(ref), 0.) >= 5.
    near = np.convolve(big.astype(float), np.ones(8 * FPS + 1), "same") > 0
    usable = near & np.isfinite(value) & finite & (np.abs(ref) < 60.)
    out = []
    for lag in lags:
        index = np.arange(n) + lag
        ok = usable & (index >= 0) & (index < n)
        other = ref[np.clip(index, 0, n - 1)]
        ok &= np.isfinite(other)
        out.append(np.abs(value[ok] - other[ok]))
    return out


def main():
    files = [Path(p) for p in sys.argv[1:]]
    print(f"{'file':34s} {'early':>10s} {'unfounded':>10s} {'late10':>10s} {'late6':>10s} {'d0':>6s} {'d+.5':>6s} {'d+1':>6s} {'banner':>7s} {'blank':>6s}")
    for path in files:
        with path.open("rb") as stream:
            data = pickle.load(stream)
        total = dict(valid=0, frames=0)
        cells = {key: [0, 0] for key in ("early", "unfounded", "late10", "late6")}
        pooled = [[], [], []]
        low = 0
        for name, rows in data.items():
            with contextlib.redirect_stdout(io.StringIO()):
                a = analyse(name, rows, "angle", 0, 10.)
                b = analyse(name, rows, "angle", 0, 6.)
            total["valid"] += a["valid"]
            total["frames"] += a["frames"]
            for key, source, field in (("early", a, "early"), ("unfounded", a, "unfounded"), ("late10", a, "late"), ("late6", b, "late")):
                cells[key][0] += source[field]
                cells[key][1] += len(source[field + "_episodes"])
            for k, part in enumerate(differences(rows, (0, FPS // 2, FPS))):
                pooled[k].append(part)
            low += sum(1 for r in rows if r["valid"] and (r["confidence"] or 0.) < .5)
        text = " ".join(f"{100. * cells[key][0] / max(1, total['valid']):5.2f}/{cells[key][1]:<4d}" for key in cells)
        diff = " ".join(f"{np.mean(np.concatenate(part)):6.2f}" for part in pooled)
        print(f"{path.stem[:34]:34s} {text} {diff} {100. * low / max(1, total['valid']):6.1f}% {total['frames'] - total['valid']:6d}")


if __name__ == "__main__":
    main()
