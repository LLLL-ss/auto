"""Compare definitions of 'road evidence is weak in this frame' on the cached frames.

  python weak.py --cache cache_base_slim [--video 29415_1] [--list 6]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analyze import load, pct, runs, bins
from sheet import measured


def sustained(flags, window, share):
    """True where at least `share` of the last `window` frames (this one included) are flagged."""
    flags = np.asarray(flags, float)
    total = np.cumsum(np.r_[0., flags])
    out = np.zeros(len(flags), bool)
    for i in range(len(flags)):
        low = max(0, i + 1 - window)
        out[i] = (i + 1 - low) >= window and (total[i + 1] - total[low]) >= share * window - 1e-9
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--video", default=None)
    a.add_argument("--list", type=int, default=0)
    args = a.parse_args()
    for name, rows in load(args.cache, args.video).items():
        n = len(rows)
        status = np.array([r["road"]["status"] for r in rows])
        m = np.array([measured(r["road"]["parts"]) for r in rows])
        speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in rows], float)
        moving = ~(speed <= .8)
        corridor = np.array([bool(r["fsm"]["corridor_available"]) for r in rows])
        length = np.array([(r["anchored"] or {}).get("length") or 0. if (r["anchored"] or {}).get("valid") else 0. for r in rows], float)
        source = np.array([(r["anchored"] or {}).get("source", "-") if (r["anchored"] or {}).get("valid") else "-" for r in rows])
        base = np.isin(status, ("low", "hold"))
        confident = (status == "ok") | ((status == "low") & (m >= .45))
        d1 = ~confident & (status != "fail")
        d1f = ~confident
        d2 = ~confident & ~corridor
        need = np.maximum(8., 1.5 * np.where(np.isfinite(speed), speed, 0.))
        d3 = ~confident & ~(corridor & (length >= need))
        print(f"\n===== {name}: {n} frames; moving {pct(moving.sum(), n)}; corridor available {pct(corridor.sum(), n)}; "
              f"corridor length median {np.median(length[corridor]) if corridor.any() else 0:.1f} m")
        print("  corridor sources:", " ".join(f"{k}={pct(v, n)}" for k, v in zip(*np.unique(source, return_counts=True))))
        for label, flags in (("status low/hold (current trigger)", base), ("not confidently measured, not fail", d1),
                             ("not confidently measured (incl. fail)", d1f), ("... and no corridor", d2),
                             ("... and no corridor of 1.5 s length", d3)):
            lengths = [l for _, l in runs(flags)]
            line = f"  {label:40s} {pct(flags.sum(), n)} runs {len(lengths):4d}: {bins(lengths)}"
            for window, share in ((8, 1.), (16, .5), (16, .75), (16, 1.)):
                line += f" | {window}f/{share:.2f}: {pct(sustained(flags, window, share).sum(), n)}"
            print(line)
        if args.list:
            flags = sustained(d2, 16, .75)
            for start, count in sorted(runs(flags), key=lambda e: -e[1])[:args.list]:
                frame = rows[start]["frame"]
                reasons = {}
                for r in rows[start:start + count]:
                    key = (r["road"]["status"], r["road"]["reason"][:24])
                    reasons[key] = reasons.get(key, 0) + 1
                top = sorted(reasons.items(), key=lambda kv: -kv[1])[:2]
                print(f"    frames {frame}..{frame + count - 1} ({count / 16.:.1f} s) speed {np.nanmean(speed[start:start + count]):.1f}: "
                      + " | ".join(f"{c} {s}:{why}" for (s, why), c in top))


if __name__ == "__main__":
    main()
