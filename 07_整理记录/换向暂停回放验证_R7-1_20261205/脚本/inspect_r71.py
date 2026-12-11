"""Detail of the R7-1 differences: per pause, on minus off in its window against the old side; and the command log of
both runs where they part.

  python inspect_r71.py full.pkl off.pkl on.pkl

Old side of a pause = sign of the last valid displayed angle before it. 'towards old' = the 'on' command lies further
on the old side than the 'off' command (on - off has the old side's sign) at some tick of [pause start, pause end + 1 s].
Then, per recording, the first tick where the two runs command differently, or differ in rolling / drive mode, and the
commands both sent from 1 s before that.
"""
from __future__ import annotations

import pickle
import sys

import numpy as np

from analyze_r71 import pauses


def main():
    full, off, on = (pickle.load(open(p, "rb")) for p in sys.argv[1:4])
    for name, video in full["videos"].items():
        b, n = off["videos"][name], on["videos"][name]
        t = b["t"]
        cb, cn = np.nan_to_num(b["commanded"].astype(float)), np.nan_to_num(n["commanded"].astype(float))
        for p in pauses(video["records"]):
            old = 1. if (p["before"] or {}).get("angle_deg", 0) > 0 else -1.
            w = (t >= p["t0"]) & (t <= p["t1"] + 1.)
            d = (cn[w] - cb[w]) * old
            recs = [r for r in video["records"] if p["t0"] - .3 <= r["t"] <= p["t1"] + .3]
            print(f"{name} pause t={p['t0']:.2f}-{p['t1']:.2f}: old side {int(old):+d}, shown before "
                  f"{p['before']['angle_deg']:.1f}, vt {min(p['vt']):.1f}..{max(p['vt']):.1f}; on-off towards old side "
                  f"max {d.max():.1f}, towards new side max {-d.min():.1f}")
            for r in recs:
                print(f"    t={r['t']:.2f} valid={int(r['valid'])} shown={r['angle_deg']} filt={r['filt']} raw={r['raw']} "
                      f"vt={r.get('vt')} status={r['status']}")
        diff = (np.abs(cn - cb) > 1e-6) | (b["rolling"] != n["rolling"]) | (b["mode"] != n["mode"])
        k = np.flatnonzero(diff)
        if not k.size:
            continue
        # each contiguous stretch of differences
        starts = [k[0]] + [k[i] for i in range(1, k.size) if k[i] - k[i - 1] > 1]
        ends = [k[i - 1] for i in range(1, k.size) if k[i] - k[i - 1] > 1] + [k[-1]]
        print(f"\n{name}: {len(starts)} stretches of differing ticks:",
              ", ".join(f"{t[s]:.2f}-{t[e]:.2f}" for s, e in zip(starts, ends)))
        for s, e in zip(starts, ends):
            lo, hi = t[s] - 1., t[e] + .3
            print(f"  -- {t[s]:.2f}-{t[e]:.2f}: rolling off/on at start {bool(b['rolling'][s])}/{bool(n['rolling'][s])}; "
                  f"steer off {b['commanded'][s]} on {n['commanded'][s]}")
            for label, run in (("off", b), ("on ", n)):
                sent = [x for x in run["sent"] if lo <= x[0] <= hi and not x[1].startswith("AT+STA")]
                print(f"     {label}:", "; ".join(f"{x[0]:.2f} {x[1]} ({x[2]})" for x in sent[:14]))
            recs = [r for r in video["records"] if t[s] - .6 <= r["t"] <= t[s] + .2]
            print("     frames:", "; ".join(f"{r['t']:.2f} v={int(r['valid'])} adv={r['advice']} spd={r['raw_speed_mps']}"
                                       f" filt={r['filt']}" for r in recs[-6:]))


if __name__ == "__main__":
    main()
