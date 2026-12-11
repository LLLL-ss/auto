"""Turn episodes of the displayed suggestion and what the recorded car did meanwhile.

  python episodes.py full.pkl [--list N]

An episode: consecutive valid frames with the display on one side (|angle| >= 0.005 deg). For each: duration, peak
|display|, and the recorded car's peak steering on that side within the episode +-1 s (turn_onset.reference x 15).
'car straight': the car never reached 5 deg (wheel) on that side; 'car turned': it reached 7.5 deg.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "小弯转向输出_v0.32.6_20261204" / "脚本"))
from turn_onset import reference  # noqa: E402


def episodes(rec, fps):
    t = np.array([r["t"] for r in rec])
    ref = reference(rec) * 15.
    disp = np.array([r["angle_deg"] if r["valid"] and r["angle_deg"] is not None else np.nan for r in rec])
    side = np.where(np.isfinite(disp) & (np.abs(np.nan_to_num(disp)) >= .005), np.sign(np.nan_to_num(disp)), 0.)
    out, k, n = [], 0, len(rec)
    while k < n:
        if side[k] == 0:
            k += 1
            continue
        j = k
        while j + 1 < n and side[j + 1] == side[k]:
            j += 1
        s = side[k]
        lo, hi = max(0, k - int(fps)), min(n, j + 1 + int(fps))
        car = ref[lo:hi] * s
        car_peak = float(np.nanmax(car)) if np.isfinite(car).any() else np.nan
        out.append(dict(frame=rec[k]["frame"], t=t[k], dur=(j - k + 1) / fps, peak=float(np.nanmax(np.abs(disp[k:j + 1]))),
                        side="L" if s > 0 else "R", car=car_peak,
                        speed=float(np.nanmedian([r["speed"] or np.nan for r in rec[k:j + 1]]))))
        k = j + 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full")
    p.add_argument("--list", type=int, default=0)
    args = p.parse_args()
    with open(args.full, "rb") as stream:
        run = pickle.load(stream)
    print(f"ruralav {run['version']} {' '.join(run.get('sets', []))}")
    total = []
    for name, data in run["videos"].items():
        ep = episodes(data["records"], float(data.get("fps", 16.)))
        for e in ep:
            e["video"] = name
        total += ep
    known = [e for e in total if np.isfinite(e["car"]) and e["speed"] > 3.]
    straight = [e for e in known if e["car"] < 5.]
    turned = [e for e in known if e["car"] >= 7.5]
    print(f"episodes {len(total)}; with car reference {len(known)}; car straight (<5 deg) {len(straight)}; "
          f"car turned (>=7.5 deg) {len(turned)}")
    for title, group in (("car straight", straight), ("car turned", turned)):
        if not group:
            continue
        peak = np.array([e["peak"] for e in group])
        dur = np.array([e["dur"] for e in group])
        bins = [0, 10, 15, 20, 30, 45, 90, 1e9]
        hist = np.histogram(peak, bins)[0]
        print(f"{title}: duration median {np.median(dur):.2f} s, total {dur.sum():.0f} s; peak display by bin "
              + ", ".join(f"{a:g}-{b:g}: {c}" for a, b, c in zip(bins, bins[1:], hist)))
    if args.list:
        print("\nlongest 'car straight' episodes (video frame t dur peak side car):")
        for e in sorted(straight, key=lambda e: -e["dur"] * e["peak"])[:args.list]:
            print(f"  {e['video']} {e['frame']} {e['t']:.1f}s {e['dur']:.2f}s peak {e['peak']:.1f} {e['side']} car {e['car']:.1f}")


if __name__ == "__main__":
    main()
