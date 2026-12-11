"""Steering commands with and without the R7-1 vehicle target, per direction-change pause.

  python analyze_r71.py full.pkl off.pkl on.pkl [--top 15]

full.pkl: replay_r71.py; off.pkl / on.pkl: simulate_r71.py --changeover off / on on that file.
A pause = consecutive frames (gaps of at most 2 frames) where the suggestion is invalid and the steering stage gives a
vehicle target. Its new side is the sign of the median vehicle target. Per pause, for both runs, from the pause's first
frame on: how long the command stays on the old side (strictly the other sign), when it first reaches the new side
(strictly), and whether the 'on' run ever moves further towards the old side than where it was at the pause start.
Outside the windows [pause start - 0.2 s, pause end + 3 s] the two runs should command the same steering.
"""
from __future__ import annotations

import argparse
import collections
import math
import pickle
import re

import numpy as np

TAIL = 3.


def pauses(records):
    out, cur = [], None
    last_valid = None
    for r in records:
        if r["valid"]:
            last_valid = r
            if cur is not None and cur.get("after") is None:
                cur["after"] = r
            continue
        if r.get("vt") is None:
            continue
        if cur is not None and r["frame"] - cur["f1"] <= 2:
            cur.update(f1=r["frame"], t1=r["t"])
            cur["vt"].append(r["vt"])
        else:
            cur = dict(f0=r["frame"], f1=r["frame"], t0=r["t"], t1=r["t"], vt=[r["vt"]], before=last_valid, after=None)
            out.append(cur)
    return out


def first(mask, t):
    k = np.flatnonzero(mask)
    return math.nan if k.size == 0 else float(t[k[0]])


def kinds(sent):
    c = collections.Counter()
    for _, text, _ in sent:
        m = re.match(r"AT\+([A-Z]+)(-?\d*)", text)
        key = text if m is None else ("AT+" + m.group(1) + (m.group(2) if m.group(1) in ("B", "C", "D") else ""))
        c[key] += 1
    return c


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full")
    a.add_argument("off")
    a.add_argument("on")
    a.add_argument("--top", type=int, default=15)
    args = a.parse_args()
    load = lambda p: pickle.load(open(p, "rb"))
    full, off, on = load(args.full), load(args.off), load(args.on)
    upd = float(on["options"]["steering"]["units_per_front_wheel_deg"])
    print(f"ruralav {full['version']}; units_per_front_wheel_deg={upd} (unit = protocol steering value; "
          f"wheel angle = units/{upd}*ratio)")
    rows, totals = [], collections.Counter()
    for name, video in full["videos"].items():
        b, n = off["videos"][name], on["videos"][name]
        t = b["t"]
        assert np.array_equal(t, n["t"]), name
        cb, cn = b["commanded"].astype(float), n["commanded"].astype(float)
        ps = pauses(video["records"])
        inside = np.zeros(t.size, bool)
        held_b = held_n = 0.
        for p in ps:
            w = (t >= p["t0"] - .2) & (t <= p["t1"] + TAIL)
            inside |= w
            side = 1. if np.median(p["vt"]) > 0 else -1.
            span = (t >= p["t0"]) & (t <= p["t1"] + TAIL)
            k0 = int(np.flatnonzero(t >= p["t0"])[0])
            during = (t >= p["t0"]) & (t <= p["t1"] + 1. / video["fps"])
            old_b = float(np.sum((np.nan_to_num(cb) * side < 0) & during) * .01)
            old_n = float(np.sum((np.nan_to_num(cn) * side < 0) & during) * .01)
            held_b += old_b
            held_n += old_n
            reach_b = first(span & (np.nan_to_num(cb) * side > 0), t) - p["t0"]
            reach_n = first(span & (np.nan_to_num(cn) * side > 0), t) - p["t0"]
            start_n = cn[k0] if math.isfinite(cn[k0]) else 0.
            back = float(np.nanmax((start_n - cn[span]) * side)) if span.any() else 0.
            rows.append(dict(video=name, t0=p["t0"], dur=p["t1"] - p["t0"] + 1. / video["fps"], frames=len(p["vt"]),
                             side=side, vt_med=float(np.median(p["vt"])),
                             shown_before=None if p["before"] is None else p["before"]["angle_deg"],
                             cmd0=cb[k0], old_b=old_b, old_n=old_n, reach_b=reach_b, reach_n=reach_n,
                             back=back, maxdiff=float(np.nanmax(np.abs(cn[w] - cb[w])))))
        diff = np.abs(np.nan_to_num(cn, nan=1e9) - np.nan_to_num(cb, nan=1e9)) > 1e-6
        out_diff = diff & ~inside
        kb, kn = kinds(b["sent"]), kinds(n["sent"])
        print(f"\n== {name}: {len(ps)} pauses, {sum(len(p['vt']) for p in ps)} frames; command on the old side during "
              f"pauses off {held_b:.2f} s / on {held_n:.2f} s")
        print(f"   ticks where the commands differ: {int(diff.sum())} ({diff.sum() * .01:.2f} s); outside the pause "
              f"windows: {int(out_diff.sum())}" + (f", first at t={t[out_diff][0]:.2f}" if out_diff.any() else ""))
        print(f"   protocol check off: {len(b['violations'])} violations, {len(b['warnings'])} warnings; "
              f"on: {len(n['violations'])} violations, {len(n['warnings'])} warnings")
        for key in sorted(set(kb) | set(kn)):
            if key == "AT+T" or kb[key] != kn[key]:
                print(f"   {key}: off {kb[key]}, on {kn[key]}")
        if n["violations"]:
            print("   on violations (first 5):", n["violations"][:5])
        totals.update(pauses=len(ps), held_b=held_b, held_n=held_n, out=int(out_diff.sum()),
                      viol_b=len(b["violations"]), viol_n=len(n["violations"]),
                      warn_b=len(b["warnings"]), warn_n=len(n["warnings"]),
                      b1_b=kb["AT+B1"], b1_n=kn["AT+B1"], c200_b=kb["AT+C200"], c200_n=kn["AT+C200"])
    print("\n== all four:", dict(totals))
    moved = [r for r in rows if r["maxdiff"] > 1e-6]
    back = [r for r in rows if r["back"] > .5]
    print(f"pauses where the commands differ: {len(moved)} of {len(rows)}; 'on' moving further to the old side "
          f"(> 0.5 unit) after the pause start: {len(back)}")
    gain = np.array([r["old_b"] - r["old_n"] for r in rows]) if rows else np.zeros(0)
    if gain.size:
        print(f"old-side time saved per pause: median {np.median(gain):.2f} s, max {gain.max():.2f} s, "
              f"min {gain.min():.2f} s; pauses with more old-side time in 'on': {int((gain < -1e-9).sum())}")
    dur = np.array([r["dur"] for r in rows]) if rows else np.zeros(0)
    if dur.size:
        print(f"pause length: median {np.median(dur):.2f} s, max {dur.max():.2f} s; longer than 1 s: {int((dur > 1).sum())}")
    print(f"\nlargest differences (top {args.top}):")
    print("video     t0(s)    len  frames side  vt_med  shown_before cmd0  old_off old_on reach_off reach_on back maxdiff")
    for r in sorted(rows, key=lambda r: -(r["old_b"] - r["old_n"]))[:args.top]:
        sb = "   -  " if r["shown_before"] is None else f"{r['shown_before']:6.1f}"
        print(f"{r['video']:8s} {r['t0']:8.2f} {r['dur']:5.2f} {r['frames']:5d} {int(r['side']):+3d} {r['vt_med']:7.1f}"
              f"   {sb}    {r['cmd0']:5.0f} {r['old_b']:6.2f} {r['old_n']:6.2f} {r['reach_b']:8.2f} {r['reach_n']:8.2f}"
              f" {r['back']:5.1f} {r['maxdiff']:6.1f}")
    if back:
        print("\n'on' moving further to the old side:")
        for r in back[:args.top]:
            print(f"  {r['video']} t0={r['t0']:.2f} back={r['back']:.1f} vt_med={r['vt_med']:.1f} cmd0={r['cmd0']:.0f}")
    with open(args.on + ".pauses.pkl", "wb") as stream:
        pickle.dump(rows, stream)


if __name__ == "__main__":
    main()
