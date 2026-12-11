"""Statistics of a steering replay (steer_replay.py output) against the path the vehicle really drove.

  python steer_stats.py steer_base.pkl [--video 29415_1] [--list N] [--banner] [--dump START COUNT]

Reference: steering-wheel angle the vehicle really used, ref = ratio*atan(wheelbase*yaw_rate/speed), yaw rate smoothed
over 0.5 s. It is weak ground truth (optical-flow yaw rate), good enough for sign and timing, not for single degrees.
"""
from __future__ import annotations

import argparse
import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

RATIO, WHEELBASE, FPS = 15., 2.7, 16.


def runs(flags):
    out, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(flags) - start))
    return out


def pct(a, b):
    return f"{100. * a / b:5.1f}%" if b else "   n/a"


def smooth(values, size):
    kernel = np.ones(size) / size
    filled = np.where(np.isfinite(values), values, 0.)
    weight = np.convolve(np.isfinite(values).astype(float), kernel, "same")
    return np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)


def series(rows):
    yaw = np.array([np.nan if r["yaw"] is None else r["yaw"] for r in rows], float)
    speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in rows], float)
    angle = np.array([np.nan if r["angle"] is None or not r["valid"] else r["angle"] for r in rows], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = RATIO * np.degrees(np.arctan(WHEELBASE * np.radians(smooth(yaw, 9)) / np.maximum(speed, .1)))
    ref[~(speed > 3.)] = np.nan
    direction = np.array([r["direction"] if r["valid"] else "" for r in rows])
    sign = np.where(direction == "left", 1., np.where(direction == "right", -1., 0.))
    return dict(yaw=yaw, speed=speed, angle=angle, ref=ref, sign=sign, valid=np.array([r["valid"] for r in rows]),
                confidence=np.array([np.nan if r["confidence"] is None else r["confidence"] for r in rows], float))


def extreme(values, behind, ahead):
    """max |value| over frames [i-behind, i+ahead] (nan when the window is incomplete or has gaps)."""
    n = len(values)
    out = np.full(n, np.nan)
    absolute = np.abs(values)
    for i in range(behind, n - ahead):
        part = absolute[i - behind:i + ahead + 1]
        if np.isfinite(part).all():
            out[i] = part.max()
    return out


def ahead_signed(values, ahead):
    """signed value of largest magnitude within the next `ahead` frames."""
    n = len(values)
    out = np.full(n, np.nan)
    for i in range(n):
        part = values[i:min(n, i + ahead + 1)]
        part = part[np.isfinite(part)]
        if len(part):
            out[i] = part[np.argmax(np.abs(part))]
    return out


def onsets(ref, level=6., calm=2.5, quiet=16):
    """Frames where the driven steering first exceeds `level` after at least `quiet` frames below `calm`."""
    out = []
    n = len(ref)
    i = quiet
    while i < n:
        if np.isfinite(ref[i]) and abs(ref[i]) >= level:
            j = i
            while j > 0 and np.isfinite(ref[j - 1]) and abs(ref[j - 1]) >= calm and np.sign(ref[j - 1]) == np.sign(ref[i]):
                j -= 1
            before = ref[max(0, j - quiet):j]
            if len(before) == quiet and np.isfinite(before).all() and np.abs(before).max() < calm + 1.5:
                out.append((j, float(np.sign(ref[i]))))
            while i < n and np.isfinite(ref[i]) and abs(ref[i]) >= calm:
                i += 1
        i += 1
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("--video", default=None)
    a.add_argument("--list", type=int, default=0)
    a.add_argument("--banner", action="store_true")
    a.add_argument("--dump", type=int, nargs=2, default=None, metavar=("START", "COUNT"))
    args = a.parse_args()
    with args.file.open("rb") as stream:
        data = pickle.load(stream)
    totals = Counter()
    for name, rows in data.items():
        if args.video and name != args.video:
            continue
        s = series(rows)
        n = len(rows)
        if args.dump:
            first = rows[0]["frame"]
            for r, ref in list(zip(rows, s["ref"]))[args.dump[0] - first:args.dump[0] - first + args.dump[1]]:
                y = " ".join("  nan" if not math.isfinite(v) else f"{v:+5.2f}" for v in r["g_y"])
                sy = " ".join("  nan" if not math.isfinite(v) else f"{v:+5.2f}" for v in r["s_y"])
                tx, ty = r["target"]
                print(f"{r['frame']:6d} v={r['speed'] * 3.6:4.1f} yaw={(r['yaw'] if r['yaw'] is not None else math.nan):+5.2f} ref={ref:+5.1f} | "
                      f"{'ok' if r['valid'] else '--'} {(r['angle'] or 0.):+6.2f} raw {(r['raw'] or 0.):+6.2f} {r['direction']:8s} {r['status']:17s} "
                      f"c={(r['confidence'] or 0.):.2f} w={(r['weight'] if r['weight'] is not None else math.nan):.2f} "
                      f"T=({(tx if tx is not None else math.nan):4.1f},{(ty if ty is not None else math.nan):+5.2f}) | "
                      f"{r['g_source'][:22]:22s} L={(r['g_length'] or 0.):4.1f} y[8..24]={y} | src {r['s_source'][:16]:16s} {sy} | {r['road_status']} {r['road_conf']:.2f}"
                      f"{' W' if r['wiper'] else ''}")
            continue
        moving = s["speed"] > 3.
        valid = s["valid"]
        print(f"\n===== {name}: {n} frames, moving {pct(moving.sum(), n)}, suggestion valid {pct((valid & moving).sum(), moving.sum())} of moving")
        low = valid & (s["confidence"] < .5)
        print(f"low-confidence banner (confidence<0.5): {pct(low.sum(), valid.sum())} of valid; episodes {len(runs(low))} "
              f"({len(runs(low)) / (n / FPS / 60.):.1f}/min)")
        if args.banner:
            groups = Counter((r["status"], r["corridor_source"], (r["confidence_reason"] or "")[:44]) for r, flag in zip(rows, low) if flag)
            for (status, source, reason), count in groups.most_common(12):
                print(f"    {pct(count, valid.sum())} {status:17s} {source:34s} {reason}")
            groups = Counter((r["status"], r["corridor_source"]) for r, flag in zip(rows, valid) if flag)
            print("  all valid by status/source:")
            for (status, source), count in groups.most_common(12):
                share = sum(1 for r, flag in zip(rows, low) if flag and r["status"] == status and r["corridor_source"] == source)
                print(f"    {pct(count, valid.sum())} {status:17s} {source:34s} low {pct(share, count)}")
        ref, angle, sign = s["ref"], s["angle"], s["sign"]
        now_calm = extreme(ref, 8, 8) < 3.
        future = ahead_signed(ref, 48)
        shown = valid & (sign != 0)
        early = shown & now_calm
        anticipating = early & (np.abs(future) >= 6.) & (np.sign(future) == sign)
        wrong = early & (np.abs(future) >= 6.) & (np.sign(future) == -sign)
        false = early & (np.abs(future) < 6.)
        calm_total = int((now_calm & valid).sum())
        print(f"turn shown {pct(shown.sum(), valid.sum())} of valid; driven straight now (|ref|<3 for +-0.5 s): {calm_total} frames")
        print(f"  turn shown while driven straight now: {pct(early.sum(), calm_total)}  = ahead of a real turn within 3 s {pct(anticipating.sum(), calm_total)}"
              f" + no turn follows {pct(false.sum(), calm_total)} + opposite turn follows {pct(wrong.sum(), calm_total)}")
        episodes = runs(early)
        print(f"  episodes {len(episodes)} ({len(episodes) / (n / FPS / 60.):.1f}/min); mean |angle| in them {np.nanmean(np.abs(angle[early])) if early.any() else math.nan:.1f} deg")
        both = valid & np.isfinite(ref) & np.isfinite(angle)
        if both.sum() > 50:
            line = []
            for lead in (0, 8, 16, 24, 32):
                keep = both[:n - lead] & both[lead:] if lead else both
                x = angle[:n - lead][keep] if lead else angle[keep]
                y = ref[lead:][keep] if lead else ref[keep]
                line.append(f"{lead / FPS:.1f}s:{np.mean(np.abs(x - y)):.2f}")
            error = np.abs(angle[both] - ref[both])
            print(f"  |suggestion - driven| now: mean {error.mean():.2f} p90 {np.percentile(error, 90):.2f} deg; mean when the suggestion is compared with the driven angle later: " + " ".join(line))
            turning = both & (np.abs(ref) >= 8.)
            if turning.sum():
                same = np.sign(ref[turning]) == sign[turning]
                none = sign[turning] == 0
                print(f"  while really turning (|ref|>=8): same direction {pct(same.sum(), turning.sum())}, shown straight {pct(none.sum(), turning.sum())}, "
                      f"opposite {pct((~same & ~none).sum(), turning.sum())}; mean |error| {np.mean(np.abs(angle[turning] - ref[turning])):.2f}")
        leads = []
        for start, direction in onsets(ref):
            j = start
            while j > 0 and start - j < 64 and sign[j - 1] == direction:
                j -= 1
            if sign[start] == direction or (start + 16 < n and (sign[start:start + 16] == direction).any()):
                first = j if sign[start] == direction or j < start else start + int(np.argmax(sign[start:start + 16] == direction))
                leads.append((start - first) / FPS)
        if leads:
            leads = np.array(leads)
            print(f"  real turn entries {len(leads)}: suggestion shows the turn earlier by median {np.median(leads):.2f} s, p75 {np.percentile(leads, 75):.2f}, "
                  f"p90 {np.percentile(leads, 90):.2f} s; more than 1 s early: {pct((leads > 1.).sum(), len(leads))}")
        diff = np.abs(np.diff(angle))
        diff = diff[np.isfinite(diff)]
        if len(diff):
            print(f"  frame-to-frame change p99 {np.percentile(diff, 99):.2f} deg")
        totals.update(valid=int(valid.sum()), low=int(low.sum()), calm=calm_total, early=int(early.sum()), false=int(false.sum()),
                      wrong=int(wrong.sum()), anticipating=int(anticipating.sum()))
        if args.list:
            for start, length in sorted(episodes, key=lambda e: -e[1])[:args.list]:
                frame = rows[start]["frame"]
                kind = "ahead" if anticipating[start:start + length].mean() > .5 else "wrong" if wrong[start:start + length].mean() > .5 else "none "
                sources = Counter(r["corridor_source"] for r in rows[start:start + length]).most_common(1)[0][0]
                print(f"    {frame}..{frame + length - 1} ({length / FPS:4.1f} s) {kind} shown {np.nanmean(angle[start:start + length]):+6.1f} driven now {np.nanmean(ref[start:start + length]):+5.1f} "
                      f"next 3 s {future[start]:+5.1f}  v={np.nanmean(s['speed'][start:start + length]) * 3.6:.0f} km/h  {sources}")
    if totals["valid"] and not args.dump:
        print(f"\nALL: low-confidence banner {pct(totals['low'], totals['valid'])}; turn shown while driven straight {pct(totals['early'], totals['calm'])} "
              f"(ahead of a real turn {pct(totals['anticipating'], totals['calm'])}, none follows {pct(totals['false'], totals['calm'])}, opposite {pct(totals['wrong'], totals['calm'])})")


if __name__ == "__main__":
    main()
