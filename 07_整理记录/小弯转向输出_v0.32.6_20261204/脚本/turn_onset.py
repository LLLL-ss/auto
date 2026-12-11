"""When the recorded car starts a turn, how long until the suggestion and the vehicle commands turn the same way.

  python turn_onset.py targets.pkl NAME=sim.pkl [NAME=sim.pkl ...] [--suggestion NAME=targets.pkl ...]

targets.pkl: replay_targets.py (per frame: the suggestion, the measured yaw rate and speed).
sim.pkl: simulate_output.py (every 10 ms: the steering sent, whether the vehicle is rolling).

Reference, as in compare_output.py of v0.32.5: the steering the recorded car really used, from the measured yaw rate
(smoothed over 9 frames, centred) and speed, wheelbase 2.7 m, above 3 m/s, in protocol units (1 unit = 1 deg at the
front wheel, about 15 deg at the steering wheel). It is an estimate from the video, not a sensor.

Turn onset: the reference reaches ON units (default 0.5 = 7.5 deg steering wheel) after at least PRE s below it,
and stays the same side at ON or more for HOLD s. Peak: the largest reference in the next 6 s.
For each onset: when the suggestion (protocol units, unrounded) first reaches ON on that side, and when the steering
sent first reaches 1 unit on that side, both relative to the onset (negative = before), searched from -3 s to +6 s.
Only onsets where every run has the vehicle rolling from the onset for HOLD s.
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

WHEELBASE = 2.7
BEFORE, AFTER = 3., 6.


def load(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def smooth(values, size):
    kernel = np.ones(size) / size
    filled = np.where(np.isfinite(values), values, 0.)
    weight = np.convolve(np.isfinite(values).astype(float), kernel, "same")
    return np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)


def reference(records):
    yaw = np.array([np.nan if r["yaw"] is None else r["yaw"] for r in records], float)
    speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in records], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        front = np.degrees(np.arctan(WHEELBASE * np.radians(smooth(yaw, 9)) / np.maximum(speed, .1)))
    front[~(speed > 3.)] = np.nan
    return front


def suggestion(records):
    out = np.full(len(records), np.nan)
    for i, r in enumerate(records):
        if r["valid"] and r["kind"] == "suggested" and r["angle_deg"] is not None:
            out[i] = r["angle_deg"] / (r["ratio"] or 15.)
    return out


def onsets(t, d, on, pre, hold):
    out = []
    n = len(t)
    k = 1
    while k < n:
        if np.isfinite(d[k]) and abs(d[k]) >= on and np.isfinite(d[k - 1]) and abs(d[k - 1]) < on:
            s = 1. if d[k] > 0 else -1.
            before = (t >= t[k] - pre) & (t < t[k])
            after = (t >= t[k]) & (t < t[k] + hold)
            prior = d[before]
            later = d[after]
            if (len(prior) and np.isfinite(prior).mean() > .8 and np.nanmax(np.abs(prior)) < on
                    and len(later) and np.isfinite(later).all() and (later * s >= on).all()):
                window = (t >= t[k]) & (t < t[k] + 6.)
                peak = float(np.nanmax(d[window] * s))
                out.append((k, s, peak))
                k = int(np.searchsorted(t, t[k] + hold))
                continue
        k += 1
    return out


def first(times, values, t0, s, level):
    window = (times >= t0 - BEFORE) & (times <= t0 + AFTER)
    idx = np.flatnonzero(window)
    if not len(idx):
        return math.nan
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(values[idx] * s >= level - 1e-9)
    return float(times[idx[hit[0]]] - t0) if len(hit) else math.inf


def fmt(values):
    v = np.asarray(values, float)
    if not len(v):
        return "—"
    fin = v[np.isfinite(v)]
    never = int((~np.isfinite(v)).sum())
    if not len(fin):
        return f"全部 {AFTER:g} s 内没有"
    q = lambda p: np.quantile(fin, p)
    return (f"中位 {q(.5):+.2f} s · 75% {q(.75):+.2f} · 90% {q(.9):+.2f} s · "
            f"{AFTER:g} s 内没有 {never}/{len(v)} ({100. * never / len(v):.0f}%)")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("targets", type=Path)
    a.add_argument("runs", nargs="+", metavar="NAME=SIM_PKL")
    a.add_argument("--suggestion", nargs="*", default=[], metavar="NAME=TARGETS_PKL",
                   help="other suggestion replays to time against the same onsets")
    a.add_argument("--on", type=float, default=.5)
    a.add_argument("--pre", type=float, default=1.)
    a.add_argument("--hold", type=float, default=1.)
    a.add_argument("--events", type=Path, default=None, help="write every onset to this CSV")
    args = a.parse_args()
    targets = load(args.targets)["videos"]
    runs = [(n, load(p)) for n, p in (x.split("=", 1) for x in args.runs)]
    others = [(n, load(p)["videos"]) for n, p in (x.split("=", 1) for x in args.suggestion)]
    classes = (("轻弯 峰值 <1 单位（方向盘约 7.5–15°）", 0., 1.), ("中弯 1–2 单位（约 15–30°）", 1., 2.),
               ("急弯 ≥2 单位（约 30° 以上）", 2., 1e9), ("全部", 0., 1e9))
    sugg_lag = {c[0]: [] for c in classes}
    other_lag = {(n, c[0]): [] for n, _ in others for c in classes}
    cmd_lag = {(n, c[0]): [] for n, _ in runs for c in classes}
    per_video = []
    rows = []
    for video, data in targets.items():
        rec = data["records"]
        ft = np.array([r["t"] for r in rec])
        d = reference(rec)
        sg = suggestion(rec)
        sims = [(n, r["videos"][video]) for n, r in runs]
        tt = sims[0][1]["t"]
        rolling = np.logical_and.reduce([s["rolling"] for _, s in sims])
        count = 0
        for k, s, peak in onsets(ft, d, args.on, args.pre, args.hold):
            t0 = ft[k]
            w = (tt >= t0) & (tt < t0 + args.hold)
            if not w.any() or not rolling[w].all():
                continue
            count += 1
            lag_s = first(ft, sg, t0, s, args.on)
            row = dict(video=video, t=round(float(t0), 2), side="L" if s > 0 else "R", peak=round(peak, 2),
                       suggestion=lag_s)
            for name, sim in sims:
                row[name] = first(tt, sim["commanded"].astype(float), t0, s, 1.)
            for name, vids in others:
                row["sugg_" + name] = first(ft, suggestion(vids[video]["records"]), t0, s, args.on)
            rows.append(row)
            for label, lo, hi in classes:
                if lo <= peak < hi:
                    sugg_lag[label].append(lag_s)
                    for name, _ in sims:
                        cmd_lag[(name, label)].append(row[name])
                    for name, _ in others:
                        other_lag[(name, label)].append(row["sugg_" + name])
        per_video.append((video, count))
    print("原车开始转弯（参照值达到 %.2f 单位，此前 %.1f s 低于它，此后 %.1f s 保持同向）：" % (args.on, args.pre, args.hold),
          ", ".join(f"{v} {c} 次" for v, c in per_video))
    for label, _, _ in classes:
        print(f"\n## {label}：{len(sugg_lag[label])} 次")
        print(f"- 建议值到达 {args.on:g} 单位（相对原车开始转弯）：{fmt(sugg_lag[label])}")
        for name, _ in others:
            print(f"- 建议值[{name}] 到达 {args.on:g} 单位：{fmt(other_lag[(name, label)])}")
        for name, _ in runs:
            print(f"- 转向指令[{name}] 到达 1 单位：{fmt(cmd_lag[(name, label)])}")
    if args.events:
        import csv
        with args.events.open("w", newline="", encoding="utf-8-sig") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nevents:", args.events)


if __name__ == "__main__":
    main()
