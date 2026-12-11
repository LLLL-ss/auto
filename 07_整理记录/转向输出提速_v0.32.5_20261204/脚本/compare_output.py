"""Before/after statistics of the vehicle output on the four recordings, from simulate_output.py results.

  python compare_output.py targets.pkl before=before.pkl after=after.pkl [hysteresis=...pkl start=...pkl]
  python compare_output.py --same before.pkl after_off.pkl

Run names before, after, hysteresis, start are printed as 修改前, 修改后, 只改回差, 只改起步; the first run given is the
reference for when the vehicle starts.

All figures are taken on the same 10 ms ticks: where every run given has the vehicle rolling and there is a
suggestion. Steps: the suggestion rounded to whole units (what the protocol takes) changes and keeps the new value, or
goes on further the same way, for at least 0.5 s; the delay runs until the steering sent reaches that value (looked
for over 2 s). Driven: the steering the recorded car really used, as in steer_stats.py of v0.32.1 (yaw rate smoothed
over 0.5 s, wheelbase 2.7 m, above 3 m/s), in protocol units like the suggestion (1 unit = 1° at the front wheel).
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

LABEL = {"before": "修改前", "after": "修改后", "hysteresis": "只改回差", "start": "只改起步"}
WHEELBASE, HOLD, LIMIT, NEAR, MATCH, SETTLE = 2.7, .5, 2., .75, 3., 5.
PREPARE = "起步准备：先把方向打到建议值"


def load(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def smooth(values, size):
    kernel = np.ones(size) / size
    filled = np.where(np.isfinite(values), values, 0.)
    weight = np.convolve(np.isfinite(values).astype(float), kernel, "same")
    return np.where(weight > .5, np.convolve(filled, kernel, "same") / np.maximum(weight, 1e-9), np.nan)


def driven(records, ticks, units_per_deg):
    """The recorded car's steering in protocol units at each tick (from the last frame delivered)."""
    yaw = np.array([np.nan if r["yaw"] is None else r["yaw"] for r in records], float)
    speed = np.array([np.nan if r["speed"] is None else r["speed"] for r in records], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        front = np.degrees(np.arctan(WHEELBASE * np.radians(smooth(yaw, 9)) / np.maximum(speed, .1)))
    front[~(speed > 3.)] = np.nan
    frame_t = np.array([r["t"] for r in records])
    index = np.clip(np.searchsorted(frame_t, ticks + 1e-9, "right") - 1, 0, len(records) - 1)
    return front[index] * units_per_deg


def steer_value(text):
    """Protocol steering value of AT+TM / AT+TLn / AT+TRn, left positive."""
    return 0 if text == "AT+TM" else int(text[5:]) * (1 if text[4] == "L" else -1)


def late(gaps):
    slow = [g for g in gaps if g > .05]
    return f"{len(slow)} / {np.mean(slow):.2f} s" if slow else "0"


def quantile(values, p):
    values = np.sort(np.asarray(values, float))
    return values[min(len(values) - 1, max(0, math.ceil(p * len(values)) - 1))] if len(values) else math.nan


def steps(s, ok, tick):
    """Sustained steps of the rounded suggestion: (tick index, previous value, new value)."""
    q = np.floor(s + .5)
    need = int(round(HOLD / tick))
    out = []
    with np.errstate(invalid="ignore"):
        change = np.flatnonzero((q[1:] != q[:-1]) & np.isfinite(q[1:]) & np.isfinite(q[:-1])) + 1
        for k in change:
            window = q[k:k + need]
            if len(window) < need or not ok[k:k + need].all():
                continue
            if (np.sign(q[k] - q[k - 1]) * (window - q[k]) >= 0).all():
                out.append((int(k), float(q[k - 1]), float(q[k])))
    return out


def delays(events, c, tick):
    span = int(round(LIMIT / tick))
    out = []
    with np.errstate(invalid="ignore"):
        for k, previous, value in events:
            hit = np.flatnonzero(np.sign(value - previous) * (c[k:k + span + 1] - value) >= 0)
            out.append(hit[0] * tick if len(hit) else math.inf)
    return np.array(out)


def analyse(targets, runs):
    names = [name for name, _ in runs]
    total = {name: dict(err=[], exact=[], driven=[], into=[], back=[], steer=0, prepare=0, polls=0, commands=0,
                        minutes=0., starts=0, unknown=0, at_start=[], settle=[], later=[], violations=0, warnings=0,
                        chatter=0)
             for name in names}
    own, per_video, ticks = [], [], 0
    for video, data in targets.items():
        series = [(name, run["videos"][video]) for name, run in runs]
        first = series[0][1]
        t, s = first["t"], first["suggested"].astype(float)
        tick = float(np.median(np.diff(t[:2000])))
        for name, r in series:
            assert np.array_equal(r["t"], t), name
            assert np.array_equal(r["suggested"], first["suggested"], equal_nan=True), name
        common = np.logical_and.reduce([r["rolling"] for _, r in series]) & np.isfinite(s)
        ticks += int(common.sum())
        ref = driven(data["records"], t, float(runs[0][1]["options"]["steering"]["units_per_front_wheel_deg"]))
        with np.errstate(invalid="ignore"):
            own.extend(np.abs(s - ref)[common & np.isfinite(ref)])
        events = steps(s, common, tick)
        into = np.array([abs(v) > abs(p) for _, p, v in events], bool)
        reference = np.array([x[0] for x in first["sent"] if x[1] == "AT+C200"])
        row = [video, f"{(t[-1] - t[0]) / 60.:.1f}", str(len(events))]
        for name, r in series:
            c = r["commanded"].astype(float)
            ok = common & np.isfinite(c)
            T = total[name]
            err = np.abs(c - s)[ok]
            T["err"].extend(err)
            T["exact"].extend((c == np.floor(s + .5))[ok])
            with np.errstate(invalid="ignore"):
                T["driven"].extend(np.abs(c - ref)[ok & np.isfinite(ref)])
            d = delays(events, c, tick)
            T["into"].extend(d[into])
            T["back"].extend(d[~into])
            steer = [x for x in r["sent"] if x[1].startswith("AT+T")]
            T["steer"] += len(steer)
            values = [(x[0], steer_value(x[1])) for x in steer]
            T["chatter"] += sum(1 for (t1, v1), (_, v2), (t3, v3) in zip(values, values[1:], values[2:])
                                if v1 == v3 != v2 and t3 - t1 <= 1.)
            T["prepare"] += sum(x[2] == PREPARE for x in steer)
            T["polls"] += sum(x[1] == "AT+STA" for x in r["sent"])
            T["commands"] += len(r["sent"])
            T["minutes"] += (t[-1] - t[0]) / 60.
            T["violations"] += len(r["violations"])
            T["warnings"] += len(r["warnings"])
            starts = [x[0] for x in r["sent"] if x[1] == "AT+C200"]
            T["starts"] += len(starts)
            for start in starts:
                if len(reference):
                    gap = start - reference[np.argmin(np.abs(reference - start))]
                    if abs(gap) <= MATCH:
                        T["later"].append(gap)
                k = min(len(t) - 1, int(np.searchsorted(t, start - 1e-9)))
                unknown = not np.isfinite(c[k])      # no steering command sent yet: moves off on whatever it had
                T["unknown"] += unknown
                if not np.isfinite(s[k]):
                    continue
                if not unknown:
                    T["at_start"].append(abs(c[k] - s[k]))
                window = slice(k, k + int(round(SETTLE / tick)))
                with np.errstate(invalid="ignore"):
                    near = np.flatnonzero(np.abs(c[window] - s[window]) <= NEAR)
                T["settle"].append(near[0] * tick if len(near) else math.inf)
            row += [str(len(steer)), f"{err.mean():.3f}" if len(err) else "—",
                    seconds(float(np.median(d[into]))) if into.any() else "—"]
        per_video.append(row)
    return total, own, per_video, ticks


def seconds(value, limit=LIMIT):
    if math.isnan(value):
        return "—"
    return f"> {limit:g} s" if math.isinf(value) else f"{value:.2f} s"


def pct(a, b):
    return f"{100. * a / b:.1f}%" if b else "—"


def table(title, names, rows, first=""):
    print(f"\n### {title}\n")
    print(f"| {first} | " + " | ".join(LABEL.get(n, n) for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for label, values in rows:
        print(f"| {label} | " + " | ".join(values) + " |")


def same(a_path, b_path):
    a, b = load(a_path), load(b_path)
    print(f"A: ruralav {a['version']} {' '.join(a['sets'])}\nB: ruralav {b['version']} {' '.join(b['sets'])}")
    differing = 0
    for video in a["videos"]:
        x = [(t, text) for t, text, _ in a["videos"][video]["sent"]]
        y = [(t, text) for t, text, _ in b["videos"][video]["sent"]]
        first = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if first is None and len(x) != len(y):
            first = min(len(x), len(y))
        steering = np.array_equal(a["videos"][video]["commanded"], b["videos"][video]["commanded"], equal_nan=True)
        print(f"{video}: {len(x)} / {len(y)} commands; " + ("the same, time and text" if first is None else
              f"first difference #{first}: {x[first] if first < len(x) else '-'} / {y[first] if first < len(y) else '-'}")
              + f"; steering series {'the same' if steering else 'different'}")
        differing += first is not None or not steering
    print("IDENTICAL" if not differing else f"{differing} recording(s) differ")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("targets", nargs="?", type=Path)
    a.add_argument("runs", nargs="*", metavar="NAME=PATH")
    a.add_argument("--same", nargs=2, type=Path, metavar=("A", "B"))
    args = a.parse_args()
    if args.same:
        same(*args.same)
        return
    targets = load(args.targets)["videos"]
    runs = [(name, load(path)) for name, path in (item.split("=", 1) for item in args.runs)]
    for name, run in runs:
        print(f"{LABEL.get(name, name)}: ruralav {run['version']} {' '.join(run['sets'])}".rstrip())
    names = [name for name, _ in runs]
    total, own, per_video, ticks = analyse(targets, runs)
    T = [total[n] for n in names]
    table("转向指令", names, [
        ("转向指令（条）", [f"{x['steer']:,}" for x in T]),
        ("每分钟", [f"{x['steer'] / x['minutes']:.1f}" for x in T]),
        ("其中起步前先打的方向", [f"{x['prepare']:,}" for x in T]),
        ("1 s 内打回原值（A→B→A）", [f"{x['chatter']:,}" for x in T]),
        ("全部指令（条，含定时查询 AT+STA）", [f"{x['commands']:,}（{x['polls']:,}）" for x in T]),
        ("协议自检：违规 / 提醒", [f"{x['violations']} / {x['warnings']}" for x in T])])
    table(f"跟随建议值（{ticks:,} 个 10 ms 时刻：各方案车辆都在行驶、有转向建议）", names, [
        ("|指令 − 建议| 平均（单位）", [f"{np.mean(x['err']):.3f}" for x in T]),
        ("|指令 − 建议| 90 分位", [f"{quantile(x['err'], .9):.3f}" for x in T]),
        ("指令等于建议四舍五入的时间占比", [pct(sum(x['exact']), len(x['exact'])) for x in T]),
        (f"|指令 − 原车实际转向| 平均（建议值本身 {np.mean(own):.3f}）", [f"{np.mean(x['driven']):.3f}" for x in T])])
    rows = []
    for key, text in (("into", "入弯（绝对值变大）"), ("back", "出弯（绝对值变小）")):
        n = len(T[0][key])
        rows += [(f"{text} {n:,} 次：中位数", [seconds(float(np.median(x[key]))) for x in T]),
                 ("　90 分位", [seconds(quantile(x[key], .9)) for x in T]),
                 (f"　{LIMIT:g} s 内跟上", [pct(int(np.isfinite(x[key]).sum()), len(x[key])) for x in T])]
    table(f"建议值换到新的整数并保持 {HOLD:g} s 以上：指令跟上用的时间", names, rows)
    reference = LABEL.get(names[0], names[0])
    table("起步", names, [
        ("起步次数", [f"{x['starts']}" for x in T]),
        ("起步时还没发过转向指令（方向未知）", [f"{x['unknown']}" for x in T]),
        ("其余起步时 |指令 − 建议|：中位数 / 最大",
         [f"{np.median(x['at_start']):.2f} / {np.max(x['at_start']):.2f}" if x["at_start"] else "—" for x in T]),
        (f"起步后方向到位（差 ≤{NEAR:g}）：中位数 / 90 分位 / 最大",
         [" / ".join(seconds(v, SETTLE) for v in (float(np.median(x["settle"])), quantile(x["settle"], .9),
                                                  float(np.max(x["settle"])))) if x["settle"] else "—" for x in T]),
        (f"起步时刻比{reference}晚：中位数 / 最大（{MATCH:g} s 内配上的次数）",
         [f"{np.median(x['later']):.2f} / {np.max(x['later']):.2f} s（{len(x['later'])}）" if x["later"] else "—"
          for x in T]),
        ("　晚 0.05 s 以上的：次数 / 平均", [late(x["later"]) for x in T])])
    print("\n### 各段录像（转向指令条数 · |指令 − 建议| 平均 · 入弯跟上用时中位数）\n")
    print("| 录像 | 分钟 | 换值次数 | " + " | ".join(f"{LABEL.get(n, n)}" for n in names) + " |")
    print("|---|---:|---:|" + "---:|" * len(names))
    for row in per_video:
        cells = [" · ".join(row[3 + 3 * i:6 + 3 * i]) for i in range(len(names))]
        print("| " + " | ".join(row[:3] + cells) + " |")


if __name__ == "__main__":
    main()
