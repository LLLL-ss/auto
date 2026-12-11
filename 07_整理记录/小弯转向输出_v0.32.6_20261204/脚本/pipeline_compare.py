"""真实识别流程短段核对（pipeline_check.py）的对比：各次运行之间、与全片回放之间、在原车开始转弯处。

  python pipeline_compare.py ../复现输出/final/full.pkl ../复现输出/final/onsets.csv --video 29415_2
                             after=../复现输出/pipeline_check/after before=../复现输出/pipeline_check/before

  - 逐帧的建议角与滤波目标：各次运行之间是否相同（识别是否可重复）；与全片回放 full.pkl（replay_full.py：
    2026-11-19 的逐帧缓存，转向这一级用本版源码重算，从视频开头算起）相差多少。从中间开始运行时各级滤波和跟踪
    要一段时间进入状态，前 --warmup 秒不比；之后按 10 s 分段列出差别。
  - 逐帧交给车辆的转向目标与两种独立换算（frames.csv 的 expected_filtered、expected_shown）是否相同。
  - 原车开始转弯（onsets.csv，turn_onset.py 的事件与判据；只取这一段里前后都留足查找区间的）：发出的转向指令何时
    到达同侧 1 个单位，从 −3 s 找到 +6 s；≤ −2.99 = 查找区间一开始就已在 1 以上，inf = 6 s 内没有。指令按发出时
    链路手里最新一帧的视频时间（指令记录的 video_t_s）放到视频时间上，每 10 ms 取一次。与全片回放里修改前、修改后
    的同一数字并列。识别慢于实时时，指令间隔（0.2 s）折合的视频时间更短，这一项会偏早一些。
  - 各次运行的转向指令。
"""
from __future__ import annotations

import argparse
import csv
import math
import pickle
from pathlib import Path

import numpy as np

BEFORE, AFTER = 3., 6.


def num(text) -> float:
    return float(text) if text not in ("", None) else math.nan


def level(text: str):
    if text == "AT+TM":
        return 0
    if text.startswith("AT+TL"):
        return int(text[5:])
    if text.startswith("AT+TR"):
        return -int(text[5:])
    return None


def load_run(folder: Path):
    with (folder / "frames.csv").open(encoding="utf-8-sig") as stream:
        frames = {int(r["frame"]): r for r in csv.DictReader(stream)}
    log = max(folder.glob("vehicle_*.csv"), key=lambda p: p.stat().st_mtime)
    with log.open(encoding="utf-8-sig") as stream:
        events = list(csv.DictReader(stream))
    steer = [(num(e["video_t_s"]), level(e["command"])) for e in events
             if e["event"] == "TX" and e["command"] and level(e["command"]) is not None]
    return frames, steer


def spread(values) -> str:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return "—"
    return f"中位 {np.median(v):.3f}，99% {np.quantile(v, .99):.3f}，最大 {v.max():.3f}"


def first(steer, t0, s):
    grid = np.round(np.arange(t0 - BEFORE + .01, t0 + AFTER + 1e-9, .01), 3)
    times = np.array([t for t, _ in steer])
    values = np.array([v for _, v in steer], float)
    k = np.searchsorted(times, grid, side="right") - 1
    current = np.where(k >= 0, values[np.clip(k, 0, None)], np.nan)
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(current * s >= 1 - 1e-9)
    return float(grid[hit[0]] - t0) if len(hit) else math.inf


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("onsets", type=Path)
    a.add_argument("runs", nargs="+", metavar="NAME=FOLDER")
    a.add_argument("--video", default="29415_2")
    a.add_argument("--warmup", type=float, default=10.)
    args = a.parse_args()
    runs = [(name, *load_run(Path(folder))) for name, folder in (item.split("=", 1) for item in args.runs)]
    with args.full.open("rb") as stream:
        replay = {r["frame"]: r for r in pickle.load(stream)["videos"][args.video]["records"]}
    frames0 = runs[0][1]
    t_first = min(num(r["t"]) for r in frames0.values())
    t_last = max(num(r["t"]) for r in frames0.values())
    print(f"{args.video} {t_first:.2f}–{t_last:.2f} s；与全片回放的比较、原车开始转弯从 {t_first + args.warmup:.2f} s 起")

    print("\n## 逐帧：建议角 angle_deg 与滤波目标 filter_target_deg（度，方向盘）\n")
    for name, frames, _ in runs[1:]:
        common = sorted(set(frames) & set(frames0))
        d_angle = [abs(num(frames[k]["angle_deg"]) - num(frames0[k]["angle_deg"])) for k in common]
        d_filt = [abs(num(frames[k]["filter_target_deg"]) - num(frames0[k]["filter_target_deg"])) for k in common]
        same_valid = sum(frames[k]["valid"] == frames0[k]["valid"] for k in common)
        print(f"- {name} 与 {runs[0][0]}：{len(common)} 帧；有效与否相同 {same_valid}；|Δ建议角| {spread(d_angle)}；"
              f"|Δ滤波目标| {spread(d_filt)}")
    for name, frames, _ in runs:
        keys = [k for k in sorted(frames) if num(frames[k]["t"]) >= t_first + args.warmup and k in replay]
        both = [k for k in keys if frames[k]["valid"] == "True" and replay[k]["valid"]
                and frames[k]["kind"] == replay[k]["kind"] == "suggested"]
        validity = sum((frames[k]["valid"] == "True") == bool(replay[k]["valid"]) for k in keys)

        def d_filt(k):
            return abs(num(frames[k]["filter_target_deg"]) - (math.nan if replay[k]["filt"] is None else replay[k]["filt"]))

        d_angle = [abs(num(frames[k]["angle_deg"]) - replay[k]["angle_deg"]) for k in both]
        print(f"- {name} 与全片回放：{len(keys)} 帧，有效与否相同 {validity}，两边都有建议角 {len(both)}；"
              f"|Δ建议角| {spread(d_angle)}；|Δ滤波目标| {spread([d_filt(k) for k in both])}")
        parts, lo = [], t_first + args.warmup
        while lo < t_last:
            sel = [d_filt(k) for k in both if lo <= num(frames[k]["t"]) < lo + 10.]
            sel = [x for x in sel if math.isfinite(x)]
            if sel:
                parts.append(f"{lo:.0f}–{min(lo + 10., t_last):.0f} s 中位 {np.median(sel):.2f}、最大 {max(sel):.2f}")
            lo += 10.
        print("  按 10 s 分段的 |Δ滤波目标|（度）：" + "；".join(parts))

    print("\n## 逐帧：交给车辆的转向目标（单位）\n")
    for name, frames, _ in runs:
        rows = [r for r in frames.values() if r["steer_target_units"] != ""]
        same = {key: sum(abs(num(r["steer_target_units"]) - num(r[key])) <= 2e-6 for r in rows)
                for key in ("expected_filtered", "expected_shown")}
        print(f"- {name}：{len(rows)} 帧有转向目标；与按滤波目标换算相同 {same['expected_filtered']} 帧，"
              f"与按显示角换算相同 {same['expected_shown']} 帧")

    with args.onsets.open(encoding="utf-8-sig") as stream:
        events = [r for r in csv.DictReader(stream) if r["video"] == args.video
                  and t_first + args.warmup <= float(r["t"]) <= t_last - AFTER]
    print("\n## 原车开始转弯 → 转向指令到达同侧 1 个单位（s，相对原车开始转弯）\n")
    print("| 原车开始转弯（视频 s） | 方向 | 峰值（单位） | 全片回放：修改前 | 全片回放：修改后 | "
          + " | ".join(f"短段：{name}" for name, _, _ in runs) + " |")
    print("|---:|---|---:|---:|---:|" + "---:|" * len(runs))
    for e in events:
        t0, s = float(e["t"]), (1. if e["side"] == "L" else -1.)
        cells = [f"{first(steer, t0, s):+.2f}" for _, _, steer in runs]
        print(f"| {t0:.2f} | {'左' if s > 0 else '右'} | {float(e['peak']):.2f} | {float(e['before']):+.2f} | "
              f"{float(e['after']):+.2f} | " + " | ".join(cells) + " |")

    print("\n## 转向指令（视频时间 s 与转向值，左正）\n")
    for name, _, steer in runs:
        print(f"- {name}（{len(steer)} 条）：" + "  ".join(f"{t:.2f} {v:+d}" for t, v in steer))


if __name__ == "__main__":
    main()
