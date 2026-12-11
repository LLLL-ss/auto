"""Advice before and after as Markdown tables, from the two replays of final_eval.ps1.

  python summary_table.py --dir final > final\summary_advice.md

Table 1: per cause of the advice, pooled over the videos: frames (share of all frames) and episodes.
Table 2: per video: the low road confidence advice, the lost road advice, and advice changes per minute.
Table 3: share of each advice state.
An episode is a run of consecutive frames with one (state, cause). The cause is fsm_replay.kind(state, reason).
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

import fsm_replay as replay

FPS = 16.


def runs(labels):
    start = 0
    for k in range(1, len(labels)+1):
        if k == len(labels) or labels[k] != labels[start]:
            yield labels[start], start, k-start
            start = k


def per_kind(result):
    frames, episodes = Counter(), Counter()
    for label, _, length in runs([replay.kind(state, why) for state, why in result]):
        frames[label] += length
        episodes[label] += 1
    return frames, episodes


def changes(result):
    return sum(1 for _ in runs([state for state, _ in result]))-1


def cell(frames, episodes, total):
    return f"{frames} 帧（{100.*frames/max(1, total):.2f}%）/ {episodes} 段"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", type=Path, required=True)
    args = a.parse_args()
    data = {}
    for name in ("base", "cand"):
        with (args.dir / f"fsm_{name}.pkl").open("rb") as stream:
            data[name] = pickle.load(stream)
    videos = [v for v in data["base"] if v in data["cand"]]
    length = {v: min(len(data["base"][v]["result"]), len(data["cand"][v]["result"])) for v in videos}
    total = sum(length.values())
    result = {name: {v: data[name][v]["result"][:length[v]] for v in videos} for name in data}
    differs = sum(x != y for v in videos for x, y in zip(result["base"][v], data["base"][v]["cached"][:length[v]]))
    print(f"视频 {len(videos)} 段，共 {total} 帧（" + "、".join(f"{v} {length[v]}" for v in videos) + "）。")
    print(f"修改前的回放与缓存时软件当场给出的建议不一致的帧：{differs}。")

    pooled = {}
    each = {}
    for name in data:
        frames, episodes = Counter(), Counter()
        for v in videos:
            f, e = per_kind(result[name][v])
            each[name, v] = (f, e)
            frames.update(f)
            episodes.update(e)
        pooled[name] = (frames, episodes)
    kinds = sorted((set(pooled["base"][0]) | set(pooled["cand"][0]))-{"CRUISE"},
                   key=lambda k: -(pooled["base"][0][k]+pooled["cand"][0][k]))
    print("\n| 建议：原因 | 修改前 | 修改后 |\n|---|---:|---:|")
    for k in kinds:
        print(f"| {k} | {cell(pooled['base'][0][k], pooled['base'][1][k], total)} | "
              f"{cell(pooled['cand'][0][k], pooled['cand'][1][k], total)} |")

    print("\n| 视频 | 帧数 | 道路置信度低→减速：修改前 | 修改后 | 道路依据不足：修改前 | 修改后 | 建议切换（次/分钟）修改前 | 修改后 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    low = next((k for k in kinds if k.startswith("SLOW") and "置信度" in k), "SLOW:道路置信度")
    lost = [k for k in kinds if k.startswith("LOST")]
    rate = {name: {v: changes(result[name][v])/(length[v]/FPS/60.) for v in videos} for name in data}
    for v in videos:
        cells = []
        for name in ("base", "cand"):
            f, e = each[name, v]
            cells.append((cell(f[low], e[low], length[v]),
                          cell(sum(f[k] for k in lost), sum(e[k] for k in lost), length[v]), f"{rate[name][v]:.1f}"))
        print(f"| 云E{v} | {length[v]} | {cells[0][0]} | {cells[1][0]} | {cells[0][1]} | {cells[1][1]} | {cells[0][2]} | {cells[1][2]} |")
    cells = []
    for name in ("base", "cand"):
        f, e = pooled[name]
        every = sum(changes(result[name][v]) for v in videos)/(total/FPS/60.)
        cells.append((cell(f[low], e[low], total), cell(sum(f[k] for k in lost), sum(e[k] for k in lost), total), f"{every:.1f}"))
    print(f"| 合计 | {total} | {cells[0][0]} | {cells[1][0]} | {cells[0][1]} | {cells[1][1]} | {cells[0][2]} | {cells[1][2]} |")

    states = {name: Counter(state for v in videos for state, _ in result[name][v]) for name in data}
    order = sorted(set(states["base"]) | set(states["cand"]), key=lambda s: -states["base"][s])
    print("\n| 建议状态 | 修改前 | 修改后 |\n|---|---:|---:|")
    for s in order:
        print(f"| {s} | {states['base'][s]} 帧（{100.*states['base'][s]/total:.2f}%） | {states['cand'][s]} 帧（{100.*states['cand'][s]/total:.2f}%） |")
    same = sum(x[0] == y[0] for v in videos for x, y in zip(result["base"][v], result["cand"][v]))
    print(f"\n前后建议状态相同的帧：{same}（{100.*same/total:.2f}%）。")


if __name__ == "__main__":
    main()
