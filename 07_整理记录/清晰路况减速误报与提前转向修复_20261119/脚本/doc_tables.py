"""Markdown tables for the scheme document, taken from the output files of final_eval.ps1 (no number is typed by hand).

  python doc_tables.py --dir final            -> final\tables.json and final\tables.md (the same blocks, for reading)

Blocks: ADVICE_INTRO, ADVICE_CAUSES, ADVICE_VIDEOS, ADVICE_STATES, ADVICE_SAME (summary_table.py);
        STEER (steer_eval.txt), OPPOSITE (opposite.txt), BANNER (banner_by_turn.txt), JUMP (seek_base/cand.txt),
        CORRIDOR (corridor_acc_base.txt).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import summary_table


def text(path):
    return path.read_text(encoding="utf-8-sig").splitlines()


def advice(folder):
    out = io.StringIO()
    argv = sys.argv
    sys.argv = ["summary_table.py", "--dir", str(folder)]
    try:
        with contextlib.redirect_stdout(out):
            summary_table.main()
    finally:
        sys.argv = argv
    blocks = [b.strip("\n") for b in out.getvalue().split("\n\n") if b.strip()]
    assert len(blocks) == 5, len(blocks)
    return dict(zip(("ADVICE_INTRO", "ADVICE_CAUSES", "ADVICE_VIDEOS", "ADVICE_STATES", "ADVICE_SAME"), blocks))


def steer(folder):
    rows = {}
    for line in text(folder / "steer_eval.txt"):
        t = line.split()
        if len(t) == 10 and t[0] in ("steer_base", "steer_cand"):
            rows[t[0][6:]] = t[1:]
    b, c = rows["base"], rows["cand"]

    def cell(value):
        share, episodes = value.split("/")
        return f"{share}% / {episodes} 段"

    names = ("未到弯道先显示转向（车在直行，显示 ≥6°，1–5 秒后才向该侧转）",
             "无依据的转向（同上，但之后并没有向该侧转）",
             "已在转弯却仍显示直行（实际 ≥10° 持续 0.5 秒，建议 <3°）",
             "同上，自实际 ≥6° 起算（含界面有意显示为直行的缓弯）")
    lines = ["| 指标（占有建议帧的比例 / 段数） | 修改前 | 修改后 |", "|---|---:|---:|"]
    lines += [f"| {name} | {cell(b[k])} | {cell(c[k])} |" for k, name in enumerate(names)]
    lines.append(f"| 弯道附近建议角与实际行驶角之差的平均：对当时 / 0.5 秒后 / 1 秒后的实际角 | "
                 f"{b[4]}° / {b[5]}° / {b[6]}° | {c[4]}° / {c[5]}° / {c[6]}° |")
    lines.append(f"| “转向置信度低”提示条占有建议帧的比例 | {b[7]} | {c[7]} |")
    lines.append(f"| 没有转向建议的帧 | {b[8]} | {c[8]} |")
    return {"STEER": "\n".join(lines)}


def opposite(folder):
    rows = {}
    for line in text(folder / "opposite.txt"):
        t = line.replace("|", " ").split()
        if len(t) == 15 and t[1] == "ALL":
            rows[t[0][6:]] = t
    lines = ["| 情形（帧 / 段） | 修改前 | 修改后 |", "|---|---:|---:|"]
    for name, k in (("建议 ≥6° 而实际正向另一侧转 ≥6°", 3), ("其中建议 ≥20°（旧方向的大角度没有退掉）", 7),
                    ("实际在转弯（≥6°）而界面暂不给建议", 11)):
        lines.append(f"| {name} | {rows['base'][k]} / {rows['base'][k+2]} | {rows['cand'][k]} / {rows['cand'][k+2]} |")
    return {"OPPOSITE": "\n".join(lines), "OPPOSITE_FRAMES": rows["base"][2]}


def banner(folder):
    pattern = re.compile(r"^\s+(straight <5|gentle 5-20|bend 20-60|sharp >60|no driven angle)\s+(\d+) frames \(\s*([\d.]+)%\)"
                         r"\s+banner on\s+([\d.]+)%\s+begins\s+(\d+) times")
    names = {"straight <5": "直行（实际 <5°）", "gentle 5-20": "缓弯（5–20°）", "bend 20-60": "弯道（20–60°）",
             "sharp >60": "急弯（>60°）", "no driven angle": "实际角未知"}
    rows, which = {}, None
    for line in text(folder / "banner_by_turn.txt"):
        if line.startswith("steer_"):
            which = line.split(":")[0][6:]
        m = pattern.match(line)
        if m and which:
            rows[which, m.group(1)] = m.groups()[1:]
    lines = ["| 实际行驶状态 | 帧数（修改后） | 提示条占比：修改前 | 修改后 | 提示条出现次数：修改前 | 修改后 |", "|---|---:|---:|---:|---:|---:|"]
    total = [0, 0]
    for key, name in names.items():
        b, c = rows["base", key], rows["cand", key]
        total[0] += int(b[3])
        total[1] += int(c[3])
        lines.append(f"| {name} | {c[0]} | {b[2]}% | {c[2]}% | {b[3]} | {c[3]} |")
    lines.append(f"| 合计 | | | | {total[0]} | {total[1]} |")
    return {"BANNER": "\n".join(lines)}


def jump(folder):
    pattern = re.compile(r"^(\d{5}_\d)\s+(\d+)\s+(\d+) \(\s*[\d.]+%\)\s+(\d+) \(\s*[\d.]+%\)\s+(\d+) \(")
    rows = {}
    for which in ("base", "cand"):
        for line in text(folder / f"seek_{which}.txt"):
            m = pattern.match(line)
            if m:
                rows[which, m.group(1)] = [int(v) for v in m.groups()[1:]]
    videos = sorted({v for _, v in rows})
    lines = ["| 视频 | 跳转点 | 跳转后 1 秒内显示 ≥6° 而车在直行：修改前 | 修改后 | 车在转弯（≥10°）而 1 秒后仍无建议或 <3°：修改前 | 修改后 |",
             "|---|---:|---:|---:|---:|---:|"]
    total = {w: [0, 0, 0] for w in ("base", "cand")}
    for v in videos:
        b, c = rows["base", v], rows["cand", v]
        if b[0] != c[0]:
            print(f"WARNING {v}: {b[0]} jump targets before, {c[0]} after (not the same frames)")
        for w, r in (("base", b), ("cand", c)):
            total[w] = [x+y for x, y in zip(total[w], r[:3])]
        lines.append(f"| 云E{v} | {b[0]} | {b[1]} | {c[1]} | {b[2]} | {c[2]} |")
    b, c = total["base"], total["cand"]
    lines.append(f"| 合计 | {b[0]} | {b[1]}（{100.*b[1]/b[0]:.1f}%） | {c[1]}（{100.*c[1]/c[0]:.1f}%） | {b[2]} | {c[2]} |")
    return {"JUMP": "\n".join(lines)}


def corridor(folder):
    lines = ["| 视频 | 行驶状态 | 12 m | 16 m | 20 m | 24 m |", "|---|---|---:|---:|---:|---:|"]
    video = state = None
    for line in text(folder / "corridor_acc_base.txt"):
        if line.startswith("====="):
            video = line.split()[1].rstrip(":")
        elif line.strip() in ("steady", "changing"):
            state = {"steady": "转向稳定", "changing": "转向在变化"}[line.strip()]
        elif line.strip().startswith("corridor "):
            cells = re.findall(r"([\d.]+)/\s*([\d.]+) n=", line)
            assert len(cells) == 4, line
            lines.append(f"| {'四段合计' if video == 'ALL' else '云E'+video} | {state} | " + " | ".join(f"{m} / {p}" for m, p in cells) + " |")
    return {"CORRIDOR": "\n".join(lines)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", type=Path, required=True)
    args = a.parse_args()
    blocks = {}
    for part in (advice, steer, opposite, banner, jump, corridor):
        blocks.update(part(args.dir))
    (args.dir / "tables.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.dir / "tables.md").write_text("\n\n".join(f"<!-- {k} -->\n{v}" for k, v in blocks.items())+"\n", encoding="utf-8")
    print(f"{len(blocks)} blocks: " + ", ".join(blocks))


if __name__ == "__main__":
    main()
