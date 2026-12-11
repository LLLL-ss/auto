"""Before/after table of the vehicle steering on the four recordings, against the recorded car.

  python final_compare.py full.pkl NAME=sim.pkl [NAME=sim.pkl ...] [--per-video]

full.pkl: replay_full.py; sim.pkl: simulate_v0326.py. Each run is scored with score() of proto.py (the same figures
as the offline trials): see the column titles. Reference: the steering the recorded car really used, from the yaw
rate measured in the picture and the speed (turn_onset.py); an estimate, not a sensor.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto  # noqa: E402

HEAD = ("| 方案 | 最佳对齐滞后（四段，s） | |指令−原车| 平均 | 弯道里没转 | 直道上转了 | 原车开始转弯→指令到1单位：中位/90% | "
        "轻弯：中位/90%/6 s内没有 | 急弯到峰值80%：中位/90%（次数） | 转向指令/分钟 | 打回原值 1/2/3 s 内 | "
        "原车转 7.5–11° 时没转 | 提前转（3 s内原车才转）：段/总时长 | 原车没转却转了：段/总时长 | "
        "出弯：原车回正→指令回正 中位/90%（次数） |")
RULE = "|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("full", type=Path)
    a.add_argument("runs", nargs="+", metavar="NAME=SIM_PKL")
    a.add_argument("--per-video", action="store_true")
    args = a.parse_args()
    with args.full.open("rb") as stream:
        full = pickle.load(stream)["videos"]
    runs = []
    for item in args.runs:
        name, path = item.split("=", 1)
        with open(path, "rb") as stream:
            run = pickle.load(stream)
        runs.append((name, run))
        violations = sum(len(v["violations"]) for v in run["videos"].values())
        warnings = sum(len(v["warnings"]) for v in run["videos"].values())
        commands = sum(len(v["sent"]) for v in run["videos"].values())
        print(f"{name}: ruralav {run['version']} {' '.join(run['sets'])}; {commands} commands; protocol check "
              f"{violations} violations, {warnings} warnings")
    print("\n### 四段合计\n")
    print(HEAD)
    print(RULE)
    for name, run in runs:
        print(proto.score(name, full, run["videos"]), flush=True)
    if args.per_video:
        for video in full:
            print(f"\n### {video}\n")
            print(HEAD)
            print(RULE)
            for name, run in runs:
                print(proto.score(name, {video: full[video]}, {video: run["videos"][video]}), flush=True)


if __name__ == "__main__":
    main()
