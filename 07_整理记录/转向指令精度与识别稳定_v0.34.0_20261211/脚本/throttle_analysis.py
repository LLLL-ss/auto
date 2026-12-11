"""Could the throttle follow the recorded car's speed instead of two fixed values? Analysis only.

  python throttle_analysis.py full.pkl sim.pkl

full.pkl: replay_full.py (per frame: advice state, the recorded car's speed read from the picture).
sim.pkl: steer_sim.py of the shipped configuration (the throttle commands actually sent).

Prints: per advice state, the recorded speed (km/h) distribution while moving; how often the state changes between
CRUISE and SLOW; the throttle commands sent and their share; and the steady speed of the protocol simulator
(vehicle/simulator.py) at the two fixed values -- that simulator's speed is explicitly schematic (not a vehicle model),
so it cannot serve as a throttle-to-speed map.
"""
import math
import pickle
import sys
from collections import Counter

import numpy as np


def simulator_steady_speed(throttle):
    drive = 2. * (254 - throttle) / 114.          # vehicle/simulator.py: acceleration from the throttle value
    return drive / .3                              # DRAG_PER_S = 0.3, brake released


def main():
    full = pickle.load(open(sys.argv[1], "rb"))
    sim = pickle.load(open(sys.argv[2], "rb"))
    speeds, changes, minutes = {}, 0, 0.
    for video, data in full["videos"].items():
        rec = data["records"]
        prev = None
        for r in rec:
            v = r["raw_speed_mps"]
            if v is not None and v > .2:
                speeds.setdefault(r["advice"], []).append(v * 3.6)
            if prev in ("CRUISE", "SLOW") and r["advice"] in ("CRUISE", "SLOW") and r["advice"] != prev:
                changes += 1
            prev = r["advice"]
        minutes += (rec[-1]["t"] - rec[0]["t"]) / 60.
    print("## 各行驶建议下原车的画面车速（km/h，行驶中）\n")
    print("| 建议 | 帧数 | 10% | 中位 | 90% |\n|---|---:|---:|---:|---:|")
    for state, v in sorted(speeds.items(), key=lambda x: -len(x[1])):
        v = np.array(v)
        print(f"| {state} | {len(v)} | {np.quantile(v, .1):.0f} | {np.median(v):.0f} | {np.quantile(v, .9):.0f} |")
    print(f"\nCRUISE↔SLOW 切换：{changes} 次，{changes / minutes:.2f} 次/分钟（{minutes:.1f} 分钟）")
    counter, total = Counter(), 0
    for s in sim["videos"].values():
        for _, text, _ in s["sent"]:
            if text.startswith("AT+Y"):
                counter[text] += 1
            total += 1
    print(f"\n## 实际发出的油门指令（四段，模拟车辆回放）\n\n共 {sum(counter.values())} 条（全部指令 {total} 条）："
          + "，".join(f"{k} {v}" for k, v in counter.most_common()))
    print("\n## 协议模拟车辆在两个固定值下的稳态示意车速（simulator.py 注明“不对应任何实车参数”）\n")
    for name, value in (("cruise", 185), ("slow", 215), ("floor", 150)):
        print(f"- {name} AT+Y{value}：{simulator_steady_speed(value) * 3.6:.1f} km/h")


if __name__ == "__main__":
    main()
