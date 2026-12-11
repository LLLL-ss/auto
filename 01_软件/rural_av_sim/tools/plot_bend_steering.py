"""Small multiples: steering suggestion through one bend per video, previous vs current version.

Usage: python tools/plot_bend_steering.py --before <replay csv dir> --after <replay csv dir> --out <png>
       [--bends 云E29415_1:2130:2340,...]
The grey line is the angle implied by the measured yaw rate and speed (1 s median,
same bicycle model and reference parameters). It is a reference, not a ground truth.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT = "云E29415_1:2120:2345,云E29415_2:7610:7850,云E29729_1:11700:11990,云E29729_2:1710:2020"
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bends", default=DEFAULT)
    parser.add_argument("--labels", default="修改前 v0.20.0,修改后 v0.21.0")
    args = parser.parse_args()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    bends = [b.split(":") for b in args.bends.split(",")]
    before_label, after_label = args.labels.split(",")
    figure, axes = plt.subplots(len(bends), 1, figsize=(11, 2.9*len(bends)), facecolor=SURFACE)
    for axis, (video, start, end) in zip(axes, bends):
        start, end = int(start), int(end)
        frames = {}
        for key, folder in (("before", args.before), ("after", args.after)):
            df = pd.read_csv(folder/f"{video}.csv", encoding="utf-8-sig").set_index("frame")
            for column in ("steer_deg", "kin_deg"):
                df[column] = pd.to_numeric(df[column], errors="coerce")
            frames[key] = df
        after = frames["after"]
        reference = after.kin_deg.rolling(17, center=True, min_periods=5).median().loc[start:end]
        t = after.t_s.loc[start:end]
        axis.set_facecolor(SURFACE)
        axis.plot(t, reference, color="#9a9992", lw=1.5, ls=(0, (4, 3)), label="实测偏航与车速对应的转角（参考，非真值）")
        axis.plot(t, frames["before"].steer_deg.loc[start:end], color=ORANGE, lw=2, label=before_label)
        axis.plot(t, after.steer_deg.loc[start:end], color=BLUE, lw=2, label=after_label)
        axis.axhline(0, color=MUTED, lw=.8)
        axis.grid(axis="y", color=GRID, lw=.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        minutes = f"{int(t.iloc[0]//60)}分{int(t.iloc[0]%60):02d}秒"
        axis.set_title(f"{video}  第{start}–{end}帧（{minutes}起）", loc="left", fontsize=11, color=INK)
        axis.set_ylabel("方向盘建议转角（度，左正右负）", fontsize=9, color=MUTED)
    axes[-1].set_xlabel("录像时间（秒）", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, .995))
    figure.tight_layout(rect=(0, 0, 1, .97))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name("_plot_tmp.png")
    figure.savefig(tmp, dpi=110, facecolor=SURFACE)
    args.out.write_bytes(tmp.read_bytes())
    tmp.unlink()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
