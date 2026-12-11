"""Render a reproducible synthetic-validation figure; no vehicle accuracy claim."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]/"07_整理记录/转向稳定与论文依据_v0.8.0"


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
    with (ROOT/"synthetic_frames.csv").open(encoding="utf-8-sig",newline="") as handle:
        rows = list(csv.DictReader(handle))
    t = np.array([float(r["t_s"]) for r in rows])
    data = {k:np.array([float(r[k]) for r in rows]) for k in ["raw","truth_deg","v0.7.1","v0.8.0"]}
    colors = {"raw":"#bbc3cf","truth_deg":"#222222","v0.7.1":"#d77020","v0.8.0":"#087eaa"}
    names = {"raw":"Unfiltered target","truth_deg":"Analytical truth","v0.7.1":"v0.7.1 baseline","v0.8.0":"v0.8.0 reference"}
    fig,axes = plt.subplots(3,1,figsize=(11,8),sharex=True,layout="constrained")
    for k,values in data.items(): axes[0].plot(t,values,color=colors[k],label=names[k],linewidth=.7 if k=="raw" else 1.5)
    for k in ["v0.7.1","v0.8.0"]:
        axes[1].plot(t,data[k]-data["truth_deg"],color=colors[k],linewidth=1.1)
        axes[2].plot(t[2:],np.diff(data[k],n=2)*16**2,color=colors[k],linewidth=1.)
    for ax in axes:
        ax.grid(alpha=.2); ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Reference angle (deg)")
    axes[1].set_ylabel("Tracking error (deg)")
    axes[2].set_ylabel("Angular acceleration (deg/s2)")
    axes[2].set_xlabel("Video time (s)")
    axes[2].axhline(180,color="#666666",linestyle="--",linewidth=.7)
    axes[2].axhline(-180,color="#666666",linestyle="--",linewidth=.7)
    axes[0].legend(ncol=4,loc="upper center",fontsize=8)
    fig.suptitle("Synthetic steering-reference validation (not real-vehicle accuracy)")
    fig.savefig(ROOT/"synthetic_comparison.png",dpi=190)
    fig.savefig(ROOT/"synthetic_comparison.svg")
    (ROOT/"图注_合成验证.txt").write_text("合成几何场景中的参考角、误差与二阶差分。固定种子20261107，16fps；参数由开发场景选择。虚线为180°/s²工程限值。不是实车转角真值或最终测试集结果。原始数据synthetic_frames.csv，另见45组合成留出检验。",encoding="utf-8")


if __name__ == "__main__": main()
