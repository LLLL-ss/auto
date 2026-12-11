"""Audit exact observations and summarize one-pass same-window comparisons."""
from __future__ import annotations

from dataclasses import fields
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import platform
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
from ruralav.types import RoadGeometry

RECORD = PROJECT.parents[1]/"07_整理记录/转向响应与实时性_v0.9.0"


def equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def timing(rows):
    # Both recordings profiled local positions 32..63. Exclude that instrumented
    # interval in addition to the initial 16 frames, for both versions.
    selected = [r for k, r in enumerate(rows) if k >= 16 and not 32 <= k <= 63]
    values = np.array([r["timing_ms"]["total_wall"] for r in selected])
    return {"timed_frames": len(selected), "p50_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(np.mean(values))}


def main():
    entries = []
    for path in sorted((RECORD/"baseline_v080").glob("*/frames.json")):
        after = RECORD/"release_v090"/path.parent.name
        a, b = [json.loads(p.read_text(encoding="utf-8")) for p in [path, after/"frames.json"]]
        old, new = [pickle.loads(p.read_bytes()) for p in [path.parent/"observations.pkl", after/"observations.pkl"]]
        assert len(a) == len(b) == len(old["rows"]) == len(new["rows"])
        road_differences, motion_differences, reference_differences = [], [], []
        for x, y, oa, ob in zip(a, b, old["rows"], new["rows"]):
            assert x["frame"] == y["frame"] == oa[0] == ob[0]
            if not all(equal(getattr(oa[2], f.name), getattr(ob[2], f.name)) for f in fields(RoadGeometry)):
                road_differences.append(x["frame"])
            measured = ["valid", "yaw_rate_deg_s", "confidence", "n_tracks", "n_inliers", "sd_rate_deg_s", "points_px", "flow_px"]
            if not all(equal(getattr(oa[3], k), getattr(ob[3], k)) for k in measured):
                motion_differences.append(x["frame"])
            if not all(equal(x[k], y[k]) for k in ["reference_valid", "reference_reason", "path_reference", "preview_raw", "wheel_reference_valid"]):
                reference_differences.append(x["frame"])
        entry = {"case": path.parent.name, "frames": len(a), "baseline": timing(a), "optimized": timing(b),
                 "road_differences": road_differences, "motion_measurement_differences": motion_differences,
                 "path_reference_differences": reference_differences,
                 "reference_valid": sum(r["reference_valid"] for r in b),
                 "wheel_reference_valid": sum(r["wheel_reference_valid"] for r in b),
                 "state_changed_frames": [x["frame"] for x,y in zip(a,b) if x["direction"] != y["direction"]]}
        entry["p50_reduction_percent"] = 100*(1-entry["optimized"]["p50_ms"]/entry["baseline"]["p50_ms"])
        entries.append(entry)
    assert all(not e[k] for e in entries for k in ["road_differences", "motion_measurement_differences", "path_reference_differences"])
    before, after = [json.loads((RECORD/tag/"云E29415_1_384/frames.json").read_text(encoding="utf-8"))
                     for tag in ["baseline_v080", "release_v090"]]
    release = [next(r for r in rows if r["frame"] >= 650 and r["direction"] == "straight") for rows in [before, after]]
    target = [next(r for r in rows if r["frame"] == 667) for rows in [before, after]]
    report = {"scope": "single-pass development diagnostics, four existing recordings, five chosen windows; no CAN/IMU truth",
              "timing_protocol": "same frame windows, default GPU settings, decode+pipeline+render+BEV wall clock; discard first 16 and profiled positions 32..63; initialization excluded; no repeated-trial CI",
              "frames": sum(e["frames"] for e in entries), "cases": entries,
              "turn_release": {"baseline_frame": release[0]["frame"], "optimized_frame": release[1]["frame"],
                               "earlier_video_s": release[0]["t_s"]-release[1]["t_s"],
                               "screenshot_frame": 667, "baseline_state": target[0]["direction"],
                               "optimized_state": target[1]["direction"],
                               "raw_yaw_rate_deg_s": target[1]["observation"]["raw_rate"],
                               "filtered_yaw_rate_deg_s": target[1]["yaw_rate"]},
              "real_wheel_accuracy_measured": False, "model_retrained": False}
    (RECORD/"比较结果.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (RECORD/"同帧耗时对照.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "frames", "timed_frames", "baseline_p50_ms", "optimized_p50_ms", "baseline_p95_ms", "optimized_p95_ms", "p50_reduction_percent", "reference_valid"])
        for e in entries:
            writer.writerow([e["case"], e["frames"], e["optimized"]["timed_frames"], e["baseline"]["p50_ms"], e["optimized"]["p50_ms"],
                             e["baseline"]["p95_ms"], e["optimized"]["p95_ms"], e["p50_reduction_percent"], e["reference_valid"]])
    import torch
    import cv2
    provenance = {"date": "2026-11-07", "python": platform.python_version(), "torch": torch.__version__,
                  "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0), "source_videos": []}
    for video in sorted((PROJECT.parents[1]/"02_原始数据/行车录像").glob("*.mp4")):
        h = hashlib.sha256()
        with video.open("rb") as handle:
            for block in iter(lambda: handle.read(4*1024*1024), b""):
                h.update(block)
        provenance["source_videos"].append({"file": video.name, "bytes": video.stat().st_size, "sha256": h.hexdigest()})
    (RECORD/"实验数据来源.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    labels = [e["case"].replace("_", " / ") for e in entries]
    yy = np.arange(len(entries))
    ax.barh(yy-.18, [e["baseline"]["p50_ms"] for e in entries], .34, label="v0.8.0", color="#8e9cac")
    ax.barh(yy+.18, [e["optimized"]["p50_ms"] for e in entries], .34, label="v0.9.0", color="#237fb5")
    ax.set(yticks=yy, yticklabels=labels, xlabel="预热后单帧总耗时中位数 / ms", title="同设备、同帧窗口；含解码、处理与绘制")
    ax.invert_yaxis(); ax.legend(); ax.grid(axis="x", alpha=.2)
    fig.savefig(RECORD/"耗时对照.png", dpi=180); fig.savefig(RECORD/"耗时对照.svg"); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    for label, rows, color in [("v0.8.0",before,"#8e9cac"), ("v0.9.0",after,"#237fb5")]:
        selected = [r for r in rows if 640 <= r["frame"] <= 704]
        axes[0].plot([r["frame"] for r in selected], [r["event_angle"] for r in selected], label=label, color=color)
    selected = [r for r in after if 640 <= r["frame"] <= 704]
    axes[1].plot([r["frame"] for r in selected], [r["observation"].get("raw_rate", np.nan) for r in selected], label="当前原始偏航速度", color="#dc8a22")
    axes[1].plot([r["frame"] for r in selected], [r["yaw_rate"] for r in selected], label="显示低通后的偏航速度", color="#237fb5")
    axes[0].set(ylabel="本次累计偏航 / °", title="状态回正确认提前；累计偏航归零不属于前轮角指令")
    axes[1].set(xlabel="原录像帧号（云E29415_1）", ylabel="当前偏航速度 / (°/s)")
    for ax in axes:
        ax.axvline(667, color="#4d9b56", linestyle=":", alpha=.8)
        ax.grid(alpha=.2); ax.legend(fontsize=9)
    fig.savefig(RECORD/"回正确认对照.png", dpi=180); fig.savefig(RECORD/"回正确认对照.svg"); plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
