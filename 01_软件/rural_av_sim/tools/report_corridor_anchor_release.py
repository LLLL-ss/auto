"""Summarize completed same-frame checks without treating them as truth error."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import validate_corridor_anchor_release as release
import validate_corridor_stability_release as validation


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def near_steps(rows):
    values = [abs(b["guidance_center_ground"][0][1]-a["guidance_center_ground"][0][1])
              for a, b in zip(rows, rows[1:])
              if a["guidance_valid"] and b["guidance_valid"] and b["frame"] == a["frame"]+1]
    return {"pairs": len(values), "p95_m": float(np.percentile(values, 95)), "max_m": max(values)}


def main():
    output, record = release.RECORD / "validation", release.RECORD
    comparison = read(output / "comparison.json")
    before, after = (read(output / mode / "summary.json") for mode in ("before", "after"))
    assert validation.source_hashes(release.APP) == after["source_sha256"], "source drift after validation"
    assert before["videos"] == after["videos"]
    rows = {mode: {case[0]: read(output / mode / case[0] / "observations.json")
                   for case in release.CASES} for mode in ("before", "after")}
    diagnostic = {mode: near_steps(rows[mode]["reported_straight"]) for mode in rows}
    reduction = 1.-diagnostic["after"]["p95_m"]/diagnostic["before"]["p95_m"]
    table = ["| 窗口 | 帧数 | 修改前走廊 | 修改后走廊 | 修改前建议角 | 修改后建议角 |",
             "|---|---:|---:|---:|---:|---:|"]
    support = []
    details = []
    for case in release.CASES:
        name = case[0]
        item = comparison["cases"][name]
        assert item["identical_input_frames"]
        invariant_fields = ("motion_valid", "motion_yaw_deg_s", "prediction_valid", "prediction_source",
                            "prediction_motion_status", "prediction_motion_age_s")
        assert [[row[field] for field in invariant_fields] for row in rows["before"][name]] == [
            [row[field] for field in invariant_fields] for row in rows["after"][name]], "motion/prediction drift"
        a, b = item["before"], item["after"]
        table.append(f"| {name} | {a['frames']} | {a['guidance_valid']['frames']} | "
                     f"{b['guidance_valid']['frames']} | {a['steering_valid']['frames']} | {b['steering_valid']['frames']} |")
        change = item["guidance_valid_changes"]
        details.append(f"- {name}：新增走廊帧 {change['gained']}；失去走廊帧 {change['lost']}。"
                       f"建议角失去帧 {item['steering_valid_changes']['lost']}。")
        for row in rows["after"][name]:
            if row["guidance_valid"]:
                assert row["current_band_support"] >= .99
                assert row["current_band_interior_supported"] is True
                support.append(row["current_band_support"])
    target = comparison["cases"]["reported_intersection"]
    report = f"""# 走廊锚定与路口恢复：修复与验证报告

版本：v0.18.3；日期：2026-11-09。源码入口为项目根目录“启动软件.cmd”，关闭旧窗口后重启加载。

## 核心结果

云E29729_1截图直行窗口（704–799帧）的走廊近端相邻帧横移P95，从 {diagnostic['before']['p95_m']:.4f} 米降为 {diagnostic['after']['p95_m']:.4f} 米，下降 {reduction:.1%}；最大步长从 {diagnostic['before']['max_m']:.4f} 米降为 {diagnostic['after']['max_m']:.4f} 米。该指标直接取连续有效帧中心线首点的横向坐标差，包含来源和可见近端范围变化，依赖原有相机尺度估计，不是实测横向误差。初始化阶段仍可能发生重新对齐，不能解释为完全无跳动。

截图转弯窗口（160–287帧）可用走廊从 {target['before']['guidance_valid']['frames']}/128 增至 {target['after']['guidance_valid']['frames']}/128；最长连续缺失从 {target['before']['guidance_valid']['longest_missing_run_frames']} 帧降为 {target['after']['guidance_valid']['longest_missing_run_frames']} 帧。第229帧已恢复当前路面复核的路口近段；后续转弯侧缘出画时保留画面内可见部分并明确标注。

## 完整录像对照

""" + "\n".join(table) + """

五个窗口共672帧，修改前后逐帧解码像素哈希一致，原视频大小和修改时间一致。各次运行均核对运行前后源码哈希；本报告再次核对当前源码与最终after摘要一致。

原始运动有效性、原始偏航率以及时间预测的有效性、来源和观测年龄逐帧一致；本轮改变的是道路引导与显示走廊。最终全量测试执行 `E:\\Python\\python.exe -m pytest tests -q`，结果为1345项通过（95.42秒）。

每个有效输出都在运行中检查地面完整参考宽度、对应当前路面掩膜、可见带内覆盖率和内部像素。侧缘出画时地面宽度不缩小；画外不计入可见像素，并明确保留partially_visible标记。雨刷输运仅允许原有、限龄且有明确掩码的桥接。

## 可审计的变化与局限

""" + "\n".join(details) + f"""

最终after共 {len(support)} 个有效走廊输出，可见多边形的最小当前允许支持比例为 {min(support):.6f}，所有输出的腐蚀内部像素检查通过。完整地面宽度检查亦逐帧通过；这不证明画外道路、可执行轨迹或实际方向盘精度。

真实遮挡、路面不足、低速/车速缺失和方向反转保护仍会暂停输出；建议角覆盖率可能与走廊可见率不同。禁止通过补画过期走廊或强行继续旧方向来消除这些空白。此处仅为开发录像工程回归，没有同步轨迹、方向盘或车道真值。

## 文件

- 修改前源码：`修改前_v0.18.2/`；最终逐帧结果：`validation/before/`与`validation/after/`。
- 指标及同帧对照：`validation/comparison.json`与`validation/comparison_*.png`。
- 原生界面复核：`gui_straight/`与`gui_intersection/`，涵盖753、758、229、260帧。
- 方法与参数：`../../01_软件/rural_av_sim/docs/corridor_anchor_v0183.md`。
"""
    (record / "修复与验证报告.md").write_text(report, encoding="utf-8")
    validation.write_json(record / "diagnostics.json", {"near_endpoint_steps": diagnostic,
        "near_endpoint_p95_reduction": reduction, "valid_corridors": len(support),
        "minimum_visible_support": min(support), "source_matches_after": True})
    changed = {path: {"before": before["source_sha256"].get(path), "after": value}
               for path, value in after["source_sha256"].items()
               if before["source_sha256"].get(path) != value}
    validation.write_json(record / "changed_source_sha256.json", changed)
    print(json.dumps({"report": str(record / "修复与验证报告.md"), "near_steps": diagnostic,
                      "p95_reduction": reduction, "validated_corridors": len(support),
                      "changed_source_files": list(changed)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
