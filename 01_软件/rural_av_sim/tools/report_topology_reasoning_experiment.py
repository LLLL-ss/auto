"""Publish measured benefits and regressions of the optional geometry ranker."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import validate_corridor_stability_release as validation
from validate_topology_reasoning_release import APP, CASES, RECORD


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = RECORD / "pipeline_validation"
    report = read(root / "comparison.json")
    after = read(root / "after/summary.json")
    assert validation.source_hashes(APP) == after["source_sha256"], "source drift after experiment"
    names = {"reported_intersection": "截图路口", "reported_straight": "截图直行",
             "sharp_control": "急弯对照", "bend_control": "右弯对照",
             "wiper_control": "雨刷对照", "left_holdout": "额外左弯"}
    table = ["| 窗口 | 总帧 | 走廊可用帧：基线→实验 | 最长缺失帧：基线→实验 | 共同有效帧横向变化P95（米） | 流水线耗时P50（毫秒） |",
             "|---|---:|---:|---:|---:|---:|"]
    counts = [0, 0]
    total = 0
    details = []
    supports = []
    for case in CASES:
        name = case[0]
        item = report["cases"][name]
        assert item["identical_input_frames"]
        a, b = item["before"], item["after"]
        aa = item["common_available_geometry_variation"]["before"]["mean_center_lateral_step_m_at_common_distances"]["p95"]
        bb = item["common_available_geometry_variation"]["after"]["mean_center_lateral_step_m_at_common_distances"]["p95"]
        table.append(f"| {names[name]} | {a['frames']} | {a['guidance_valid']['frames']}→{b['guidance_valid']['frames']} | "
                     f"{a['guidance_valid']['longest_missing_run_frames']}→{b['guidance_valid']['longest_missing_run_frames']} | "
                     f"{aa:.4f}→{bb:.4f} | {a['pipeline_ms']['p50']:.1f}→{b['pipeline_ms']['p50']:.1f} |")
        counts[0] += a["guidance_valid"]["frames"]
        counts[1] += b["guidance_valid"]["frames"]
        total += a["frames"]
        rows = {mode: read(root / mode / name / "observations.json") for mode in ("before", "after")}
        config_a, config_b = (read(root / mode / name / "context.json")["config"] for mode in ("before", "after"))
        assert not config_a["road_guidance"].get("topology_reasoning", False)
        assert config_b["road_guidance"]["topology_reasoning"] is True
        config_a["road_guidance"]["topology_reasoning"] = False
        config_b["road_guidance"]["topology_reasoning"] = False
        # Frozen/current defaults have different provenance paths, not different
        # executable settings. Preserve them in context.json but exclude only
        # this explicit metadata field from the parameter equality check.
        config_a.pop("_config_path", None)
        config_b.pop("_config_path", None)
        assert config_a == config_b, (name, "configuration differs beyond experimental toggle")
        unchanged_fields = ("input_sha256", "road_status", "road_confidence", "wiper_active",
            "motion_valid", "motion_yaw_deg_s", "prediction_valid", "prediction_source",
            "prediction_motion_status", "prediction_motion_age_s")
        assert [[r[k] for k in unchanged_fields] for r in rows["before"]] == [
            [r[k] for k in unchanged_fields] for r in rows["after"]], (name, "perception drift")
        for r in rows["after"]:
            if r["guidance_valid"]:
                assert r["current_band_support"] >= .99 and r["current_band_interior_supported"]
                supports.append(r["current_band_support"])
        changed = sum(a["guidance_center_ground"] != b["guidance_center_ground"]
                      for a, b in zip(rows["before"], rows["after"]))
        details.append(f"- {names[name]}：几何发生数值变化 {changed} 帧；新增走廊 {item['guidance_valid_changes']['gained']}；"
                       f"失去走廊 {item['guidance_valid_changes']['lost']}。")
    decision = {"date": "2026-11-11", "implementation": "geometry-only detection-first candidate ranking with bounded temporal tangent cost",
                "not_full_topomlp_model": True, "default_enabled": False, "tested_frames": total,
                "available_corridors_before": counts[0], "available_corridors_experimental": counts[1],
                "current_source_matches_validation": True, "same_perception_and_config_except_toggle": True,
                "minimum_visible_support": min(supports), "formal_source": "https://ieeexplore.ieee.org/document/11643513/",
                "doi": "10.1109/TPAMI.2026.3721163", "tests": {"passed": 1350, "elapsed_s": 67.89}}
    text = f"""# TopoMLP++原理适配实验与验证报告

日期：2026-11-11。结论：本次几何适配没有显示出比v0.18.3更好的综合效果，保持默认关闭，普通启动继续使用v0.18.3行为。

## 原论文与本次实现的区别

正式论文：[IEEE Xplore全文](https://ieeexplore.ieee.org/document/11643513/)，DOI [10.1109/TPAMI.2026.3721163](https://doi.org/10.1109/TPAMI.2026.3721163)。第III-C节式(9)将真值拓扑中已相连车道的端点L1距离纳入训练，第IV节数据引擎通过去重、离群剔除和几何修正改善训练用伪标签。

当前项目只有单目前向录像，未加载原论文多视图3D检测器、MLP拓扑网络或其训练权重，也没有车道拓扑真值。此次实现了可切换的工程适配：完整车宽和本帧路面先验证，使用验证后可行长度重新排序，再加入与历史共同可见范围局部切线的一致性代价。切线时序代价不是论文的端点L1训练损失，不能将本次结果解读为完整TopoMLP++模型无效。

## 原录像完整流水线A/B

""" + "\n".join(table) + f"""

共{total}帧，走廊可用帧为{counts[0]}→{counts[1]}，没有总体覆盖率增益。逐帧视频像素哈希、道路几何状态/置信度、雨刷状态、原始运动和时间预测来源/年龄一致；排除备份/当前配置文件路径元数据后，运行参数除实验开关外完全相同。当前源码哈希与最终实验摘要匹配，前后视频文件属性也一致。

横向指标为5/10/15/20米共同有效距离的平均相邻帧变化，P95越小表示几何变化较小；它依赖原有相机尺度，包含真实转弯，不能直接视为抖动误差或轨迹精度。表中耗时来自本机单次完整流水线运行，受预热、负载影响；不据此宣称稳定的速度比。

## 相同规划输入的配对回放

另外224帧配对回放中，截图路口116/128→116/128、截图直行94/96→94/96。路口共同有效帧横向变化P95由0.4419米变为0.5005米（增加约13.3%），直行P95保持0.1329米；直行最大横向步长由1.3323米变为1.6349米。几何阶段中位耗时在路口由12.38ms变为32.22ms，在直行由3.14ms变为3.84ms。该计时只覆盖道路引导/选择/转角阶段，不是模型完整推理时间；其原始输入文件哈希与逐帧输出均已保存。

枚举验证更多候选增加了计算量，但没有补充漏检的车道或拓扑证据，所以不能消除道路识别本身不足的空白。横向代价也可能让首选变化，引入新的几何突跳。没有根据负面结果反复调参或只挑选有利帧来宣称改善。

## 逐帧变化和路面核验

""" + "\n".join(details) + f"""

实验{len(supports)}个有效走廊均通过完整地面车宽、可见多边形覆盖和内部像素检查，最小覆盖率{min(supports):.6f}。侧缘出画时依旧保留partially_visible提示；雨刷桥接仅允许原有受限的明确掩码与固定年龄。保持当前路面约束不等于已经验证真实车道或物理可通行性。

## 测试、文件与使用方式

全量测试：`E:\\Python\\python.exe -m pytest tests -q`，1350项通过（67.89秒）；本轮还核对了默认开关false与实验配置true。所有结果都缺少同步轨迹、方向盘和车道真值，额外左弯也来自既有开发录像。

- 原源码备份：`修改前_v0.18.3/`。
- 224帧配对规划回放：`validation/comparison.json`及before/after逐帧CSV/JSON。
- {total}帧完整流水线：`pipeline_validation/comparison.json`、`comparison_*.png`及before/after逐帧结果。
- 几何适配代码：`01_软件/rural_av_sim/ruralav/planning/geometric_reasoning.py`，默认不启用。
- 方法与复现：软件目录 `docs/topology_reasoning_experiment.md`。
- 显式实验配置：软件目录 `configs/topology_experiment.yaml`；普通“启动软件.cmd”不加载它。

如果继续推进完整论文路线，需要先构建带当前路段、分支连接关系与困难弯道的训练/评测数据，并提供可信相机几何；优先提升可见车道/路缘检测，再训练有监督的几何拓扑关系。现有结果不支持直接把未训练的拓扑评分设成默认改善方案。
"""
    (RECORD / "实验与验证报告.md").write_text(text, encoding="utf-8")
    validation.write_json(RECORD / "decision.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
