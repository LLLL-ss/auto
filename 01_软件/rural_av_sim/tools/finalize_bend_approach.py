"""Write the evidence report and final source manifest for the bend update."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from tools.validate_bend_approach import RECORD


def main():
    comparison=json.loads((RECORD/'target_comparison.json').read_text(encoding='utf-8'))
    regression=json.loads((RECORD/'release_regression_stats.json').read_text(encoding='utf-8'))
    baseline=json.loads((RECORD/'baseline_stats.json').read_text(encoding='utf-8'))
    io=json.loads((RECORD/'release_checks/io_validation.json').read_text(encoding='utf-8'))
    tests=(RECORD/'release_tests.log').read_text(encoding='utf-8')
    passed=re.findall(r'(\d+) passed in ([\d.]+)s',tests)[-1]
    old,new=comparison['target_before'],comparison['target_after']
    agg=regression['aggregate']
    lines=[
        '# 云E29729_2 弯道路径连续优化 v0.9.4',
        '',
        '已调整当前源码，重启项目根目录的“启动软件.cmd”后生效。本轮保留修改前代码、默认配置、全部目标帧和原始录像；未修改模型权重。',
        '',
        '## 重点片段：1:46–2:04',
        '',
        '从100秒开始预热，比较106–124秒全部288个同源帧。可用性与一致性改善如下，不能将其解释为专家标注的识别准确率。',
        '',
        '| 指标 | 调整前 | 调整后 |',
        '|---|---:|---:|',
        f"| 有参考路径 | {old['reference_frames']}/288 | {new['reference_frames']}/288 |",
        f"| 有行驶走廊 | {old['corridor_frames']}/288 | {new['corridor_frames']}/288 |",
        f"| 含近车连接推算 | 0 | {new['approach_frames']} |",
        f"| 仅远处可见参考段 | 旧版未单列 | {new['distant_only_frames']} |",
        f"| 路径仍不可用 | {288-old['reference_frames']} | {288-new['reference_frames']} |",
        f"| 参考点在对应走廊外（1px容差） | {old['outside_reference_samples']}/{old['tested_reference_samples']} | {new['outside_reference_samples']}/{new['tested_reference_samples']} |",
        f"| 非法或自交走廊 | {old['invalid_corridors']} | {new['invalid_corridors']} |",
        '',
        '主要修改：急弯路缘可按重叠局部段拟合，保持原误差和曲率门槛；候选兼顾近端距离和历史对应；近车参考连接检查车辆前向、当前段切向、转弯方向、曲率及逐像素路面支持。双侧边界共同平滑后生成中线/路径。所有路径和走廊共用有效范围，预瞄和CSV同步，整条越界路径与过短远处闪线会撤销。',
        '',
        '**截图约116.2秒仍不能可靠补出近车右转路径。** 当前路缘支持段位于车头左侧，不能仅凭绿色路面补出一条看似完整的右转弧线。界面明确显示“仅远处参考段”；新增近车连接标“弯道连接推算”，中线仅保留路缘支持段。',
        '',
        '剩余拒绝原因：'+json.dumps(new['unavailable_reasons'],ensure_ascii=False)+'。',
        '',
        '## 其他弯道与直路对照',
        '',
        f"检查23个连续窗口，{agg['frames']}帧次、{regression['unique_source_frames']}个不同源帧。部分窗口重叠，不把重叠帧次计作独立样本。",
        '',
        '| 窗口（秒） | 帧次 | 原参考路径 | 新参考路径 | 新走廊 |',
        '|---|---:|---:|---:|---:|',
    ]
    for name,row in regression['windows'].items():
        before=baseline['regression'][name]
        lines.append(f"| {name} | {row['frames']} | {before['reference_available']} | {row['reference_available']} | {row['corridor_available']} |")
    lines += [
        '',
        f"最终回归非法走廊{agg['invalid_corridors']}个，参考点越出走廊{agg['reference_points_outside_corridor_1px']}/{agg['reference_points_checked']}点（1px容差）。",
        '',
        '复查保留真实S弯回摆，不能按图像横向单调性一律裁掉。曾在近直路恢复出的侧缘斜线和极短闪线已限制/撤销；最终数据包含这种保守拒绝，不能只报告新增可用帧。',
        '',
        '## 软件与导出验证',
        '',
        f"完整测试{passed[0]}项通过（{passed[1]}秒）。包含左右弯、1工作像素障碍墙、参考偏移配置、推算来源、远处片段最小可视长度、路径/走廊/中线范围同步，以及完全越界撤销。",
        '',
        f"真实Qt源码界面在第{io['gui_frame']}帧完成加载、连续播放12帧和后退跳转，版本0.9.4。原生导出{io['csv_rows']}行CSV和{io['video_frames']}帧视频，其中{io['polyline_rows']}行参数化路径、{io['approach_rows']}行含连接推算；投影重建、可见性标记、走廊合法性和包含关系检查通过。",
        '',
        'CSV增加approach_connector、approach_points和center_points_visible_json；连接段不新增中线观测，也不启用前轮执行建议。',
        '',
        '## 查看与复现',
        '',
        '- `106-124秒_优化前后对比.mp4`：完整18秒同帧对照，保留拒绝片段。',
        '- `106-124秒_同帧对比.jpg`：包括截图1858帧、连接成功和暂不可用例子。',
        '- `release_target_final/`：最终目标原生重放；`release_regression/`：最终23窗口。',
        '- `target_comparison.json`、`release_regression_stats.json`：逐窗口数值。',
        '- `release_checks/`：真实界面截图、加载/后退日志、CSV与标注视频。',
        '- `修改前/`、`baseline_target/`、`baseline_regression/`：冻结基线，`baseline_freeze.json`含SHA-256。',
        '- `probe/`：拟合拒绝和1858帧不可恢复的诊断；其他first/pre_final目录为中间实验。',
        '',
        '软件目录复现：`python -m pytest tests -q`；`python tools/validate_bend_approach.py target --label reproduced_target`；`python tools/validate_bend_approach.py regression --label reproduced_regression`。方法和CSV字段见`docs/bend_approach_v094.md`。',
        '',
        '路宽和相机仍来自未经实测验证的观测/自标定，没有专家中线或实车转向真值。本轮不提供绝对定位精度、实车控制精度或跨路线泛化结论；有路径也可能只有远处可见段。局部拟合与连接增加几何计算，本版不宣称提速；并发验证时延不能作为严格性能对照。',
        '',
    ]
    (RECORD/'优化报告.md').write_text('\n'.join(lines),encoding='utf-8')
    manifest={}
    for folder in ['ruralav','configs','tests','tools']:
        for path in sorted((PROJECT/folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py','.yaml'}:
                manifest[str(path.relative_to(PROJECT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [PROJECT/'README.md',PROJECT/'docs/bend_approach_v094.md',PROJECT.parents[1]/'README_项目总览.md']:
        manifest[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (RECORD/'release_manifest.json').write_text(json.dumps({'version':'0.9.4','files_sha256':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Report and source manifest written:',RECORD,flush=True)


if __name__=='__main__':main()
