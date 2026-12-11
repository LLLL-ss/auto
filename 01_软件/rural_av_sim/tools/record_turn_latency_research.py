"""Write the v0.9.0 research record without overwriting historical results."""
from __future__ import annotations

import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RECORD = ROOT/"07_整理记录/转向响应与实时性_v0.9.0"
OLD_NAME = "论文写作用_实际采用方法_数据来源与引用声明.txt"
NEW_NAME = "论文写作用_转向优化_方法文献与实验数据登记_v0.9.0.txt"


def main():
    report = json.loads((RECORD/"比较结果.json").read_text(encoding="utf-8"))
    table = "\n".join(f"| {e['case']} | {e['frames']} | {e['baseline']['p50_ms']:.2f} → {e['optimized']['p50_ms']:.2f} | "
                      f"{e['baseline']['p95_ms']:.2f} → {e['optimized']['p95_ms']:.2f} | {e['p50_reduction_percent']:.1f}% |"
                      for e in report["cases"])
    valid = sum(e["reference_valid"] for e in report["cases"])
    log = RECORD/"全量测试.log"
    tests = re.findall(r"(\d+) passed", log.read_text(encoding="utf-8"))[-1] if log.exists() else "待检查"
    body = f"""# v0.9.0 转向响应与实时性优化记录

日期：2026-11-07。基线是本项目已有 v0.8.0；本轮优化源码与桌面 EXE。

## 已实现的变化

1. 当前帧光流在有界线程池中运行，与同一帧的分割计算重叠；每一帧仍重新检测、分割和测量，没有跳帧或缓存旧角度。CPU/快速模式使用相同实现，可用 `parallel_motion: false` 复查串行行为。
2. 路面孔洞填充改成带外部边框的四连通 flood fill，边界排除区域批量计算，五点局部路宽中值批量计算。通过独立连通域定义验证，并逐帧核对实际几何。
3. 大转弯结束时，至少三个可靠观测区间、覆盖不小于 0.18 秒，并且每个区间的 `abs(raw_yaw_rate)+2*sd` 都低于 `min(进入阈值, 0.08*本次峰值)`，才启用快速回正。峰值小于 8°/s 的缓弯沿用原判据。正常 0.35 秒回正窗口仍存在；低质/缺测会清空窗口。
4. 侧栏突出“当前偏航速度”，顶端箭头只表示方向状态；本次累计偏航另列。导出中追加原始/低通偏航速度、拟合标准差和状态原因。累计偏航归零不能当成前轮角指令。
5. 前轮角参考仍用已有三点中值、1 Euro 自适应低通和角速度/角加速度约束；本轮不通过放宽道路证据来增加输出。没有实车标定时保持为空。

## 同帧原录像检查

四段自有录像、五个开发诊断窗口，共 {report['frames']} 帧。不是独立留出测试，也没有真实轮角、CAN 或 IMU 真值。
逐帧核对 RoadGeometry 的全部字段，包括掩膜、边界、系数、置信分量、可见范围；同时核对光流点、光流向量、内点数、标准差、低通角速度和路径参考输出。**1056 帧中这些结果与 v0.8.0 全部一致**。转向事件的状态与累计角是本轮有意改变的输出。

截图对应的云E29415_1 第 667 帧：旧版“左转”，新版“直行”；当前原始偏航速度仍如实记录为 1.397885°/s，显示低通值为 1.675587°/s。
该次事件的首次回正确认由第 681 帧提前到第 667 帧，即提前 14 帧、0.87525 秒视频时间。这里证明的是确认时刻变化，不是有独立真值的延迟误差。

![回正确认对照](回正确认对照.png)

## 耗时

设备：RTX 5060 Laptop GPU；默认 GPU 模式，同分辨率、同帧、同功能。总耗时包含解码、处理、叠加绘制和 BEV 绘制；未包含物理屏幕扫描、车辆通信或执行器。
两版每个窗口均去掉最初 16 帧和 cProfile 插桩的局部第 32–63 帧。单遍固定顺序测量，未报告重复试验置信区间；不能把这组开发结果推广为全录像实时率。

| 录像/起始帧 | 帧数 | 总耗时 P50 / ms，前 → 后 | P95 / ms，前 → 后 | P50 降幅 |
|---|---:|---:|---:|---:|
{table}

![耗时对照](耗时对照.png)

困难场景仍可能低于原视频播放速率；本轮没有更换模型或减少检测类别来获得表内加速。

## 稳定性、缺测与乡村识别

全量自动化测试：{tests} 项通过。覆盖角度阶跃、反转、单帧尖峰、变化率/角加速度约束、重复/倒退时间戳、缺测恢复、不同帧率、两帧重复画面、持续缓弯、较大不确定度和连通性。
滤波参数与严格证据门控保持原有数值；1056 帧中有效路径参考仍为 {valid}/{report['frames']}，前轮角有效数为 0。这个覆盖率说明困难场景识别仍不足，不能以减少输出宣称更准确，也不能以耗时下降宣称语义 IoU 提升。
既有 156 张乡村候选帧仍未完成人工掩膜；本轮没有微调模型。`tools/prepare_rural_annotation.py`、`audit_rural_dataset.py`、`train_rural_segformer.py` 已具备标注准备、路线隔离审计和训练入口；人工确认前不得把预测掩膜当成真值。

## 论文依据与数据状态

实际沿用 Pure Pursuit 和 1 Euro；快速回正、有界并行和批量运算为本项目工程实现，不能包装成新滤波理论或完整 RPP。
核查了 RPP（2023）、Wild Visual Navigation 正式期刊版（2025）以及 PIDNet（CVPR 2023）的官方页面/作者仓库。后两者为乡村适应与实时分割相关工作，**未接入其代码、权重、数据或论文表中数值**。
本轮新增使用的外部论文实验数据为 0。原有 SegFormer/YOLO26/Metric3D 等预训练权重的来源记录继续保留。
正式引用、采用状态、实验数值与数据来源集中于根目录 `{NEW_NAME}`；BibTeX 见 `参考文献_v0.9.0.bib`，下载的来源摘录与精确 DOI 元数据也在本目录。

## 投稿前仍须完成

至少补齐按新行程/路线隔离的人工标注与测试集、独立相机/车辆标定、同步轮角/CAN/IMU，以及真实误差、泛化、消融和多次时延统计。现有工程提速与事件判定改进不足以单独证明二区论文贡献。

## 复现与发布

原始逐帧结果：`baseline_v080/` 与 `release_v090/`；首轮探索保留于 `optimized_v090/`，其中尚未加入最少三个观测区间，不作为最终结果。
`比较结果.json`、`同帧耗时对照.csv`、`实验数据来源.json` 保存汇总与源视频 SHA-256。

```powershell
python -m pytest tests -q
python tools/evaluate_turn_latency.py --label new_check --cache --profile
python tools/summarize_turn_latency.py
python tools/validate_turn_latency_release.py
python tools/validate_turn_latency_release.py --exe ../自动驾驶视频分析.exe
python tools/verify_turn_latency_bundle.py
```

`summarize_turn_latency.py` 严格比较已归档的两版输出，不把新检查目录自动当作原实验。EXE 一致性、真实 GUI 播放/后退与 CSV/视频导出检查以本目录最终发布 JSON 为准。
旧源码、配置与旧 EXE 保存在 `修改前_v0.8.0/`，原始录像未修改。
"""
    (RECORD/"优化与实验报告.md").write_text(body, encoding="utf-8")
    lines = "\n".join(f"- {e['case']}：P50 {e['baseline']['p50_ms']:.2f} → {e['optimized']['p50_ms']:.2f} ms；P95 "
                      f"{e['baseline']['p95_ms']:.2f} → {e['optimized']['p95_ms']:.2f} ms。" for e in report["cases"])
    prefix = f"""论文写作资料：转向响应优化、方法文献与实验数据登记
更新日期：2026年11月7日；当前软件：v0.9.0。
本文件由 {OLD_NAME} 改名；旧版全文保留在后文，归档原件见修改前_v0.8.0。

一、本轮已实现与可报告的结果
- 同一当前帧CPU光流与分割重叠；孔洞填充、排除区判断与局部中值的等价批量实现。
- 大转弯尾部采用当前角速度和拟合标准差确认低转速窗口：至少3个观测区间、至少0.18秒。
  峰值至少8°/s，逐区间 |raw_rate|+2*sd < min(2°/s, 0.08*peak)。此为工程判据，非概率覆盖率保证。
- 侧栏当前偏航速度、累计偏航与平滑路径/前轮参考分别显示；CSV保存原始观测与状态原因。
- 1056帧同帧核对：全部道路几何字段、光流测量和路径参考输出与v0.8.0逐帧一致。
- 第667帧：left → straight；该事件首次回正确认681 → 667帧，提前0.87525秒视频时间。
  没有独立车身/轮角真值，不能写成实车转向延迟误差下降0.87525秒。
- 单遍预热后的总耗时（含解码/处理/绘制/BEV），每窗剔除初始16帧及插桩32–63帧：
{lines}
- 有效路径参考{valid}/{report['frames']}，前轮角有效0；{tests}项自动化测试通过。
  严格证据门控没有放宽，不能声称本轮乡村分割IoU、轮角MAE或实车闭环精度提高。

二、实际采用的方法及引用
[M1] R. Craig Coulter. Implementation of the Pure Pursuit Path Tracking Algorithm.
CMU-RI-TR-92-01, 1992.
https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/
采用：已有标准后轴几何、可见路径内预瞄点；未使用该报告实验数据。

[M2] Géry Casiez, Nicolas Roussel, Daniel Vogel. 1 € Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems. CHI 2012, 2527–2530.
DOI: 10.1145/2207676.2208639；https://gery.casiez.net/1euro/
采用：已有自写速度自适应低通公式；中值、证据门控及变化率/加速度约束为额外工程实现。
本轮参数未重新调优；未使用原论文的人体交互实验数据，不能把本项目参数当作原论文实车推荐值。

三、已核查的相关工作；未作为已部署方法或训练数据
[R1] Steve Macenski, Shrijit Singh, Francisco Martín, Jonatan Ginés.
Regulated Pure Pursuit for Robot Path Tracking. Autonomous Robots, 2023.
DOI: 10.1007/s10514-023-10097-6；https://arxiv.org/abs/2305.20026
用途：路径跟踪与速度/曲率约束相关工作。未实现完整RPP的速度调节或碰撞检查，未使用其代码/数据。

[R2] Matias Mattamala et al. Wild visual navigation: fast traversability learning
via pre-trained models and online self-supervision. Autonomous Robots, 2025.
DOI: 10.1007/s10514-025-10202-x
https://github.com/leggedrobotics/wild_visual_navigation
用途：乡村/非结构场景后续可通行性适应参考；未使用其代码、预训练权重、训练数据和在线自监督。

[R3] Jiacong Xu, Zixiang Xiong, Shankar P. Bhattacharyya.
PIDNet: A Real-Time Semantic Segmentation Network Inspired by PID Controllers.
CVPR 2023, 19529–19539.
https://openaccess.thecvf.com/content/CVPR2023/html/Xu_PIDNet_A_Real-Time_Semantic_Segmentation_Network_Inspired_by_PID_Controllers_CVPR_2023_paper.html
用途：实时语义分割与边界细节的相关工作；未替换现有SegFormer，未使用其代码、模型或论文实验数据。
这篇分割网络的PID启发结构不等于车辆PID控制器；本项目也未因此接入PID车辆控制。

四、数据登记与不能混淆的证据
- 实际数据：四段自有行车录像；5窗共1056帧（不是1056次独立实验）。
  精确帧号/视频时间/源文件SHA-256、逐帧JSON/CSV与配置快照见下方实验目录。
- 本轮新增外部论文实验数据：0；本轮新增乡村人工掩膜：0；模型训练/微调：未执行。
- 既有156张乡村候选图仍为待人工审核；没有标注就没有可报告的IoU或训练成果。
- Cityscapes/COCO/BDD100K为既有预训练权重的上游来源，不能声称本轮新下载其原始训练集。
- 既有合成滤波实验见v0.8.0历史部分，不能和本轮1056帧实录诊断合并为实车样本数。
- 缺少相机内外参、车型参数与轮角/CAN/IMU真值，不能把累计偏航、路径方位角或空白前轮列写成实车控制角度。

五、论文用途与后续实验
本轮为工程改进与复现证据；投稿仍需按路线隔离的标注/训练/测试、独立轮角真值、基线与消融、
多次时延与泛化结果。不能仅凭本轮滤波与提速认定达到二区录用要求。

实验与备份目录：07_整理记录/转向响应与实时性_v0.9.0/
主报告：同目录/优化与实验报告.md
表格：同目录/同帧耗时对照.csv；原始逐帧数据：baseline_v080/、release_v090/
参考文献：同目录/参考文献_v0.9.0.bib；元数据：文献_精确来源核查.json
源码说明：01_软件/rural_av_sim/docs/turn_latency_v090.md

================ v0.8.0及更早的来源、许可与实验记录 ================
以下为历史版本记录，历史测试数量、版本、帧数与参数选择过程不代表本轮新增工作。

"""
    history = (RECORD/"修改前_v0.8.0"/OLD_NAME).read_text(encoding="utf-8")
    if (ROOT/OLD_NAME).exists() and not (ROOT/NEW_NAME).exists():
        (ROOT/OLD_NAME).rename(ROOT/NEW_NAME)
    (ROOT/NEW_NAME).write_text(prefix+history, encoding="utf-8")
    for file in [ROOT/"README_项目总览.md", PROJECT/"README.md"]:
        text = file.read_text(encoding="utf-8").replace(OLD_NAME, NEW_NAME)
        marker = "<!-- v0.9.0-current -->"
        if marker not in text:
            line = text.find("\n")+1
            addition = (f"\n{marker}\n\nv0.9.0 已优化同帧处理与转弯尾部回正，侧栏区分当前偏航速度和累计偏航。"
                        "1056帧同帧检查中道路几何与路径参考逐帧一致；单帧P50耗时下降9.9%–24.3%。"
                        "截图第667帧回正确认提前14帧（约0.88秒视频时间）。详细对照、限制和复现见"
                        + ("[优化与实验报告](07_整理记录/转向响应与实时性_v0.9.0/优化与实验报告.md)。\n\n"
                           if file.parent==ROOT else "[版本说明](docs/turn_latency_v090.md)。\n\n")
                        + f"当前论文登记文件：`{NEW_NAME}`。下文旧版本条目保留为历史记录。\n\n")
            text = text[:line]+addition+text[line:]
        file.write_text(text, encoding="utf-8")
    doc = """# v0.9.0 当前转向状态与处理延迟

当前偏航速度（°/s）与累计偏航（°）分别显示。上方箭头表示当前左/直/右状态，固定示意角不代表实测前轮或方向盘角；下方累计偏航示意保留事件含义。

大转弯结束的快速确认需至少三个可靠观测区间、0.18秒和偏航速度+2倍拟合标准差约束；缓弯不套用大弯规则。2σ为工程判据，不代表经过真值标定的95%区间。
当前帧光流与分割重叠，仍逐帧读取新图像；并行开关为 `parallel_motion`。批量后处理通过真实录像全部道路字段相同的回归核对。

角度参考仍受三点中值、1 Euro、变化率/角加速度和当前道路证据约束。1056帧中仅217帧路径参考有效；未标定的前轮参考全部为空。不要把累计偏航归零跳变作为控制指令。
`steering.csv` 新增 yaw_rate_deg_s、raw_yaw_rate_deg_s、yaw_rate_sd_deg_s、state_reason；`frames.csv` 新增 motion_raw_yaw_rate_deg_s、motion_state_reason 和 t_motion_wait_ms。
并行后的各阶段时间存在重叠，不可把阶段耗时相加当总延迟；用实际 wall time 或GUI的含绘制总耗时。

验证与复现见项目根目录 `07_整理记录/转向响应与实时性_v0.9.0/优化与实验报告.md`。该目录保存旧版备份、逐帧JSON/CSV、同帧对照、图、源码与EXE检查。
本轮未重新训练，没有新增外部论文实验数据；论文依据和准确采用状态见根目录重新命名的论文登记TXT。
"""
    (PROJECT/"docs/turn_latency_v090.md").write_text(doc, encoding="utf-8")
    print(NEW_NAME, tests, "tests; record written")


if __name__ == "__main__":
    main()
