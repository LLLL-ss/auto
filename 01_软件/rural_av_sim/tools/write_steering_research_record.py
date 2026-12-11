"""Write evidence-based paper notes from saved v0.8.0 experiment records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RECORD = ROOT/"07_整理记录/转向稳定与论文依据_v0.8.0"


def load(name):
    return json.loads((RECORD/name).read_text(encoding="utf-8"))


def main():
    synthetic, holdout, videos = load("synthetic_report.json"), load("synthetic_holdout.json"), load("video_report.json")
    candidates = json.loads((ROOT/"02_原始数据/乡村道路标注候选_v0.8.0/provenance.json").read_text(encoding="utf-8"))
    assert sum(c["frames"] for c in videos["cases"]) == 816
    tests = (RECORD/"全量测试.log").read_text(encoding="utf-8")
    test_count = int(re.findall(r"(\d+) passed", tests)[-1])
    papers = [
        {"id":"coulter1992", "title":"Implementation of the Pure Pursuit Path Tracking Algorithm", "year":1992,
         "url":"https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/",
         "usage":"standard geometric baseline; no original implementation copied", "external_data_used":False},
        {"id":"casiez2012", "title":"1 Euro Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems",
         "year":2012,"doi":"10.1145/2207676.2208639","url":"https://gery.casiez.net/1euro/",
         "usage":"adaptive cutoff formula implemented in reference_filter.py; median/constraints are added engineering steps",
         "external_data_used":False},
        {"id":"macenski2023", "title":"Regulated Pure Pursuit for Robot Path Tracking", "year":2023,
         "doi":"10.1007/s10514-023-10097-6","url":"https://arxiv.org/abs/2305.20026",
         "usage":"related work only; full RPP velocity regulation and collision checking not implemented", "external_data_used":False},
        {"id":"mattamala2025", "title":"Wild visual navigation: fast traversability learning via pre-trained models and online self-supervision",
         "year":2025,"doi":"10.1007/s10514-025-10202-x","url":"https://github.com/leggedrobotics/wild_visual_navigation",
         "usage":"rural domain and future self-supervision research reference only; code/weights/data not integrated", "external_data_used":False},
        {"id":"jiang_rellis3d", "title":"RELLIS-3D Dataset: Data, Benchmarks and Analysis", "year":2021,
         "url":"https://arxiv.org/abs/2011.12954",
         "usage":"candidate external dataset only; not downloaded, trained, or evaluated", "external_data_used":False}]
    registry = {"date":"2026-11-07","software":"0.8.0","papers":papers,
        "actual_video_sources":candidates["sources"], "annotation_candidates":156,"reviewed_masks":0,
        "rural_fine_tuning_run":False,"can_imu_ground_truth_available":False,
        "vehicle_control_interface":False,"synthetic_seed":20261107,"synthetic_development_frames":640,
        "synthetic_holdout_scenarios":45,"real_diagnostic_frames":816,
        "pretraining_only":["Cityscapes (SegFormer)","COCO (YOLO26)","BDD100K (optional TwinLiteNet)"]}
    (RECORD/"论文与数据使用登记.json").write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding="utf-8")
    lines = ["# v0.8.0 转向稳定优化与验证记录", "", "日期：2026-11-07。", "",
        "已修复不可见路径外推、实际预瞄距离分母、重复/不连续时间戳直接跳变；增加1 Euro自适应低通、角速度/角加速度约束、边界质量门控与独立参考CSV。",
        "界面分列平滑路径参考与累计偏航；没有相机/车型标定时前轮角为空，未接入实车控制。", "",
        f"自动化测试：{test_count}项通过（全量测试.log）。旧源码、配置与EXE见修改前_v0.7.1/。", "",
        "## 合成开发场景（仅合成真值）", "",
        "种子20261107，16fps、640帧；轴距3m、后轴到相机1.5m为合成设定，不代表目标实车。beta在此开发场景选择，参数选择前结果保存在开发参数_beta004/。", "",
        "| 方法 | 有效帧 | RMSE/° | 直路RMS/° | 最大角速度/(°/s) | 最大角加速度/(°/s²) |",
        "|---|---:|---:|---:|---:|---:|"]
    for name in ["v0.7.1","v0.8.0","v0.8.0_beta0","v0.8.0_no_acceleration"]:
        r = synthetic[name]
        lines.append(f"| {name} | {r['valid_frames']} | {r['rmse_deg']:.4f} | {r['straight_rms_deg']:.4f} | {r['absolute_rate_max_deg_s']:.3f} | {r['absolute_acceleration_max_deg_s2']:.3f} |")
    lines += ["",f"新实现8°阶跃到半幅的响应时间为{synthetic['step_half_response_s']:.4f}s视频时间，不含推理/通信/执行器延迟。",
        "有效帧减少2帧是初始化。弱化加速度约束可降低本场景误差，但角加速度更高；结果不是所有指标一致改善。", "",
        "## 合成留出检查", "",
        f"45组：10/16/30fps × 0.3/0.6/1.2°噪声 × 5个新种子。两版使用相同有效帧；平均RMSE为{holdout['rmse_mean_before_deg']:.4f}° → {holdout['rmse_mean_after_deg']:.4f}°。",
        f"{holdout['rmse_improved_scenarios']}组改善，{holdout['rmse_worse_scenarios']}组退化；未据此继续调参。逐场景结果见synthetic_holdout.json，不能宣称普遍更准确。", "",
        "## 原录像诊断（没有独立真值）", "",
        "同一帧集合比较原始预瞄方位角与平滑参考；P95只在两者同时有效且连续的帧对计算。816帧是定向选取的诊断窗口，不是独立随机测试集。", "",
        "| 视频/起始帧 | 总帧 | 有效参考 | 原始P95角速度 | 平滑P95角速度 |",
        "|---|---:|---:|---:|---:|"]
    for c in videos["cases"]:
        a,b=c["raw_common_valid"],c["filtered"]
        lines.append(f"| {c['video']} / {c['start']} | {c['frames']} | {b['valid_frames']} ({b['valid_ratio']:.1%}) | {a['absolute_rate_p95_deg_s']:.3f} | {b['absolute_rate_p95_deg_s']:.3f} |")
    total_valid = sum(c["filtered"]["valid_frames"] for c in videos["cases"])
    lines += ["",f"总体有效参考{total_valid}/816；所有实录前轮角均为空（未标定）。困难片段拒绝率高，不能用低抖动掩盖识别不足。",
        "拒绝原因与原始数值见video_report.json及video/*/steering_reference.csv；必须补充乡村人工标注、独立路线与同步轮角真值。", "",
        "## 数据与论文", "",
        "已生成156张候选图与10张索引图，完整源帧号、时间、原录像SHA-256见02_原始数据/乡村道路标注候选_v0.8.0/。尚无人工掩膜，不训练，不报告IoU。",
        "训练入口新增行程/路线/录像与重复像素泄漏审计；修复调色板标签被灰度转换的问题，并保存训练参数及清单校验。",
        "实际采用1 Euro公式与标准Pure Pursuit；RPP 2023和WVN 2025用于相关工作，RELLIS-3D仅为候选，不声称使用其数据。",
        "引用声明TXT已重命名为论文写作用_实际采用方法_数据来源与引用声明.txt，新增文献另提供BibTeX；细目见论文与数据使用登记.json。",
        "投稿所需的标注、基线、消融、误差与泛化实验见docs/steering_paper_plan.md；当前证据不构成二区录用保证。", ""]
    (RECORD/"优化与实验报告.md").write_text("\n".join(lines),encoding="utf-8")
    old_path = ROOT/"实际使用GitHub项目_论文引用与声明.txt"
    new_path = ROOT/"论文写作用_实际采用方法_数据来源与引用声明.txt"
    marker = "【原引用记录：已按当前配置修订】"
    if old_path.exists():
        if new_path.exists(): raise FileExistsError(new_path)
        old_path.rename(new_path)
    original = new_path.read_text(encoding="utf-8")
    if marker in original: original = original.split(marker,1)[1].lstrip()
    replacements = {
        "核对日期：2026年11月6日":"核对日期：2026年11月7日（历史条目按v0.8.0配置修订）",
        "2. Ultralytics YOLO11：":"2. Ultralytics YOLO26：",
        "当前用途：加载YOLO11s":"当前用途：加载YOLO26m",
        "跟踪配置为bytetrack.yaml":"跟踪配置为configs/bytetrack_occlusion.yaml",
        "CPU／快速配置可能采用YOLO11n":"CPU／快速配置当前也采用YOLO26m",
        "YOLO11官方模型来源":"YOLO26官方模型来源",
        "冒充YOLO11论文":"冒充YOLO26论文",
        "YOLO11s或YOLO11n":"YOLO26m",
        "当前默认imgsz=640、conf=0.35":"当前默认imgsz=832、conf=0.45（低置信关联0.10、新弱目标门槛0.18）",
        "采用Ultralytics YOLO11":"采用Ultralytics YOLO26",
        "原始Word、现有程序、模型及历史实验均未修改。":"原始Word、模型权重及历史实验保留；本次程序修改与新实验另见v0.8.0记录。"}
    for a,b in replacements.items(): original=original.replace(a,b)
    intro = f"""论文写作记录：实际采用的方法、数据来源、引用与声明
更新日期：2026年11月7日；当前软件v0.8.0。
原文件名：实际使用GitHub项目_论文引用与声明.txt；旧内容已备份并保留于下文。

一、本轮实际采用的方法
1. 标准Pure Pursuit后轴几何，修正可见路径范围及实际目标距离。
   R. Craig Coulter, Implementation of the Pure Pursuit Path Tracking Algorithm.
   CMU-RI-TR-92-01, 1992.
   https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/
2. Casiez, Roussel and Vogel. 1 Euro Filter: A Simple Speed-based Low-pass Filter
   for Noisy Input in Interactive Systems. CHI 2012, 2527–2530.
   DOI: 10.1145/2207676.2208639；作者说明：https://gery.casiez.net/1euro/
   实际用途：自写速度自适应低通；三点中值、质量门控、角速度/角加速度约束为额外工程步骤。
   未复制作者源代码，未使用其论文实验数据；不能将整个流程归为原论文算法或本项目原创滤波理论。

二、已查阅的相关工作与候选数据，不能写成已经采用
3. Macenski, Singh, Martin and Gines. Regulated Pure Pursuit for Robot Path Tracking.
   Autonomous Robots, 2023. DOI: 10.1007/s10514-023-10097-6.
   https://arxiv.org/abs/2305.20026
   用途：路径跟踪相关工作；未接入完整RPP速度调节、碰撞检查及其代码/实验数据。
4. Mattamala et al. Wild visual navigation: fast traversability learning via
   pre-trained models and online self-supervision. Autonomous Robots, 2025.
   DOI: 10.1007/s10514-025-10202-x.
   https://github.com/leggedrobotics/wild_visual_navigation
   用途：乡村/非结构场景及后续自监督研究参考；未接入其代码、权重、训练集或在线自监督。
   已据Crossref核对正式2025期刊版本，不能仅凭仓库印象写成另一年份。
5. Jiang et al. RELLIS-3D Dataset: Data, Benchmarks and Analysis. ICRA 2021.
   https://arxiv.org/abs/2011.12954
   状态：候选外部数据集；未下载、训练或评测。仅查阅摘要不能写成使用其原始数据。

三、实际使用的数据与证据
- 四段自有录像：云E29415_1、云E29415_2、云E29729_1、云E29729_2。
  来源文件名、精确帧号/时间及SHA-256见02_原始数据/乡村道路标注候选_v0.8.0/provenance.json与清单。
  本次真实模型连续诊断816帧、5个窗口；全部是开发诊断，没有同步CAN/IMU或独立轮角真值。
- 156张乡村道路候选帧、10张索引图。人工掩膜0张，未训练/微调；全部pending_review。
  训练前须填写行程/路线分组与reviewed状态；同一路段不得跨集合，禁止相邻帧随机拆分。
- 640帧解析合成场景：固定种子20261107，16fps；轴距3m等只是假设的合成参数。
  45组合成留出场景：3帧率×3噪声×5新种子。不是45次实车实验。
- Cityscapes、COCO、BDD100K仍首先是已有模型权重的训练来源；本次未新增下载其原始训练集。
- 当前检测默认YOLO26m/832，CPU与快速模式YOLO26m/640，Ultralytics 8.4.199。
  权重与哈希以models/yolo/PROVENANCE_v0.6.0.json为准，不可继续写默认YOLO11。

四、本轮可报告结果及限制
- {test_count}项自动化测试通过，覆盖尖峰、重复时间、间断、可见范围、质量拒绝、独立有效标志和数据泄漏。
- 合成开发场景RMSE：v0.7.1 {synthetic['v0.7.1']['rmse_deg']:.4f}°，v0.8.0 {synthetic['v0.8.0']['rmse_deg']:.4f}°。
- 合成留出平均RMSE：{holdout['rmse_mean_before_deg']:.4f}° → {holdout['rmse_mean_after_deg']:.4f}°；27组改善、18组退化。
  这是工程取舍，不能宣称所有场景更准确；参数beta由合成开发场景选择，未用实车真值标定。
- 实录有效路径参考{total_valid}/816，困难弯道拒绝率高；前轮角因缺少实车标定全部留空。
  只允许将真实录像结果作为连续性/抑抖/质量门控证据，不能解释为转向准确率或实车可执行性。
- 新增steering_reference.csv。历史steering.csv的valid只属于累计偏航；前轮角另查独立有效标志。
- 本次没有车辆通信接口、MPC、闭环道路试验、方向盘标注训练或乡村微调成果。

原始结果、开发参数、消融、发布检查、来源快照和旧版备份：
07_整理记录/转向稳定与论文依据_v0.8.0/
新文献BibTeX：同目录/新增参考文献.bib
论文实验补齐路线：01_软件/rural_av_sim/docs/steering_paper_plan.md

"""
    new_path.write_text(intro+marker+"\n\n"+original,encoding="utf-8")
    bib = r'''@techreport{coulter1992purepursuit,
  author = {Coulter, R. Craig},
  title = {Implementation of the Pure Pursuit Path Tracking Algorithm},
  institution = {Carnegie Mellon University},
  number = {CMU-RI-TR-92-01}, year = {1992}
}
@inproceedings{casiez2012oneeuro,
  author = {Casiez, Gery and Roussel, Nicolas and Vogel, Daniel},
  title = {1 Euro Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems},
  booktitle = {Proceedings of the SIGCHI Conference on Human Factors in Computing Systems},
  year = {2012}, pages = {2527--2530}, doi = {10.1145/2207676.2208639}
}
@article{macenski2023regulated,
  author = {Macenski, Steve and Singh, Shrijit and Martin, Francisco and Gines, Jonatan},
  title = {Regulated Pure Pursuit for Robot Path Tracking},
  journal = {Autonomous Robots}, year = {2023}, doi = {10.1007/s10514-023-10097-6}
}
@article{mattamala2025wild,
  author = {Mattamala, Matias and Frey, Jonas and Libera, Piotr and Chebrolu, Nived and Martius, Georg and Cadena, Cesar and Hutter, Marco and Fallon, Maurice},
  title = {Wild Visual Navigation: Fast Traversability Learning via Pre-trained Models and Online Self-supervision},
  journal = {Autonomous Robots}, year = {2025}, volume = {49}, doi = {10.1007/s10514-025-10202-x}
}
@inproceedings{jiang2021rellis,
  author = {Jiang, Peng and Osteen, Philip and Wigness, Maggie and Saripalli, Srikanth},
  title = {{RELLIS-3D} Dataset: Data, Benchmarks and Analysis},
  booktitle = {IEEE International Conference on Robotics and Automation}, year = {2021},
  url = {https://arxiv.org/abs/2011.12954}
}
'''
    (RECORD/"新增参考文献.bib").write_text(bib,encoding="utf-8")
    print(new_path)
    print(RECORD/"优化与实验报告.md")


if __name__ == "__main__":
    main()
