# 开源项目调研与核实

2026-11-07：v0.6.0检测默认改为官方YOLO26m / 832，继续使用Ultralytics 8.4.199与ByteTrack。
来源为`ultralytics/assets/releases/download/v8.4.0/yolo26m.pt`，AGPL-3.0许可适用；
权重SHA-256与来源见`models/yolo/PROVENANCE_v0.6.0.json`，实际类别验证见`detection_accuracy_optimization.md`。
下面表格中的YOLO11描述保留为2026-11-05调研记录。

核实日期：2026-11-05。核实方式：`tools/check_opensource.py` 调用 GitHub API（许可证、最近推送、最新发布、是否归档）
和 Hugging Face API（模型卡许可证、是否需申请），并扫描 README 关键词；原始结果在 `opensource_raw.json`。
GitHub API 显示 NOASSERTION 的项目，另读了 LICENSE 原文。“README 线索”只说明 README 中出现了该关键词，具体用途标注在备注里。
表中“本项目实测”一列来自在本项目 4 段视频上的实际运行，其余未实测的一律不写速度和精度。

## 1. 可行驶区域 / 道路分割

| 项目 | 代码许可证 | 权重与托管 | 最近推送 / 发布 | README 线索 | 备注与本项目实测 |
|---|---|---|---|---|---|
| [TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet) | MIT | 仓库内 `pretrained/best.pth`（1.8 MB，已下载使用），BDD100K | 2025-03-10 / 无 | Google Drive（数据集标注） | **已集成为备选后端**。GPU 8.9 ms/帧；CPU 约 2 s/帧（注意力模块）；本车道式输出，宽路远处碎片化 |
| [TwinLiteNetPlus](https://github.com/chequanghuy/TwinLiteNetPlus) | MIT | README 指向 Google Drive 文件夹 | 2026-05-05 / 无 | Google Drive、旧版 torch | 未采用：权重只在 Google Drive |
| [YOLOP](https://github.com/hustvl/YOLOP) | MIT | 未逐一核实 | 2023-10-20 / 无 | Google Drive、旧版 torch、ONNX、TensorRT | 未测试；BDD100K 多任务 |
| [YOLOPv2](https://github.com/CAIC-AD/YOLOPv2) | MIT | GitHub Release V0.0.1 `yolopv2.pt` | 2024-06-30 / 无正式 release 标签 | GitHub release、HF、ONNX | 未测试；可作论文对比基线 |
| [HybridNets](https://github.com/datvuthanh/HybridNets) | MIT | GitHub Release v1.0 | 2023-12-01 / v1.0（2022-03-13） | Google Drive、ONNX | 未测试；维护不活跃 |
| [SegFormer（NVlabs）](https://github.com/NVlabs/SegFormer) | **NVIDIA Source Code License：仅限非商业（研究或评估）** | 原仓库依赖 mmcv/mmseg；本项目改用 HF transformers 实现 | 2024-08-02 / 无 | mmcv、mmseg、旧版 torch | 原仓库在 RTX 50 系上编译风险大，未用 |
| [HF segformer-b0 cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) | 模型卡 license: other，指向上面的 NVIDIA 许可 | HF 直链，无需申请 | 模型卡 2022-08-08 | — | **默认后端**。28.9 ms/帧（1024×576 FP16，含前后处理）；无中心线山路、湿路、树荫下路面完整 |
| [HF segformer-b2 cityscapes](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024) | 同上 | 同上 | 模型卡 2022-08-09 | — | 52.7 ms/帧，与 b0 接近，未作默认 |
| [Mask2Former](https://github.com/facebookresearch/Mask2Former) | MIT（代码）；HF 模型卡 license: other | [HF swin-large cityscapes](https://huggingface.co/facebook/mask2former-swin-large-cityscapes-semantic) | 2024-07-29，**仓库已归档** | HF | 未测试；模型大，8 GB 显存下实时性存疑（未测） |
| [OneFormer](https://github.com/SHI-Labs/OneFormer) | MIT；HF 模型卡 MIT | [HF cityscapes swin-large](https://huggingface.co/shi-labs/oneformer_cityscapes_swin_large) | 2024-10-03 / 无 | HF、旧版 torch | 未测试；可作离线伪标签候选 |
| [PIDNet](https://github.com/XuJiacong/PIDNet) | MIT | README 指向 Google Drive | 2025-12-18 / 无 | Google Drive、TensorRT | 未测试；实时分割，权重下载不便 |
| [DDRNet](https://github.com/ydhongHIT/DDRNet) | MIT | README 指向 Google Drive | 2023-06-19 / 无 | Google Drive、TensorRT | 未测试 |

注意：Cityscapes / BDD100K 数据集本身的使用条款未在本次核实范围内，发布或商用前需另查。

## 2. 车道线检测（参考：本数据山路多数无车道线）

| 项目 | 许可证 | 最近推送 / 发布 | README 线索 | 备注 |
|---|---|---|---|---|
| [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) | MIT | 2024-04-15 / 无 | 百度网盘、Google Drive、ONNX、TensorRT | 未采用：依赖车道线 |
| [CLRNet](https://github.com/Turoad/CLRNet) | Apache-2.0 | 2024-07-16 / models（2022-05-07） | mmseg/mmdet、旧版 torch | 未采用：依赖车道线，且有 mmcv 系依赖 |

## 3. 障碍物检测与跟踪

| 项目 | 许可证 | 最近推送 / 发布 | README 线索 | 备注与本项目实测 |
|---|---|---|---|---|
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | 2026-11-05 / v8.4.202（2026-11-04） | ONNX、TensorRT | **已集成**（本机 8.4.199，权重来自 ultralytics/assets v8.3.0 发布）。YOLO11s + ByteTrack 9–17 ms/帧 |
| [RF-DETR](https://github.com/roboflow/rf-detr) | Apache-2.0 | 2026-11-04 / 1.11.2（2026-10-04） | HF、TensorRT | 未测试；原设计文档研究版候选，许可宽松 |
| [D-FINE](https://github.com/Peterande/D-FINE) | Apache-2.0 | 2026-10-05 / 无 | GitHub release、HF、ONNX、TensorRT | 未测试；研究版候选 |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 | 2025-06-08 / 0.3.0（2022-04-22） | 自定义编译（setup.py）、ONNX、TensorRT | 未测试；发布较旧 |
| [ByteTrack（原版）](https://github.com/ifzhang/ByteTrack) | MIT | 2024-06-19 / 无 | 自定义编译、Google Drive、百度网盘 | 未用原版；使用 Ultralytics 内置 ByteTrack（依赖 lapx，无需编译） |
| [BoT-SORT](https://github.com/NirAharon/BoT-SORT) | MIT | 2024-08-08 / 无 | 自定义编译、旧版 torch | 未用原版；Ultralytics 内置 botsort.yaml 可切换 |
| [supervision](https://github.com/roboflow/supervision) | MIT | 2026-11-05 / 0.31.4（2026-11-03） | HF | 未用；含 ByteTrack 实现，可作 AGPL 替代路线的一部分 |

## 4. 转向计算（参考实现）

| 项目 | 许可证 | 最近推送 / 发布 | 备注 |
|---|---|---|---|
| [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) | MIT（GitHub API 显示 NOASSERTION，LICENSE 原文为 MIT） | 2026-11-04 / 无 | Pure Pursuit 参考；本项目按标准公式自写（`ruralav/planning/steering.py`），有单元测试 |
| [openpilot](https://github.com/commaai/openpilot) | MIT | 2026-11-05 / v0.11.2（2026-10-23） | 仅作横向控制参考，未使用代码 |

## 5. 后续研究（离线伪标签、深度）

| 项目 | 代码许可证 | 权重许可 | 最近推送 | 备注 |
|---|---|---|---|---|
| [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | Apache-2.0 | HF：Small = Apache-2.0；**Base、Large = CC-BY-NC-4.0** | 2026-03-24 | 原设计文档测距对比方法之一 |
| [Metric3D](https://github.com/YvanYin/Metric3D) | BSD-2-Clause | 未逐一核实（README 有 Google Drive、HF） | 2025-03-13 | 原设计文档离线度量深度 |
| [SAM 3](https://github.com/facebookresearch/sam3) | **SAM License**（Meta 自定义许可，GitHub 显示 NOASSERTION） | [HF facebook/sam3](https://huggingface.co/facebook/sam3)：license other，**需人工申请访问** | 2026-10-23 | 原设计文档离线语义伪标签；发表结果须注明使用 SAM 材料 |

## Metric3D v2 Small 测距更新 2026-11-06

v0.5.0接入[Metric3D官方实现](https://github.com/YvanYin/Metric3D)，固定版本
`eb5b6fac0dc155e4e52f576e304fbf11655ff339`。保留BSD-2-Clause与DINOv2来源的Apache-2.0许可，
原推理源文件不修改，本项目适配器加载，不依赖mmcv/timm/xFormers。
权重为官方README链接的`JUGGHM/Metric3D/metric_depth_vit_small_800k.pth`，SHA-256已核对。
逐文件来源见`third_party/Metric3D/PROVENANCE.json`，许可证随运行资源复制。
官方README明确授予代码许可，未将权重另行标为已核清商用授权；本项目按学术研究复现使用。
论文须引用[Metric3Dv2](https://arxiv.org/abs/2404.15506)，说明权重、焦距转换与分辨率。
调用现成模型不足以构成论文创新，研究实验见`ranging_research.md`。

## 6. 限制性许可证汇总

- **非商业**：SegFormer（NVIDIA Source Code License，含 HF 上的 Cityscapes 权重）；Depth-Anything-V2 Base/Large 权重（CC-BY-NC-4.0）。
- **AGPL-3.0**：Ultralytics YOLO11（对外分发或提供网络服务时需开源整个作品，或购买商业许可）。
- **自定义 / 需申请**：SAM 3（SAM License，HF 需人工审核）。
- 若将来需要宽松许可的完整链路，可考虑：TwinLiteNet 或自行训练的分割模型（MIT/自有）+ RF-DETR 或 D-FINE（Apache-2.0）+ supervision 的 ByteTrack（MIT）。该组合在本项目视频上**未测试**。
- 权重只在 Google Drive / 百度网盘：TwinLiteNetPlus、PIDNet、DDRNet（README 线索），国内下载不便。
- 需要 mmcv/mmseg 或自定义 CUDA 编译：SegFormer 原仓库、CLRNet、YOLOX、原版 ByteTrack、BoT-SORT（README 线索）。RTX 50 系（sm_120）上编译风险大，均避开。
