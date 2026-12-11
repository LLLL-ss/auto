# 乡村道路标注与 SegFormer 微调

项目当前只有 Cityscapes 预训练权重和行车视频，没有逐像素的乡村道路标注，也没有同步的方向盘/CAN 真值。
因此不能把现有模型描述成已经针对乡村场景训练，也不能仅凭连续输出率证明转向准确。
本流程用于采集可复核的训练/验证集；只有完成并检查人工标注后，才运行微调。

## 采集与标注

2026-11-07已生成 `02_原始数据/乡村道路标注候选_v0.8.0/`：四段完整录像均匀采样并补充已知问题窗口，共156帧，
含10张索引图、`annotation_manifest.csv`及源录像SHA-256。全部为 `pending_review`，没有人工掩膜，未运行训练。
路线分组与集合划分待核实，不能把同一路段的两个文件分别放入训练/验证集。

均匀采样只用来生成候选图像，标注前应人工剔除近重复帧并补选路口、急弯、窄路、土路、阴影、逆光、
会车遮挡和非道路铺装等困难情形。不同视频或不同连续行程应分到不同集合，不能把相邻帧随机拆进训练集和验证集。
建议先从数百张多样场景开始，保留至少一整段未参与训练的视频作验证；数量不是精度保证。

```powershell
python tools/sample_rural_frames.py "视频1.mp4" "视频2.mp4" --output datasets/rural_candidates --interval-s 5
```

使用 CVAT、Label Studio 等像素标注工具绘制道路掩膜。导出并整理为以下目录，图像与掩膜必须同名；掩膜为单通道 PNG：

```text
datasets/rural_road/
  train/images/  train/masks/
  val/images/    val/masks/
```

掩膜像素值固定为 `0=非路面`、`1=道路可行驶表面`、`255=不确定或遮挡忽略`。路肩、路边空地、院落、
人行道、田地和建筑前硬化地面不要因为颜色/材质相似就标成道路；车辆/行人遮挡区域可标为 255。
标注完成后，逐张复核掩膜与原图叠加图，尤其检查道路分叉处的可行驶范围。

## 微调与验证

v0.8.0训练前强制审计 `annotation_manifest.csv`：字段为image、mask、split、group_id、route_group、source_video、annotation_status。
所有掩膜须已复核并记为reviewed；同一行程/路线/源录像不得跨集合，像素完全相同的图像也不能跨集合。
图像和同名掩膜须位于对应集合的images/masks内。哈希不能检测所有近重复，仍需人工核查路线。
调色板PNG直接使用类别索引，不能转灰度亮度；全忽略掩膜拒绝训练。
结果会保存清单校验值、集合计数、种子、完整参数、基础模型配置校验值与逐轮验证指标。

脚本会检查图像/掩膜同名、尺寸相同和标签值合法；它用 B0 Cityscapes 权重初始化二分类 SegFormer，
训练集仅做左右翻转和轻微亮度/对比度扰动，并在独立验证集报告道路 IoU、精确率和召回率。

```powershell
python tools/audit_rural_dataset.py datasets/rural_road --out dataset_audit.json
python tools/train_rural_segformer.py --dataset datasets/rural_road `
  --base-model models/segformer-b0-finetuned-cityscapes-1024-1024 `
  --output models/segformer-rural-road --epochs 12 --batch-size 2
```

输出目录不能预先存在。先检查验证视频上的分割叠图和困难场景误检，再与原模型在同一帧集上比较；
不要用训练集指标选模型。替换 `configs/default.yaml` 中 B0 的 `model_dir` 与 `cpu_model_dir` 前，
先保留原权重以便回退。首轮评估建议关闭 B2 困难帧复核，避免原 Cityscapes B2 与乡村微调 B0 混用；
如果需要复核，再用同一标签规范微调并单独验证 B2。

本脚本不读取方向盘角真值，也不训练 Pure Pursuit 参数。要判断建议角是否准确，需要按视频时间同步采集
车辆转向传感器/CAN 数据；在采集并验证前，前轮角只是离线参考值。项目目前没有车辆通信接口，不能把 CSV 或界面值直接当作安全的实车控制命令。
