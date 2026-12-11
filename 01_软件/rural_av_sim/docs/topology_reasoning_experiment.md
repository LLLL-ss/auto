# TopoMLP++ 原理核对与走廊适配实验

日期：2026-11-11。基线为当前 v0.18.3；实验开关默认关闭。

## 原论文核对

Dongming Wu、Wencheng Han、Cheng-Zhong Xu、Jianbing Shen，*TopoMLP++: Toward Strong and Scalable Lane Topology Reasoning in Autonomous Driving*，IEEE TPAMI，48(11):14813–14827，2026。DOI：`10.1109/TPAMI.2026.3721163`。本轮通过 IEEE Xplore 正式全文核对第III节和第IV节，不能用初版 TopoMLP 的 README 代替 ++ 版论文。

原文地址：`https://ieeexplore.ieee.org/document/11643513/`。

- 第III-A节：由多视图图像和相机参数生成3D位置编码；车道用四个 Bézier 控制点表示，并转换为采样点。
- 第III-C节，式(7)–(10)：MLP预测车道间连接，新增几何损失为已知拓扑连接两端点的L1距离。该项只约束相连端点，不把所有邻近车道强制拉到一起。
- 第IV节：数据引擎用于伪标签去重、离群剔除和几何修正，服务后续训练。它不意味着每个视频帧都调用LLM来控制车辆。

## 此次迁移的实际边界

当前项目是单目前向录像的路面分割、几何参考线和运动预览，尚无该模型所需的多视图输入及车道连接训练标签。本轮没有接入论文的3D车道网络，没有训练MLP，没有计算有真值拓扑监督的式(9)训练损失，也没有进行伪标签再训练。因此本实验只能评价一种工程适配，不能评价完整TopoMLP++模型能否更好。

实验实现为“先当前帧验证、后候选关系评分”：

1. 按现有规则生成平行偏移候选，先检查连续完整车宽、横截面与内部路面。
2. 用校验后真实保留的可见弧长替代名义长度，避免不可用远端虚增候选得分。
3. 在与已跟踪路径的共同可见范围内，比较近远端局部切线，作为有上限的软代价。无重叠、反向点序或无有效历史时不给关系代价。这是时序几何启发式，**不是论文的相连车道端点L1损失**。
4. 选定后仍执行现有路面复核、来源确认和端点范围滤波；不新增道路像素，不缩窄参考车宽，不把障碍孔洞当成可连接道路。

实现位于 `ruralav/planning/geometric_reasoning.py` 与 `VisibleRoadGuidance._current`。`road_guidance.topology_reasoning: false` 为默认值；显式加载 `configs/topology_experiment.yaml` 才启用。

## 对照设计

第一阶段使用两段保存的规划输入作224帧配对回放。两次输入文件哈希相同，分别关闭/开启实验，比较共同有效帧上的横向几何变化、图形IoU变化、建议角连续性、缺失长度和几何阶段耗时，并逐帧检查当前路面覆盖及车宽。

第二阶段从原录像重跑完整流水线，使用独立进程加载备份的v0.18.3与开启实验的当前代码。六个连续窗口共816帧，覆盖截图路口、截图直行、另一急弯、既有右弯、雨刷以及额外左弯。原视频修改时间、大小、逐帧解码像素哈希和运行前后源码哈希均核验。额外左弯是未用于本轮改动的窗口，但属于既有开发录像，不是外部独立测试集。

第一阶段已显示可用率没有增加，路口横向变化P95由约0.442米变为0.500米，几何阶段中位耗时由约12.4ms变为32.2ms，故不按局部印象启用默认。最终完整流水线结果、对照图及剩余变化以项目根目录 `07_整理记录/TopoMLP几何推理实验/实验与验证报告.md` 为准。

这些米数依赖已有相机尺度估计，不是实际车辆横向误差。无同步轨迹/方向盘/车道真值，平滑度和语义掩膜覆盖不能替代准确率；较短、较直的走廊也不自动等于正确路线。

## 复现

```powershell
E:\Python\python.exe tools/evaluate_geometric_reasoning.py
E:\Python\python.exe tools/validate_topology_reasoning_release.py --mode before
E:\Python\python.exe tools/validate_topology_reasoning_release.py --mode after
E:\Python\python.exe tools/validate_topology_reasoning_release.py --mode compare
E:\Python\python.exe -m pytest tests -q
```

若仅在界面中手动对照，可在软件目录运行：

```powershell
E:\Python\python.exe main.py gui "D:\codex_paper\自动驾驶项目\02_原始数据\行车录像\云E29729_1.mp4" --config configs/topology_experiment.yaml
```

普通“启动软件.cmd”继续使用默认关闭配置。实验开关与对照记录供研究保留，不将未经改善的探索发布为新版优化。
