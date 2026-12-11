# 方向盘转角稳定性优化的开源依据与论文实验路线

核查日期为 2026 年 11 月 9 日，时区 UTC+8。GitHub 源码通过 API 解析到下列固定提交，引用链接均指向该提交。本文区分已经核实的已有做法、当前工程能够采用的方法和仍须实验验证的研究假设；未完成系统新颖性检索，也未判断或保证期刊录用。

## 当前项目需要先解决什么

项目 v0.12.0 的主读数来自视频偏航角速度和 OSD 车速的低侧滑自行车模型，而不是向车辆下发的控制指令。现有方法说明位于 `D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim/docs/steering_wheel_v0120.md`。方向盘角模型为 θ = i atan(Lr/v)，其中 L 是轴距，i 是转向比，r 是偏航角速度，v 是速度。当前默认 L=2.7 m、i=15 是参考值，不能当作录像车辆已标定参数。

因此，“数值跳动小”“估计准确”“车辆转向舒适”是三个不同验收问题。平滑方向盘估计曲线不会自动改变录像车辆的运动，也不能证明闭环舒适性已经提高。低速急弯确实可能需要较大的方向盘转角，目标应是抑制不合理的尖峰并保留真实幅度和响应，而不是统一把角度压小。

当 Lr/v 接近零时，∂θ/∂r 约等于 iL/v，偏航噪声随速度下降而放大。完整的一阶雅可比为

```
q = L r / v
dθ/dr = i L / [v (1+q²)]
dθ/dv = -i L r / [v² (1+q²)]
```

上述 θ 与 r 均使用弧度制，显示为度时还须乘 180/π。速度误识别、时间错位、相机抖动和参考转向比误差都可能造成过大角度。随机观测噪声与参考车辆参数造成的系统偏差要分别报告。

## 已核实的五个开源仓库

### commaai openpilot

- 固定提交为 `f5dfddb72afdc5182cb28b63b3c692a9f00535fe`，提交时间为 2026-11-08 23:19:24 UTC。
- 已读 [latcontrol_torque.py](https://github.com/commaai/openpilot/blob/f5dfddb72afdc5182cb28b63b3c692a9f00535fe/openpilot/selfdrive/controls/lib/latcontrol_torque.py)，`LatControlTorque.update` 中以曲率乘速度平方得到期望横向加速度，使用命令历史缓冲匹配横向时延，并对横向 jerk 做低通；见约第 59–105 行。
- 已读 [latcontrol_angle.py](https://github.com/commaai/openpilot/blob/f5dfddb72afdc5182cb28b63b3c692a9f00535fe/openpilot/selfdrive/controls/lib/latcontrol_angle.py)，角度控制把车辆安全限制与饱和状态反馈给控制逻辑。
- 许可为 [MIT](https://github.com/commaai/openpilot/blob/f5dfddb72afdc5182cb28b63b3c692a9f00535fe/LICENSE)。本次仅参考思想，没有将其车辆控制器直接复制到项目。
- 可借鉴的是明确时延、饱和状态和速度相关动力学；不能据此把“滤波加时延补偿”宣称为原创，也不能将控制端的横向舒适性结论转移到视频估计端。

### commaai opendbc

- 固定提交为 `27fa1c5d8eed3238a0a78c52ff5abb6cdc807bd2`，提交时间为 2026-11-08 00:12:00 UTC。
- 核心源码为 [opendbc/car/lateral.py](https://github.com/commaai/opendbc/blob/27fa1c5d8eed3238a0a78c52ff5abb6cdc807bd2/opendbc/car/lateral.py)。`apply_std_steer_angle_limits` 按速度插值打入与回正的不同限速；`get_max_angle_delta_vm`、`get_max_angle_vm`、`apply_steer_angle_limits_vm` 根据车辆模型把横向 jerk 和加速度约束换算为角度变化和幅度限制；见约第 121–171 行。`CurvatureSteeringLimits.apply_limits` 直接限制曲率和曲率变化；见第 49–66 行。
- 许可为 [MIT](https://github.com/commaai/opendbc/blob/27fa1c5d8eed3238a0a78c52ff5abb6cdc807bd2/LICENSE)。它是与 openpilot 分离维护的车辆接口与模型代码库。
- 可借鉴的是速度相关约束和独立的限制状态。源码中的常数属于其安全设计语境，不能直接当作本项目车辆已验证的舒适阈值。估计端若采用此类限制，应标为合理性先验，保留限制前角度与触发原因，避免掩盖快速真实转向。

### Autoware Universe

- 固定提交为 `ed3ce45ca43d93683b35906ef0492fefc45faeba`，提交时间为 2026-11-08 23:13:34 UTC。
- 核心源码为 [control/autoware_mpc_lateral_controller/src/mpc.cpp](https://github.com/autowarefoundation/autoware_universe/blob/ed3ce45ca43d93683b35906ef0492fefc45faeba/control/autoware_mpc_lateral_controller/src/mpc.cpp)。已核实初态时延补偿、输出饱和后低通、转角变化率约束、转角变化率与加速度代价。
- `MPC::addSteerWeightR` 在约第 892–932 行加入一阶和二阶差分惩罚；`MPC::calcSteerRateLimitOnTrajectory` 在约第 1042–1092 行从速度及曲率限制表中取较严格值。约第 866–870 行构造速率约束。
- 许可为 [Apache-2.0](https://github.com/autowarefoundation/autoware_universe/blob/ed3ce45ca43d93683b35906ef0492fefc45faeba/LICENSE)，上述具体源码文件也带 Apache-2.0 头。
- 在以后接入真车或模拟闭环时，可以把该模块作为强基线。现阶段没有必要为了“看起来先进”把整套 ROS 2 MPC 接到仅用于视频显示的角度估计器。MPC 加转角差分代价本身已是成熟方法。

### Nav2 Regulated Pure Pursuit

- 仓库为 `ros-navigation/navigation2`，固定提交为 `35d920348c447babf02889d82812993f3967298a`，提交时间为 2026-11-05 19:51:29 UTC。
- 已读 [regulated_pure_pursuit_controller.cpp](https://github.com/ros-navigation/navigation2/blob/35d920348c447babf02889d82812993f3967298a/nav2_regulated_pure_pursuit_controller/src/regulated_pure_pursuit_controller.cpp)，`getLookAheadDistance` 在第 133–142 行使用有上下界的速度相关预瞄距离；`applyConstraints` 在约第 372 行起调用曲率、障碍代价及终点接近速度调节。
- 已读 [regulation_functions.hpp](https://github.com/ros-navigation/navigation2/blob/35d920348c447babf02889d82812993f3967298a/nav2_regulated_pure_pursuit_controller/include/nav2_regulated_pure_pursuit_controller/regulation_functions.hpp)，`curvatureConstraint` 在第 41–50 行对急弯调低线速度。
- 本包许可为 [Apache-2.0](https://github.com/ros-navigation/navigation2/blob/35d920348c447babf02889d82812993f3967298a/nav2_regulated_pure_pursuit_controller/package.xml)，见 `package.xml` 第 9 行。整个 Nav2 仓库包含多种许可，不能笼统说全仓库只有 Apache-2.0。
- 可用于规划控制部分的速度相关预瞄与急弯减速基线。该实现主要输出机器人速度指令，不能直接当作汽车方向盘角真值估计器。速度相关 Pure Pursuit 也不能再作为本项目独立原创点。

### PythonRobotics

- 固定提交为 `61a8b0b106dfbac430711cb42f672b41fb1ec56c`，提交时间为 2026-11-04 05:49:26 UTC。
- 已读 [model_predictive_speed_and_steer_control.py](https://github.com/AtsushiSakai/PythonRobotics/blob/61a8b0b106dfbac430711cb42f672b41fb1ec56c/PathTracking/model_predictive_speed_and_steer_control/model_predictive_speed_and_steer_control.py)。第 27 行定义输入差分权重 `Rd`；第 53 行定义最大转角变化率；`linear_mpc_control` 在第 246 行起建立问题，第 273–275 行显式加入控制差分代价和转向速率约束。
- 许可为 [MIT](https://github.com/AtsushiSakai/PythonRobotics/blob/61a8b0b106dfbac430711cb42f672b41fb1ec56c/LICENSE)。
- 适合搭建可读、可复现实验的模拟基线，不能代替车辆标定、执行器建模和闭环实测。使用其例程后调整几个权重，不足以形成论文创新。

## 当前工程宜采用的改进

建议按因果链处理问题。首先检查偏航和车速的时间戳、符号、单位、OSD 新鲜度以及车辆参数；然后在观测层抑制孤立错识别和运动离群，而不是只在最终显示角上低通。特别要防止低速除法把小偏航噪声放大为大方向盘角，也不能悄悄把真实车速换成固定下界后当作无偏估计。

估计层可以根据速度、运动观测质量和噪声传播调整信任程度，结合短时持续性证据区分孤立尖峰与真实入弯。角速度和角加速度先验必须按实际帧间隔计算，跳帧、暂停、倒退、跳转和缺失恢复都需要明确状态规则。失去可辨识条件时允许输出为空，不能把保持的旧数值冒充当前角度。

应同时输出原始模型角、稳定估计角、数据来源、速度和偏航输入、观测是否有效、限制或拒绝原因、参考车辆参数、滤波状态及估计不确定性说明。真实传感器数据与视频估计保持独立来源，不能无提示把传感器真值压缩成一条“更好看”的曲线。

以上属于有依据的工程改进。只有在得到同步真值后，才能检验“更平稳时仍保留真实急弯幅度与响应”的结论。

## 能支撑论文的问题与尚未完成的工作

可研究的具体问题是：在低速、车速 OCR 错误和视觉运动退化共同存在时，如何联合决定方向盘角估计、输出可信度和拒绝输出，使误差、可用率及响应延迟达到更好的折中。潜在方法可以包含异方差观测模型、可辨识性门控和带有物理先验的鲁棒因果状态估计。速度条件化、滤波、离群剔除和速率限制分别都已有大量工作；把它们串联并起一个新名称，不能证明方法新颖。

若进一步输出置信区间，必须用独立标定集校准覆盖率，按速度和场景分别检验。由启发式噪声传播得到的 sigma 不能直接称为统计置信区间；具有时间依赖和分布变化的道路序列也不能直接套用独立同分布覆盖保证。需要针对拟议数学形式继续检索同类估计与门控方法，本次来源核查未完成这一新颖性证明。

如果论文主张“像老司机”或“舒适驾驶”，研究对象必须扩展为实际规划控制，并采集多个驾驶人的转向与车辆运动记录。人工角度的相似度、横向误差、横向加速度、jerk 和主观舒适评价要分别报告；安全性不能由单一平滑指标替代。单纯录像后处理更适合表述为“稳健方向盘角估计”，而不是“人类驾驶风格控制”。

## 实验矩阵与判定规则

| 需要检验的问题 | 至少比较的基线 | 主要指标 | 防止错误结论的检查 |
|---|---|---|---|
| 角度估计更准确 | 原始 i atan(Lr/v)、当前 v0.12、固定低通、因果 1 Euro、鲁棒中值加低通 | 方向盘角 MAE、RMSE、P95绝对误差、按弯向和速度分层的偏差 | 所有方法用相同因果输入、相同车辆参数、相同可用片段；另报拒绝率 |
| 尖峰减少且真实急转保留 | 去除观测门控、去除速度条件、去除变化率或加速度先验等消融 | 最大单帧变化、P95变化率、转角峰值误差、入弯和回正延迟 | 不允许只比较曲线总变差；常数零输出会很平滑但无效 |
| 置信度有意义 | 固定置信度、仅视觉质量、仅解析噪声传播 | 覆盖率、区间宽度、risk coverage 曲线、分层校准误差 | 校准集和测试集按行程分开；拒绝样本数量及原因完整保留 |
| 对未见条件稳健 | 固定车辆固定场景模型、相同参数预算的强基线 | 低速、直道、连续S弯、光照变化、颠簸、遮挡、丢帧的分层表现 | 以行程、日期、路线或车辆划分，不能随机打散相邻帧 |
| 真的改善车辆控制 | Pure Pursuit、Stanley、带差分代价的MPC、Autoware风格MPC基线 | 横向误差、越界或接管、横向加速度、jerk、求解时延P95及超时率 | 这是后续闭环实验；视频估计稳定性不能替代该行证据 |

先明确误差与延迟允许退化多少，再在验证集选择参数；最终测试集只用于一次封存评估。以行程为重采样单位报告 bootstrap 区间或采用匹配行程统计，避免把高度相关的逐帧数据误当成大量独立样本。样本规模根据先导试验的方差与期望效应确定，不预先杜撰显著性或提升比例。

当前项目提供的四段录像没有同步方向盘真值，因此可验证因果性、数值稳定性、有效率及显示导出一致性，不能单凭它们报告真实角度准确率或人类驾驶舒适性。录制本车 CAN 方向盘角、车速、IMU 和帧时戳，测出时差并校准车辆参数，是下一步最有价值的数据工作。

公开数据可先检查 [comma2k19](https://github.com/commaai/comma2k19/blob/4c7f1a6e1957745beadc1def0e7225f559b09a2a/README.md)。该固定提交的 README 第 53 行说明处理日志含设备启动时钟，第 66–70 行列出 CAN `car_speed (m/s)` 和 `steering_angle (deg)`，第 123–126 行列出相机帧时戳。仓库提交为 `4c7f1a6e1957745beadc1def0e7225f559b09a2a`，仓库许可证为 MIT。使用前仍需核对记录中 steering_angle 的实际定义、零点和符号及数据下载使用条件。它主要是加州高速通勤，不能覆盖乡村低速急弯；也不能把其中的 CAN 速度输入与本项目的 OSD 速度输入不加区分地比较。建议分别设置 CAN 速度的理想输入组与受控速度错误组，再用本地同步日志验证真实 OSD 链路。

中科院二区是期刊分区，不是算法分数。本次没有在线核实任何目标期刊的最新中科院分区，也不沿用设计文档中的旧版分区作为当前事实。能否投稿和录用取决于新颖性、独立数据、强基线、消融、统计证据和写作质量；当前工程改进不能等同于已经满足二区要求。

## 核实过的文献

1. Géry Casiez, Nicolas Roussel, Daniel Vogel. **1€ Filter A Simple Speed Based Low Pass Filter for Noisy Input in Interactive Systems**. CHI 2012. [DOI 10.1145/2207676.2208639](https://doi.org/10.1145/2207676.2208639)。已核对 Crossref 元数据与[作者方法页](https://gery.casiez.net/1euro/)。适用于因果速度自适应滤波基线；原文讨论噪声与延迟的权衡，不构成本项目车辆舒适性证据。
2. Steve Macenski, Shrijit Singh, Francisco Martín, Jonatan Ginés. **Regulated pure pursuit for robot path tracking**. Autonomous Robots, 2023. [DOI 10.1007/s10514-023-10097-6](https://doi.org/10.1007/s10514-023-10097-6)。已核对 Crossref 和 Nav2 对应源码。用于曲率与风险调速的规划控制对照。
3. Lukas Hewing, Juraj Kabzan, Melanie N. Zeilinger. **Cautious Model Predictive Control Using Gaussian Process Regression**. IEEE Transactions on Control Systems Technology, 2020. [DOI 10.1109/TCST.2019.2949757](https://doi.org/10.1109/TCST.2019.2949757)，[arXiv 1705.10702](https://arxiv.org/abs/1705.10702)。已核对 Crossref 题名、作者、刊物和年份及 arXiv 官方题名。说明模型不确定性进入预测控制已有研究；本项目没有因此实现其 GP 或风险约束控制。
4. Alexander Liniger, Alexander Domahidi, Manfred Morari. **Optimization based autonomous racing of 1 43 scale RC cars**. Optimal Control Applications and Methods，2014 年在线发表。 [DOI 10.1002/oca.2123](https://doi.org/10.1002/oca.2123)。已核对 Crossref 题名、作者及摘要。其约束优化闭环实验可帮助设计控制强基线；竞速任务与低速舒适驾驶并不等价。
5. Laurin Vasile, Naramsen Dinkha, Barbara Seitz, Christoph Däsch, Dieter Schramm. **Comfort and Safety in Conditional Automated Driving in Dependence on Personal Driving Behavior**. IEEE Open Journal of Intelligent Transportation Systems, 2023. [DOI 10.1109/OJITS.2023.3323431](https://doi.org/10.1109/OJITS.2023.3323431)。已核对 Crossref 题名、作者、年份和刊物。可作为驾驶风格、舒适与安全评价的相关文献入口；本次未阅读全文，不引用其中未核实的实验细节或数值结论。

上述 DOI 和源码来源已在 `D:/codex_paper/output/steering_research_sources/` 保存核查材料。未把任何开源项目已有功能标为本项目原创；未生成或虚构实测效果。
