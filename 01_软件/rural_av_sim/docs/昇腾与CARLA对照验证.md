# 昇腾 910B2 部署与相机模式一致性验证

**2026-12-28 的三轮闭环均未通过全图验收。** 第三轮驶过了前两轮误停的广告旗路段，在下一个路口提前停车。离线回放时，11 种配置都重现了五次刚恢复巡航又等待的情况。保留 0.6 秒视觉时限和停车保护。当前证据支持继续做离线分析与仿真，尚不足以启用实车自动输出。

## 2026-12-28 共享相机链路复测

### 首次制动和持续等待

三轮均从 Town10HD_Opt 的默认起点 83 启动，配置 16 辆车、24 名行人。无导航，车辆按相机图像和自身反馈行驶。三个记录中所有自动输出帧均有视觉输入，未向规划输入场景物体距离、地图路线或仿真灯态。里程由车速对时间积分估算，延迟取自动输出帧的第 95 百分位。每轮在试验结束时核对空挡和零车速。

| 轮次 | 自动输出时间 | 估算里程 | 画面延迟 P95 | 最长连续等待 | 观察结果 |
|---|---:|---:|---:|---:|---|
| 第一轮 | 156 秒 | 122 米 | 324 毫秒 | 92.3 秒 | 第 280 帧仍建议巡航，视觉过期先触发松油，后续广告旗被读成黄灯 |
| 第二轮 | 285 秒 | 104 米 | 356 毫秒 | 186.8 秒 | 39 次首次停车指令中，36 次视觉期限最先到达。另一角度的广告旗影响复驶 |
| 第三轮 | 347 秒 | 193 米 | 359 毫秒 | 215.5 秒 | 10 次首次停车指令中，4 次视觉过期，6 次来自等待目标。远处信号不稳定，车辆未通过路口 |

三轮记录的碰撞数、车端看门狗触发数均为零。视觉目标过期由客户端控制器处理，车端看门狗无需同时触发。以上指令次数包括行进中触发保护后很快恢复的情形。动态交通、并行计算负载及代码版本在各轮间有变化，不能把里程差直接视为修复收益。

第三轮第 421 帧确认黄灯时尚无可靠停止线。第 576 帧确认绿灯，之后多次因新画面出现黄灯或灯色冲突重新等待。第 612 帧起持续等待到结束。第 627 帧视觉估算车头距人行横道近端仍有 19.3 米，这个数值不能作为实测停止线距离。进入等待后，远处标线重新出现也不能成为红灯起步的依据。

### 同画面、同车速的对照

- 将第三轮第 560 至 613 帧的原图、曝光时间和车速交给 [compare_camera_profiles.py](../tools/compare_camera_profiles.py)，统一镜头标定，在本机 CUDA 上关闭车辆连接。11 种配置的 54 帧比较字段一致，包含 39 帧等待、15 帧巡航。52 个可比控制角的最大差为 0°。第 576、583、590、601、611 帧恢复巡航，分别过 0.52、0.75、0.71、1.31、0.25 秒重新等待。回放出现一次 NMS 超时警告。回放从片段起点重置状态，部分单帧原始灯色与在线记录有差异。
- 本机实拍录像从第 1880 帧起每隔 4 帧取一帧，共 20 帧，假设 25 km/h。11 种配置得到相同的 19 帧巡航和 1 帧等待。片段未检出稳定灯色，不能证明能在真实路口安全起步。解码器报告 H.264 VUI 提示，取帧完成。
- 用两轮原图及原灯框隔离复核广告旗。第一轮第 285 至 713 帧和第二轮第 395 至 1252 帧的原始误黄分别由 108、10 帧降为 0。该对照固定检测框，只检验灯色判断。复核限于无已确认信号、无冲突且存在重复图案的孤立候选，不提供绿灯许可。
- 低矮障碍物回放采用原始车速和图像。guin 第 160 至 511 帧中，原记录从第 187 帧起持续等待。修改后这 325 帧中有 9 帧建议减速，其中第 287 至 288 和 395 至 396 帧连续通过路面与高度复核，下一帧测距质量降低后重新等待。停车时允许标线拟合和高度复核同时积累，未确认的障碍物仍然阻断通行。稳定通过小障碍物尚未验收。

### Linux 双昇腾离线性能

以 `715995b` 为本轮起点。两张 910B2 各用独立进程运行完整五模型，配对 CUDA 与两卡使用相同的 23:33 中间快照、权重、图像与曝光间隔。选择 guim、guin、guih、guio 各 80 帧，速度固定为 10 km/h。该包未包含之后的广告旗复核和新增报告字段。仅上传仿真离线包，未上传实拍录像或连接实车。

| 设备及版本 | 帧/秒 | P50 毫秒 | P95 毫秒 | P99 毫秒 | 相邻处理合计超过 600 毫秒 | 四帧落在 750 毫秒内 |
|---|---:|---:|---:|---:|---:|---:|
| 本机 CUDA 基线 | 5.118 | 187.3 | 263.7 | 295.3 | 0/316 | 296/308 |
| 本机 CUDA 配对版 | 4.289 | 227.2 | 298.3 | 330.2 | 3/316 | 223/308 |
| 昇腾 0 | 4.394 | 218.9 | 283.2 | 297.6 | 2/316 | 236/308 |
| 昇腾 1 | 4.254 | 228.3 | 278.2 | 294.2 | 2/316 | 224/308 |

同一片段内按串行处理时间估计两个相邻结果能否覆盖视觉时限，以及四次采样之间的三个间隔能否落入普通灯色确认窗口。不含采集、网络、排队、反馈和执行时间，不能换算为实际制动次数。两卡独立吞吐不能相加作为单车帧率。本机两轮并行负载不同，未证实整套系统提速。

两卡除耗时外逐帧输出一致。配对 CUDA 与两卡均为 78 帧等待、189 帧巡航、53 帧减速，314 个可比控制角最大差 0°。49 帧红灯、13 帧黄灯、258 帧无灯，未覆盖绿灯。318 帧的障碍物框或测距等证据存在差异，其中 guin 第 170、171 帧昇腾各少检出一辆通道外车辆。12 帧停车距离不同，最大差约 3.13 厘米。跨设备逐字段一致性尚未通过。

云端临时工作目录已清理，23:46 再次查询为已关机。三次从启动保护到确认关机的区间共 456 秒，按整机每小时 9.40 元折算约 1.19 元，以平台账单为准。此次未测试公网实时控制或车载昇腾。

### 测试覆盖范围

应用测试通过 11,417 项、跳过 52 项、有 1 条警告。CARLA 工具测试通过 680 项、跳过 24 项，车载服务端测试通过 928 项。应用全套测试启动后有增量修改，另对最终灯色、障碍物、车端日志等模块复测 462 项，对离线包、回放及配置比较复测 195 项，均通过。各批次有重叠，不能累加。

### 如何定位下一次停车

启用车辆逐帧记录后，在 [车辆日志](../ruralav/vehicle/link.py) 中按 `STOP` 事件的 `first` 和 `trigger.frame_idx` 找到首次停车指令。结合对应的 `FRAME` 区分视觉、反馈、目标和看门狗的剩余时间，再沿后续帧检查灯色、道路和障碍物的复驶限制。离线报告的 `advice_transitions` 记录规划建议的变化，实际是否松油或制动仍以发送记录为准。下次闭环应同时核查停车位置、绿灯后的持续移动和真正通过路口，再扩大地图覆盖。

## 2026-12-21 参考包及历史验证

以下复现命令、离线包和闭环结果对应 12 月 21 日的版本。旧包不包含本次修复。

### 运行入口

1. 从项目根目录的 [启动软件.cmd](../../../启动软件.cmd) 选择录像、实时画面或 CARLA。所有入口默认使用共用视觉规则。[启动灯组复核.cmd](../../../09_模拟软件/CARLA/启动灯组复核.cmd) 兼容以前的快捷方式，直接调用常规视觉入口。原来的模拟器专用识灯开关已移除。
2. 在相同车速、相机参数和图像上检查模式差异时，使用 [compare_camera_profiles.py](../tools/compare_camera_profiles.py)。它只读取本地录像，在内存中关闭车辆连接，输出各配置的逐帧对照。现成的结果见 [48 帧汇总](../outputs/carla_shadow/ascend_910b2_results/camera_modes48.json)。
3. 昇腾使用 [910B2 统一验证包](../outputs/carla_shadow/RuralAV_Ascend_910B2_统一验证.zip)。含五份模型权重、三张仿真单图、六段共 132 帧仿真图、速度和相对时间、CUDA 参考结果及校验清单。不含实车录像、现场调车文件或底盘连接实现。只在获授权的项目内使用，按模型许可管理。
4. 查阅 [跨设备逐帧比较](../outputs/carla_shadow/ascend_910b2_results/comparison132.json)、[25 段回放与闭环结果](../outputs/carla_shadow/ascend_910b2_results/replay25.json) 和 [移动场景截图](../outputs/carla_shadow/pairI_review.jpg)。大型结果和权重保存在本机，源码仓库不自动携带这些文件。

## 共用流程与允许的差别

| 环节 | 所有模式共用 | 需要适配的部分 |
| --- | --- | --- |
| 输入 | 当前图像、有效时间和可用车速 | 录像时间轴、实时取最新帧、车速记录或设定值、仿真反馈、相机和车身标定 |
| 感知 | 道路分割、目标和异物、深度、雨刷遮挡、灯色、双灯复核及车道边界 | 设备执行精度、并发调度和适配镜头的路面扫描范围 |
| 规划 | 前车与行人、斑马线、侧路口等待、行驶走廊、转角建议 | 导航模式可加路线目标。路线红灯、黄灯和未知限制可把通行建议改为等待，不能伪造视觉灯色或解除视觉停车 |
| 输出 | 停车与复驶条件、异常时的保护规则 | 各底盘的单位、限幅、反馈和连接方式。离线包不发送指令 |

共用默认值见 [default.yaml](../configs/default.yaml)。`obstacles.traffic_lights.compact_pair_recheck` 默认为真，离线工具可显式关闭以做对照。小型双灯复核检查两枚发光点、灯壳和暗孔、已有检测框、位置连续性和冲突灯色。已确认的配对红灯需要新的配对绿灯证据才能解除。遮挡、异常时间间隔或转向会打断连续投票。贴边车辆允许额外检查一个 0.25 米采样间隔，仍要求两侧标线、可靠拟合和逐行路面支持。当前方分叉无法判断时，绿灯本身不构成直行依据。

`device: auto` 的入口可以通过进程环境变量 `RURALAV_DEVICE=npu:0` 统一选卡。显式配置和命令行覆盖优先。未指定时保持原有的自动设备选择。显式指定不可用的 NPU 或 CUDA 会报错。昇腾使用 torch_npu、FP32、单进程、常规深度推理，禁用 CUDA Graph 和混合精度。YOLO 前向在 NPU 上运行，解码后的筛选、非极大值抑制和坐标还原由主机执行。B2 道路复核按需触发。

| 配置 | 用途 | 设备 |
| --- | --- | --- |
| [carla_cuda.yaml](../configs/carla_cuda.yaml) | 仿真录像离线基准 | CUDA |
| [cloud_ascend.yaml](../configs/cloud_ascend.yaml) | 云端验证 | npu:0 |
| [vehicle_ascend.yaml](../configs/vehicle_ascend.yaml) | 车端同型号设备离线验收 | npu:0 |

零速含义仍按来源保留。录像原车或操作员给定车速为零时，默认保持停车。仿真车遥测零速表示车身静止，满足起步条件后允许恢复。实车协议还保留起步后延迟加油的保护。以上差异都在车辆目标或执行层，不能直接按界面巡航建议判断实际起步。

三份配置均设 `vehicle.enabled=false` 与 `transport.dry_run=true`。本次两份昇腾配置分别在**云端**两张卡上运行。车端配置名仅说明用途。项目没有改动实车调车文件，也没有打开实车连接。

## 在昇腾复现 12 月 21 日的参考包

本次在现有开发环境 `carla-segformer-ascend` 上使用两张 Ascend 910B2，每卡 64 GB。用两个独立进程各运行整段回放。ARM64 环境为 Python 3.9.2、torch 2.1.0、torchvision 0.16.0、torch-npu 2.1.0.post8、transformers 4.41.2、ultralytics 8.4.199。在项目目录另装 lap 0.5.12，未替换厂商环境。结果已取回，2026-12-21 通过 Edge 刷新确认实例已关机，列表时间为 14:47:37。

[校验记录](../outputs/carla_shadow/ascend_910b2_results/package_verification.json) 中的 ZIP SHA-256 为 `abbe90f7ebb072afd5cfbf4f5622dabe53c02a8d70e4ec9c433f77011f51e364`。单独解压验证了清单所列 243 项。与云端校验的 242 项相比，241 项完全一致，更新了 README，增加一份完整 CUDA 回放参考。模型、包内运行代码、配置及仿真输入均与云端验证版一致。解压后又用车端配置显式选择 CUDA 做了[独立复跑](../outputs/carla_shadow/ascend_910b2_results/kit_readback_cuda.json)，132 帧五项输出和 120 帧可比角度都与包内参考一致。

本次云机保留工作目录 `/root/ruralav_camera_1221_1338`，其中已有 `deps` 和 `run_offline.sh`。下面的命令用于新版 ZIP 的解压目录，采用这台云机的依赖路径。迁移时按目标环境修改路径，先核对驱动、CANN 与 PyTorch 组合。包内不带驱动、CANN 或 Python 环境。新目录缺少 lap 时可在当前项目下单独安装 `python -m pip install --target ./deps --no-deps lap==0.5.12`。

```bash
sha256sum -c SHA256SUMS
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/av_v2_deps:$PWD/deps:${PYTHONPATH:-}
export PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR=$PWD/.yolo HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
npu-smi info
python -c "import torch, torch_npu, lap; print(torch.__version__, torch_npu.__version__, torch_npu.npu.device_count(), lap.__version__)"
python tools/benchmark_perception.py --config configs/cloud_ascend.yaml --device npu:0 --out results/npu0 --reference reference/cuda.npz --repeats 4 frames/01.jpg frames/02.jpg frames/03.jpg
python tools/benchmark_pipeline.py --config configs/cloud_ascend.yaml --device npu:0 --out results/cloud.json --reference reference/pipeline_cuda.json
python tools/benchmark_pipeline.py --config configs/vehicle_ascend.yaml --device npu:0 --out results/vehicle.json --reference reference/pipeline_cuda.json
```

如有第二张可见卡，最后一条命令可另开进程改用 `--device npu:1`。同一设备部署时无需两张卡。实车应在车上本地推理。此包不含 OM、ACL 和 MindIE 适配，也不让公网连接参与底盘控制。

## 12 月 21 日历史结果

### 同一段真实录像经过九种配置

在本机 CUDA FP32 使用三段已有录像，各抽取 16 帧。在同一镜头和道路扫描参数、相同时间、相同假设车速下，逐一运行普通回放、实时预览、实车摄像头、CARLA 车道、纯视觉、导航，以及 CUDA、云端昇腾和车端昇腾三个离线配置。这里把后端统一为本机 CUDA，专门检查配置造成的差异。网络从图像重新推理，未注入仿真对象、导航信息或检测框。

| 输入 | 车速设定 | 每种配置的结果 |
| --- | ---: | --- |
| [低位摄像头录像](../outputs/carla_shadow/ascend_910b2_results/local_camera16.json) | 10 km/h | 1 帧等待，15 帧巡航 |
| [道路录像 A](../outputs/carla_shadow/ascend_910b2_results/local_roadA16.json) | 25 km/h | 1 帧等待，15 帧巡航，含车辆和行人检测 |
| [道路录像 B](../outputs/carla_shadow/ascend_910b2_results/local_roadB16.json) | 25 km/h | 1 帧等待，15 帧巡航 |

九种配置在 48 帧上记录的字段逐帧相同，45 帧可比转角的最大差为 0°。这些片段均未检测到信号灯。这里没有测量实时丢帧、真实车速或制动。另有[共用规则测试](../tests/test_shared_camera_modes.py)用相同网络观测检查转弯、车辆切入、前车、行人、红绿切换和侧路口。

### 同一段仿真录像经过 CUDA 和两张昇腾卡

六段共 132 帧，涵盖灯组、行人、前车和右弯。使用同一仿真标定、相对时间、原始速度和五个权重，场景之间重置跟踪。每个进程独立读取图像，重新跑网络。只统计预热后的 `Pipeline.process`，不含相机采集、解码、显示、网络与底盘响应。两张云卡并行跑各自任务，本机首轮还有其他回放负载。结果适合判断本次环境的耗时范围。

| 设备与报告 | 中位耗时 | P95 | 按总处理时间折算 |
| --- | ---: | ---: | ---: |
| [本机 CUDA](../outputs/carla_shadow/ascend_910b2_results/pipeline_cuda132.json) | 156.32 ms | 246.90 ms | 5.80 帧/秒 |
| [本机复测](../outputs/carla_shadow/ascend_910b2_results/cuda_repeat132.json) | 177.58 ms | 275.32 ms | 5.41 帧/秒 |
| [云端 910B2 第 0 卡](../outputs/carla_shadow/ascend_910b2_results/cloud132.json) | 323.87 ms | 396.04 ms | 3.09 帧/秒 |
| [云端 910B2 第 1 卡，车端配置](../outputs/carla_shadow/ascend_910b2_results/vehicle132.json) | 259.64 ms | 326.81 ms | 3.70 帧/秒 |

- 各次均为 94 帧 WAIT、30 帧 CRUISE、8 帧 STOP。灯色为 51 帧无、39 帧黄、29 帧红、13 帧绿。逐帧比较灯色、行驶建议、道路引导有效性、转向有效性和目标类别列表，五项差异均为 0。120 帧可比方向盘转角与 CUDA 最大差约 0.000294°。
- 内部道路复核有 1 帧差别。CUDA 两次各触发 33 次，NPU 各触发 32 次。`light_pairH_18264.jpg` 上只有 CUDA 触发复核，最终都判红灯、等待、转角 0°。类别列表相同也不能代表每个框或深度完全相同。
- **时间风险**。离线回放保留了原始时间戳。普通灯色需要 0.75 秒内至少 4 次同色观测。按各自的实测用时，假设一帧算完立即采下一帧，114 个不跨场景的四帧窗口中，本机两次分别有 111 和 102 个满足时间要求，两张昇腾分别只有 3 和 19 个。双灯还有更严格的空间与连续性规则，可使用单独时间窗。这只是时间条件估算，不能作为漏检率。车端需要实测取帧和处理调度，当前尚未达到 10–15 帧/秒的优化目标。

#### 本机 CUDA 加速配置复测（2026-12-21）

使用相同的 132 帧清单（SHA-256 `550f2067b63d8e229ad4f258bae961d95ea55378798a78e6b49822fd7daaf8ad`）和相同模型权重，对比 FP32 eager 基线与当前 CUDA 实时加速配置。两次都只统计预热后的 `Pipeline.process`，不含摄像头采集、解码、显示和车辆响应；车辆接口保持关闭。

| 配置与报告 | P50 | P95 | 吞吐率 |
| --- | ---: | ---: | ---: |
| FP32 eager，[基线](../outputs/carla_shadow/local_opt_1221/current_cuda132.json) | 200.438 ms | 281.537 ms | 4.709 帧/秒 |
| CUDA Graph 与 FP16，[复测](../outputs/carla_shadow/local_opt_1221/cuda_realtime132.json) | 81.153 ms | 123.584 ms | 11.078 帧/秒 |

加速配置比基线约快 2.35 倍。五个推理模块均成功捕获 CUDA Graph；分割、通用障碍物、异物和深度推理启用了 FP16。132 帧的灯色、通行建议、引导有效性、转向有效性和目标类别列表均逐帧一致，120 个共同有效转角的最大差为 0°。该对照检查的是记录字段，不能推出检测框位置或深度像素完全相同，也不能代表摄像头到执行器的整车帧率。`tests/test_shared_camera_modes.py` 本次定向运行 5 项通过。

**昇腾状态**。既有 910B2 结果仍是先前的 FP32 配置记录。本次 CUDA Graph 与 FP16 加速配置尚未在 910B2 上复测，标记为待测；按当前安排未启动云端实例。

### 模拟实时取帧的结果

[时间对照工具](../tools/compare_camera_cadence.py) 读取 4 段各 8 秒的原始仿真相机录像。按仿真遥测插值估计图像时刻，采用曝光时已经获得的车速。每轮从一段实测处理耗时记录的开头读取，算完一帧再选最新可用帧。实际推理统一在本机 CUDA FP32 完成。不同列只改变取帧时机，未把地图、灯态或原始检测框输入模型。该方法忽略传输、解码等额外耗时，不能视为在昇腾上测到的相机延迟。

| 从场景转绿至首次输出绿灯 | 本机首测耗时 | 本机复测耗时 | 云端 0 卡耗时 | 云端 1 卡耗时 |
| --- | ---: | ---: | ---: | ---: |
| 静止等灯 H | 0.58 s | 0.86 s | 1.44 s | 1.06 s |
| 移动接近 I | 0.64 s | 0.76 s | 1.34 s | 0.97 s |
| 静止等灯 J | 0.66 s | 0.78 s | 1.36 s | 0.99 s |
| 远处小灯 light9 | 未确认 | 0.76 s | 未确认 | 未确认 |

![四种处理速度下的最新帧识灯对照](../outputs/carla_shadow/ascend_910b2_results/timing_comparison.png)

[逐帧记录](../outputs/carla_shadow/ascend_910b2_results/cadence_final.json) 和 [分段汇总](../outputs/carla_shadow/ascend_910b2_results/cadence_summary.json) 显示，light9 在云端 0 卡耗时下抽到 26 帧，单帧结果全部是黄灯候选，始终达不到 0.75 秒内确认四次的条件。实际为红灯的 14 帧中有 12 帧上游给出巡航建议。因此即使没有把红灯认成绿灯，也必须检查起步目标。

**共用车辆输出保护** 已加入 [VehicleLink](../ruralav/vehicle/link.py)。控制器尚未行驶、原目标允许起步，而且当前直行画面出现尚未确认的红黄灯候选时，改为刹车等待。只在新的有效画面同时满足已确认绿灯、当前单帧绿灯、非转弯、当前观测和已有放行检查时解除。旧绿灯、暂停、漏检、单帧绿灯都不能解除。保留已有停车和急停优先级，不因一帧候选灯向行驶中的车辆追加制动。误检也可能让车辆持续等待，届时应人工接管。此保护只管起步，不能补救所有移动中漏灯、完全没有灯候选或错误标定的情况。它在本机项目的车辆连接层生效，离线 ZIP 不包含这一层。

[起步压力回放](../outputs/carla_shadow/ascend_910b2_results/start_guard_final.json) 把上述 16 组时序共 636 帧的单帧灯色、确认灯色、观测年龄和行驶建议送入五种输出配置，其中 344 帧发生在场景红灯期间。测试固定为已刹车、可提供转向，模拟器回报车速 0，其他模式给定 10 km/h 以免被手动零速保护提前拦截。未连接车辆。每种配置下，红灯期间映射出的 26 帧潜在行驶目标均被新保护拦住，剩余 0 帧。13 组在后续绿灯期间出现过允许行驶的目标。另 3 组来自 light9，仍无法确认绿灯。这里测的是车辆目标，未改变上游的视觉输出。另有 [16 项起步测试](../tests/test_camera_start_signal.py)。

### 双灯复核的收益和局限

25 段共 5,339 帧，其中 19 段有信号灯真值。比较组都使用同一张 JPEG、已存的正分检测框和原始偏航率，只切换双灯复核。真值只用于评分。相机帧通过时间戳插值匹配，有一帧未匹配，已跳过并清空投票。片段中包含调试数据和重复场景。

| 对照指标 | 关闭复核 | 开启复核 |
| --- | ---: | ---: |
| 红灯期间判绿 | 0 / 2,940 | 0 / 2,940 |
| 红灯期间判红 | 1,115 / 2,940 | 2,006 / 2,940 |
| 转绿满 1 秒后判绿 | 682 / 998 | 808 / 998 |

新增判红集中在 pairA 和 pairG，新增判绿集中在 light9。开启复核后仍有 762 帧红灯判为无灯、166 帧判黄、6 帧未知。仅重用旧检测框时，light9 转绿满一秒后的 126 帧全部判绿。换成重新跑网络的 42 帧节选，只有 39 帧黄和 3 帧无。两组输入长度与历史状态不同。不能用规则回放推断完整系统或实车的准确率。

### CARLA 闭环与复测

| 场景 | 最小红灯间距 | 转绿至视觉确认 | 转绿至起步 | 结果 |
| --- | ---: | ---: | ---: | --- |
| [74 号点移动接近 I](../outputs/carla_check/guic21b_light_pairI/result.json) | 13.20 m | 0.69 s | 1.27 s | 未通过，复驶不足 2 米又停车 |
| [153 号点静止等待 J](../outputs/carla_check/guic21b_light_pairJ/result.json) | 20.52 m | 0.91 s | 3.79 s | 通过，复驶 2.17 米 |
| [74 号点移动接近 K](../outputs/carla_check/guic21b_light_pairK/result.json) | 21.23 m | 0.85 s | 1.71 s | 加入起步保护后通过，停车点较远 |
| [153 号点静止等待 L](../outputs/carla_check/guic21b_light_pairL/result.json) | 20.52 m | 0.94 s | 3.00 s | 加入起步保护后通过，复驶 3.39 米 |

[版本与结果汇总](../outputs/carla_shadow/ascend_910b2_results/closed_loop.json) 显示 K 和 L 的 196 份版本文件与当前代码一致。I 和 J 与最终版只相差车辆连接层的起步保护。四次都无碰撞、无驶离道路采样，均未进入路口。最新的静止等灯 L 有一条记录显示起步保护拦截，随后正常确认绿灯并恢复。K 的停车位置比 I 远约 8 米，结束时车头距路口仍有 20.5 米，没有覆盖 I 的近处失效位置。不能把 K 通过归因于起步保护，也不能认定 I 的问题已经解决。

前一轮移动场景 G 在红灯前停车后因识红不连续而超时，修正了共用规则对小型灯顶部两枚红芯的判断。在 I 中，红灯停车和转绿识别均成功，复驶约 1.19 米后又停住。

[截图与车道记录](../outputs/carla_shadow/pairI_review.json) 显示 I 第 107 帧仍为绿灯，左侧标线连续段仅 2.25 米，右侧 7.75 米。此时 [侧路口保护](../ruralav/perception/side_opening.py) 已确认疑似左侧开口，现有证据不足以排除分叉，系统撤销转向建议并请求人工接管。最后一帧左侧连续段仍只有 2 米。保留该保护，后续应专门验证虚线、真实分叉、横穿行人及遮挡下的直行路径判断，不能用单个绿灯或仿真路线强制恢复。

![移动接近时的四个观测时刻](../outputs/carla_shadow/pairI_review.jpg)

### Autoware 接口与控制

- 按 [Autoware ColorClassifier](https://github.com/autowarefoundation/autoware_universe/tree/main/perception/autoware_traffic_light_classifier/src/classifier) 的公开默认 HSV 阈值和 OpenCV 形态学规则做了 Python 离线对照。13,439 个有效裁剪框中 13,335 个未知，104 个黄灯。统计包含侧向灯，只反映单框输出分布。没有逐灯真值，未运行官方 CNN、逆光过滤或 ROS 节点。不能用这些数值评价整套 Autoware。
- [横向 MPC](../ruralav/planning/shadow_mpc.py) 是本地线性化自行车模型和约束优化实现。只在当前可见标线、有效巡航及不过期的转角车速反馈上计算。1,728 帧候选中有 1,260 帧可比。原走廊曲率换算的前轮角相对当时反馈的绝对偏差中位数为 0.269°，MPC 为 0.483°。这项偏差不能直接衡量横向误差或振荡。保留原控制器，未运行官方 MPC 或向底盘发指令。
- [ROS 2 导出器](../tools/export_autoware_bag.py) 使用 [Autoware 消息](https://github.com/autowarefoundation/autoware_msgs)和 [TIER IV 灯框定义](https://github.com/tier4/tier4_autoware_msgs/tree/tier4/universe/tier4_perception_msgs/msg/traffic_light)。只写本地 SQLite 数据包并逐条读回，不创建发布者。话题前缀为 `/ruralav/shadow/`，包括 image、rois、odometry、steering_report 和 trajectory。相机和检测框同时间戳，灯框编号只在本帧内有效。只导出有效路径样本的定位和转角，路径在 carla_map 平面，后轴为 base_link，前向为正 X、左为正 Y。使用最近一次历史位姿，假设等速。缺失的协方差、角速度及轨迹动态量以零占位，最近可见路径点离后轴约 5.24 米。输入还需按目标 Autoware 版本补齐连续定位、近车路径、加速度、模式和时钟，不能直接驱动车辆。
- [light9 数据包](../outputs/carla_shadow/ros2/c21b_light9/metadata.yaml) 共 582 条消息，[右弯](../outputs/carla_shadow/ros2/c21b_right5/metadata.yaml) 708 条，[左弯](../outputs/carla_shadow/ros2/c21b_left3/metadata.yaml) 1,029 条。以上均通过本地 CDR 反序列化、消息数和时间戳核对。官方节点互操作仍待验证。

### 四模型单图基准

同一组图像和权重，批量为 1，先预热一次，计时包含主机读回，未包含完整界面、几何、规划和执行。四个模型为 SegFormer B0、通用 YOLO26m、落石 YOLO26s、Metric3D v2 Small。

| 试验 | 图像数 × 重复 | 串行 P50 | 串行 P95 |
| --- | ---: | ---: | ---: |
| [CUDA FP32](../outputs/carla_shadow/cuda.json) | 3 × 4 | 113.84 ms | 120.41 ms |
| [昇腾 910B2 第 0 卡 FP32](../outputs/carla_shadow/ascend_910b2_results/npu0.json) | 3 × 4 | 166.14 ms | 180.83 ms |
| [CPU FP32](../outputs/carla_shadow/cpu.json) | 3 × 2 | 1,540.18 ms | 1,704.00 ms |
| [CUDA FP32 扩展组](../outputs/carla_shadow/cuda_15.json) | 15 × 3 | 119.18 ms | 125.96 ms |
| [CUDA 混合精度与 SDPA](../outputs/carla_shadow/cuda_mixed_15.json) | 15 × 3 | 97.85 ms | 112.34 ms |

三图昇腾与 CUDA 的道路掩码 IoU 为 0.999985，16 框全部匹配，平均框 IoU 0.999429。共同有效深度的平均绝对差 0.02457 米，155 个像素的有效性改变。这里用 CUDA 作为数值参考，未提供真实距离标签。

三图 CPU 与 CUDA 的道路掩码 IoU 为 1，16 框全部匹配，平均框 IoU 0.99947，深度共同有效像素 MAE 约 0.00123 米。扩展组跨左右弯、前车与行人等 5 段，119 框全部匹配，平均框 IoU 0.97194，道路掩码 IoU 0.99997，深度 MAE 约 0.00938 米。扩展组测试时另有软件回归测试运行，耗时可能波动。这些数字描述后端一致性。实时流程已有多项 CUDA 优化，基准提速不能当作新版本整车提速。

## 上车前的验证顺序

1. 在拟用的车载 910B2、供电和散热条件下重跑校验与两项基准。确认模型、精度和目标设备，分别测量预热、推理、主机读回与整条链路时延。
2. 连接本地相机做只读采集和带时间戳回放。使用实车内外参和实测车速，核对丢帧、灯色连续确认、误停和漏停。优先排查推理排队及主机同步。保留现有确认帧数和安全截止。
3. 在有独立保护和人工接管条件的封闭场地分别验证转角反馈、停车距离、断连、超时与接管。当前包只覆盖前两步中的离线部分。MPC 与 Autoware 继续旁路对照。

## 本机复现

[最终全量回归日志](../outputs/carla_shadow/pytest_guard_final.log) 记录 3,760 项通过、44 项跳过、1 项预期失败，包含新的起步保护测试。已有预期失败涉及固定大小检测框接地点移动时的连续测距。软件测试与上面的 CARLA 闭环分别计分。

在本目录的上一级 `rural_av_sim` 执行。下列示例另设输出目录，保留原证据。取帧工具使用四份实测耗时记录，随后用[起步检查工具](../tools/check_camera_starts.py)在断开传输的条件下复查车辆目标。ROS 2 导出额外需要 `rosbags==0.10.11`，本机在独立的 `outputs/carla_shadow/bag_venv` 中安装，未改全局环境。

```powershell
python tools/compare_camera_cadence.py --out outputs/recheck/cadence.json
python tools/check_camera_starts.py outputs/recheck/cadence.json --out outputs/recheck/start_guard.json
python tools/compare_camera_profiles.py outputs/live_records/live_camera0_20261211_180215.mp4 --start 40 --count 16 --stride 2 --speed-kmh 10 --out outputs/recheck/camera16.json
python tools/compare_camera_profiles.py ../../02_原始数据/行车录像/云E29729_1.mp4 --start 4800 --count 16 --stride 3 --speed-kmh 25 --out outputs/recheck/roadA16.json
python tools/compare_camera_profiles.py ../../02_原始数据/行车录像/云E29415_1.mp4 --start 9500 --count 16 --stride 3 --speed-kmh 25 --out outputs/recheck/roadB16.json
python tools/replay_carla_shadow.py c21b_light9 c21b_light10 c21b_left3 c21b_right5 --out outputs/recheck
$env:PYTHONPATH = (Resolve-Path 'outputs/carla_shadow/bag_venv/Lib/site-packages').Path
python tools/export_autoware_bag.py c21b_light9 --shadow outputs/recheck --out outputs/recheck/ros2_light9
```

重新生成完整回放时，可在独立终端运行以下命令。基准命令会更新打包脚本使用的 `outputs/carla_shadow/cuda.json` 与 `cuda.npz`。需要保留旧基准时请先另存。

```powershell
$runs = (Get-Content -Encoding utf8 -Raw outputs/carla_shadow/ascend_910b2_results/replay25.json | ConvertFrom-Json).recordings.run
python tools/replay_carla_shadow.py @runs --out outputs/recheck
$frames = @('outputs/carla_check/rgb/live-c21b_light9/0000004395.jpg','outputs/carla_check/rgb/live-c21b_light9/0000004453.jpg','outputs/carla_check/rgb/live-c21b_light10/0000055953.jpg')
python tools/benchmark_perception.py --config configs/carla_cuda.yaml --out outputs/carla_shadow/cuda --repeats 4 @frames
python tools/build_ascend_kit.py outputs/recheck/ascend_new.zip --pipeline-reference outputs/carla_shadow/ascend_910b2_results/pipeline_cuda132.json
$more = Get-Content outputs/carla_shadow/15frames.txt
python tools/benchmark_perception.py --config configs/carla_cuda.yaml --out outputs/recheck/fp32 --repeats 3 @more
python tools/benchmark_perception.py --config configs/carla_cuda.yaml --out outputs/recheck/mixed --reference outputs/recheck/fp32.npz --cuda-mixed --repeats 3 @more
```

若要复现同批闭环场景，本机另有开发用 [matrix_extra.py](../../../../output/shared_camera_1221_b/matrix_extra.py) 和 [lamp_fixture.py](../../../../output/shared_camera_1221_b/lamp_fixture.py)。闭环测试使用隔离的配置副本、回环地址和独立场景编号。普通启动入口不会自动重放灯态切换。
