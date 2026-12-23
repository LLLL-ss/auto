# CARLA 0.9.16 Windows 运行环境

本目录包含启动器和 Python 接口准备脚本。CARLA 0.9.16 运行包默认安装在项目的 `09_模拟软件/CARLA_0.9.16/`。如需使用其他安装位置，请将环境变量 `RURALAV_CARLA_ROOT` 设为包含 `runtime`、`venv` 和 `PythonAPI` 的目录。运行包、虚拟环境及下载文件需在本机准备。启动器通过项目的 `车载服务端` 启动仿真 AT 服务端，不使用实车串口。

## 目录

- `runtime`：官方 Windows 预编译包解压内容。
- `venv`：64 位 Python 3.12 虚拟环境，使用 CARLA 包内提供的 0.9.16 Python wheel。
- `downloads`：官方压缩包、分段下载及校验文件。
- `启动仿真车端.cmd` 启动 CARLA 和 AT 协议仿真适配器。传入 `--with-client --offscreen` 时还会自动启动本地识别客户端并隐藏 CARLA 窗口。

## 在新电脑准备 Python 接口

将官方 Windows 运行包解压到运行包目录下的 `runtime`，确认 `runtime\CarlaUE4.exe` 和 `runtime\PythonAPI\carla\dist` 存在。从项目根目录打开 PowerShell，使用 64 位 Python 3.12 为 CARLA 创建独立环境。如果刚刚移动过项目，请在新位置重新创建虚拟环境。

```powershell
$runtime = if ($env:RURALAV_CARLA_ROOT) { $env:RURALAV_CARLA_ROOT } else { '.\09_模拟软件\CARLA_0.9.16' }
py -3.12 -m venv (Join-Path $runtime 'venv')
& (Join-Path $runtime 'venv\Scripts\python.exe') -B .\09_模拟软件\CARLA_0.9.16\准备Python接口.py
```

客户端使用独立的 Python 环境和模型，依赖见 [客户端说明](../../01_软件/rural_av_sim/README.md)。可通过 `PYTHON_HOME` 指定客户端解释器所在目录。

## 启动

1. 双击项目根目录的 [启动软件.cmd](../../启动软件.cmd) → **CARLA 仿真** 启动 CARLA、服务端、动态交通和客户端。默认使用实时画面视觉，加 `--route` 进入路线导航。在项目根目录执行 `.\启动软件.cmd --carla --local-lane` 可使用无导航模式。详见 [仿真说明](../CARLA/README.md)。
2. 单独运行 CARLA 时双击本目录的 `启动仿真车端.cmd`。需要隐藏 CARLA 窗口并自动启动客户端时，以参数 `--with-client --offscreen` 调用这个 CMD。
3. 客户端自动接入实时相机流。仿真模式使用车端回传的车速。等面板显示车辆在线、画面播放后，点击“开启自动输出”。车辆会自动挂挡起步，遇红黄灯或前方障碍停车，条件恢复后继续行驶。
4. 停止一键会话时关闭客户端窗口，或在启动脚本控制台按 Ctrl+C。

仿真相机由本机服务端发布为视频流，客户端本地接收、分析并把 AT 指令通过 `127.0.0.1:28002` 发回仿真服务端。仿真服务端只绑定本机回环地址，不接真实串口。CARLA 默认在 `Town10HD_Opt` 的直路生成点 83 起步。虚拟相机标定文件按 CARLA 0.9.16 相机和 Lincoln MKZ 物理参数配置。运行实车时改用客户端电脑上的 USB 摄像头与车载服务端网络地址。CARLA 配置不覆盖实车客户端设置。

## 行驶与调节

- 在画面下方选择 **仿真地图** 和驾驶模式，点 **切换**。新场景就绪后重新手动开启自动输出。选择路线导航后，默认场景从 83 号点出发，沿 Town10HD_Opt 地图车道规划路线，优先前往尚未驶过的车道段。路口前降低目标车速至最高 18 km/h。视觉模型分析路面和障碍物，仿真端同时提供车道、信号灯和路边停车位置。
- 在车辆设置中调节仿真油门。协议值越小，驱动力越大。实时画面视觉仿真下限和默认值均为 170，独立保存。路线导航下限为 141，默认最低值和巡航值为 150，减速为 160，254 表示松油门。实时画面默认 170，最低可选 120。无导航模式默认 195，单独保存。路线导航调节值单独保存在 `configs/vehicle_carla_adjustment.json`。
- 实时画面视觉显示转向建议，实测值在车辆面板查看。路线导航的主画面、仪表和底栏显示当前视频帧采用的前轮实测角、航向偏差和相对车道中心的横向偏移。前轮角左正右负。车辆面板显示最新回包，可能比画面更新得早。
- 复查行驶轨迹时，可在本目录执行 `启动仿真车端.cmd --with-client --offscreen --capture`。相机图像和 `telemetry.csv` 写入项目根目录 `测试&运行缓存/测试结果/carla_check/rgb` 时间目录。

## 初次安装记录（2026-12-12）

- 官方下载文件：7,812,252,810 字节；932 个分段逐一校验，ZIP 共 32,841 项，完整 CRC 校验通过。
- `runtime\CarlaUE4.exe` 已解压，随包 API 为 `carla-0.9.16-cp312-cp312-win_amd64.whl`。
- 已验证 Unreal 窗口、RPC、服务端相机首帧、MJPEG 流和 TCP `AT+STA`。冷启动后服务端进入连接状态；`/state` 报告空挡、0 km/h。
- OpenCV/FFmpeg 从客户端同款视频流连续解码 30 帧，用时 2.797 秒（10.73 FPS），画面尺寸 640×480。
- RTX 5060 Laptop 8 GB 运行时多次观测约 7,408–7,486 MiB 显存、69–80% GPU 利用率、72–83°C；这些是运行快照，不是长期平均。CARLA Shipping 进程工作集约 3.5 GiB；未启动完整 CUDA 识别模型。
- Python API 已通过独立 Python 3.12 venv 安装到 `PythonAPI\site-packages`；运行依赖 Pillow 12.3.0。
- CARLA API 导入与 BGRA 帧转 JPEG 已用该 venv 验证；服务端全量测试 35 项通过。
- 未发送油门/转向指令，未连接真实车辆或 USB 摄像头；本次只验证仿真相机输入解码和协议状态查询，完整识别算法及自动控制仍待单独验证。
- 已修复首帧超时误判：计时从相机监听注册后开始，避免 RPC/地图/车辆初始化时间提前耗尽 5 秒期限。仿真启动器现直接管理 Shipping 进程，退出后已确认相关进程和端口释放。
