# v0.34.0：转向数值的精度看得见、可核对；同一辆车的类别不再单帧跳变

做法、数据、代价和恢复方法见 `07_整理记录/转向指令精度与识别稳定_v0.34.0_20261211/说明.md`。这里只写怎么用。

## 1. 车辆指令记录（outputs/vehicle_logs/*.csv）新增的列

原有 13 列的名称、顺序、取值都不变，新列接在后面：

| 列 | 含义 |
|---|---|
| `steer_wheel_deg` | 车辆跟的方向盘角（度，左正），换算成协议数值之前 |
| `steer_ratio` | 换算所用的转向比（未标定的档案值 15） |
| `steer_units_exact` | 连续期望值 = 方向盘角 / 转向比 × `units_per_front_wheel_deg`，未限幅、未取整（4 位小数） |
| `steer_units_limited` | 按 `max_units`（15）限幅后的连续期望值 |
| `steer_goal_units` | 取整（含回差、回中带）后的整数目标 |
| `steer_sent_units` | 此刻已经发出的转向数值（每条最多 2 个单位、每 0.2 秒一条，向目标靠拢） |
| `steer_round_err` | `steer_units_limited − steer_goal_units`：取整和回差造成的差 |
| `steer_track_err` | `steer_units_limited − steer_sent_units`：车辆此刻实际收到的和连续期望之差 |

另外每个新画面写一行 `event = FRAME`（只进文件，不进窗口里的记录），这样即使没有发新指令，也能逐帧看到连续期望和车辆手里的数值。
车辆窗口多了一行“转向数值”，例如 `+2.37 → 目标 +2 / 已发 +2（差 +0.37）；方向盘 +35.6°`。

开关（`configs/default.yaml` 的 `vehicle.log`）：`precision_columns: false` 去掉新列，`frame_rows: false` 去掉 FRAME 行；两项都关，文件与 v0.33.0 相同。

联调时核对精度：用表格软件打开记录，筛选 `event = FRAME`，看 `steer_track_err`。协议只收整数，四舍五入本身就会留下最多 ±0.5 个单位（按假设换算约 ±7.5° 方向盘），这是协议的分辨率，不是软件的误差。

## 2. 实车标定转向换算（tools/calibrate_steering_units.py）

`units_per_front_wheel_deg = 1.0`、`steering_ratio = 15` 从来没有在实车上标定过。工具只做拟合，**没有实车测量数据就不能用**，也不会改任何配置：

- 原地：车停稳（前轮离地或在转盘上），逐个发 `AT+TL1…TL15`、`AT+TR1…TR15`，量前轮转角（能量方向盘角更好），写成 `units,front_wheel_deg[,steering_wheel_deg]`，左正右负：
  `python tools/calibrate_steering_units.py static 测量.csv`
- 绕圈：空旷场地低速（2–4 m/s）保持一个数值绕圈至少 3 秒，记录 `t_s,units,speed_mps,yaw_rate_deg_s`（GNSS/IMU，不要用本软件的画面估计），轴距按实车填：
  `python tools/calibrate_steering_units.py circle 绕圈.csv --wheelbase 2.7`

输出每单位前轮角、左右是否对称、零位偏差、残差，以及建议的 `units_per_front_wheel_deg`（有方向盘角时还有转向比）。每侧至少要 3 个不同的非零数值，否则拒绝给结果。

## 3. 油门没有改

仍是固定的 `cruise 185 / slow 215`。按画面车速细分油门需要“油门数值 → 实车车速”的关系，这个关系没有标定过；协议模拟车辆的车速只是示意值（AT+Y185 稳态约 14.5 km/h），拿它定油门等于按假模型调参。

## 4. 轨迹类别保持（obstacles.classification.hold_frames）

同一条轨迹在汽车 / 货车 / 客车（或自行车 / 摩托车、几种动物）之间改类，要连续 `hold_frames`（默认 3）次检测都是新类别才改，所以真实的改类最多晚 2 次检测才显示（四段录像按每秒 16 帧处理时约 0.12 秒）；跨类族（例如人和车之间）立即改；轨迹中断超过 `hold_gap_s`（0.5 秒）或框不再重叠（IoU < 0.3）就重新开始，不继承旧类别。光流延续框沿用轨迹最后显示的类别，本身不参与保持计数；还没有编号的框不保持。

保持中的目标在障碍物 CSV 里 `classification_source = track_hold`，`original_cls` 是本帧检测网络给的类别。测距的高度先验按显示的类别取（汽车 1.5 m、货车 3.0 m），但测距以接地点和深度为主、按跟踪历史滤波，四段录像里保持中的帧，距离与关闭保持时相比都没有变化超过 5%。

保持中的目标仍然代表本帧检测网络给它的那个框：还没有编号、当帧就显示的近处检测（临时近处框）和它重叠时，不会因为类别不同再显示一遍。修正前四段录像里出现过 4 次，多出来的框还挡住了保持中目标的接地点，使它那一帧没有距离。

`hold_frames: 0` 恢复 v0.33.0。
