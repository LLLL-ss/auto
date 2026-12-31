"""模块之间传递的消息（dataclass）。

坐标约定
- 图像坐标：原点左上角，u 向右，v 向下，单位像素（原视频分辨率）。
- 地面坐标：原点为相机在地面的投影点，x 向前，y 向左，z 向上。
  未标定时单位为“相机离地高度的倍数 h”（尺度未知，只有角度有意义）；标定后单位为米。
- 角度：程序内部弧度，输出与界面用度；左转 / 向左为正。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STATUS_TEXT = {"ok": "正常", "low": "低置信度", "hold": "短时保持", "fail": "识别失败"}
DIRECTION_TEXT = {"left": "左转", "straight": "直行", "right": "右转", "unknown": "未知"}
DISTANCE_SOURCE_TEXT = {"ground_calibrated": "地面标定", "ground_selfcal": "自标定估算",
                        "ground_height": "相机高度估算", "height_prior": "类别高度先验",
                        "metric3d": "Metric3D 度量深度", "ground_depth_fused": "地面与深度融合",
                        "track_predicted": "跟踪推算（非本帧测量）", "unavailable": "无法测距",
                        "carla_actor": "CARLA 同帧仿真包围盒"}
DISTANCE_ORIGIN_TEXT = {"camera_ground": "相机地面投影点", "vehicle_front": "车头前沿",
                        "ego_body": "自车外包围盒", "actor_envelope": "障碍物外包围盒"}
# Measured parts of the road confidence and their weights (weighted geometric mean).
ROAD_CONFIDENCE_WEIGHTS = {"coverage": 1.0, "bilateral": 0.8, "fit": 1.0, "inlier": 0.8, "seg": 0.6, "range": 0.8,
                           "temporal": 1.0}


def combine_confidence(parts: dict) -> float:
    keys = [k for k in parts if k in ROAD_CONFIDENCE_WEIGHTS]
    num = sum(ROAD_CONFIDENCE_WEIGHTS[k] * math.log(max(float(parts[k]), 1e-3)) for k in keys)
    return math.exp(num / sum(ROAD_CONFIDENCE_WEIGHTS[k] for k in keys)) if keys else 0.0


@dataclass
class RoadGeometry:
    status: str = "fail"                      # ok | low | hold | fail
    reason: str = ""
    confidence: float = 0.0
    conf_parts: dict = field(default_factory=dict)
    unit: str = "h"                           # h（未标定）| m（已标定）
    coef: np.ndarray | None = None            # 平滑后的中线 y = c0 + c1·x + c2·x²（升幂）
    coef_raw: np.ndarray | None = None        # 本帧拟合值（未平滑）
    ref_coef: np.ndarray | None = None        # 参考路径多项式
    x_near: float = math.nan                  # 中线有效范围（地面 x）
    x_far: float = math.nan
    width: float = math.nan                   # 近处路宽（地面单位）
    rows_v: np.ndarray | None = None          # 扫描行（原图像素）
    left_u: np.ndarray | None = None
    right_u: np.ndarray | None = None
    left_ok: np.ndarray | None = None         # 边界直接观测到（False = 由路宽模型推算）
    right_ok: np.ndarray | None = None
    mid_u: np.ndarray | None = None
    row_w: np.ndarray | None = None           # 每行权重，0 = 未使用
    center_px: np.ndarray | None = None       # 平滑中线（原图像素，N×2）
    ref_px: np.ndarray | None = None          # 参考路径（原图像素，N×2）
    center_ground: np.ndarray | None = None   # 平滑中线（地面坐标，N×2）
    ref_ground: np.ndarray | None = None
    left_ground: np.ndarray | None = None
    right_ground: np.ndarray | None = None
    support_mask: np.ndarray | None = None    # 本帧路面范围（工作分辨率），用于约束走廊
    path_model: str = "polynomial"           # polynomial | polyline（按路径进度参数化）
    visible_edge_px: np.ndarray | None = None # 当前直接观测到的路缘，不含画面边界
    path_camera: object | None = None         # 参数化路径使用的稳定参考投影

    # Diagnostic only, indexed exactly like the selected preview ref_ground.
    verge_fit_bound_widths: np.ndarray | None = None
    verge_width_error_bounds: np.ndarray | None = None  # 当帧双路缘支持的路宽偏差上界 / 参考路宽（非选路权重）

    display_center_px: np.ndarray | None = None  # display only; do not use for geometry or steering

    @property
    def usable(self) -> bool:
        if self.status not in ("ok", "low", "hold"):return False
        if self.path_model=="polyline":
            return self.ref_ground is not None and len(self.ref_ground)>=3 and np.isfinite(self.ref_ground).all()
        return self.coef is not None

    @property
    def measured_confidence(self) -> float:
        """Quality of what this frame measured: coverage, fit, segmentation, range, agreement with the last frames.

        ``confidence`` is this value under upper limits for how missing parts were completed (verges outside the
        image, a near section extended over visible pavement, a path constrained by the vehicle's motion). Those
        limits describe how the path was built, not how well the road is seen.
        """
        if any(key in ROAD_CONFIDENCE_WEIGHTS for key in self.conf_parts):
            return combine_confidence(self.conf_parts)
        return float(self.confidence)

    @property
    def geometry_source(self) -> str:
        if not self.usable:
            return "unavailable"
        if self.conf_parts.get('approach_connector'):return 'pavement_supported_approach'
        if self.conf_parts.get('verge_hold'):return 'verge_transport'
        if self.conf_parts.get('visible_verge'):return 'visible_verge'
        if self.conf_parts.get('paired_visible'):return 'paired_visible'
        if self.conf_parts.get("motion_guided"):
            return "motion_guided"
        return "held" if self.status=="hold" else "boundary_geometry"


@dataclass
class SteeringOutput:
    direction: str = "unknown"                # left | straight | right | unknown
    sharp: bool = False
    road_heading_deg: float = math.nan        # 道路方向角：预瞄距离处道路切线相对车头方向的夹角
    preview_bearing_deg: float = math.nan     # 预瞄方位角：从相机看参考路径预瞄点的方位角
    front_wheel_deg: float = math.nan         # 平滑的前轮角参考值（Pure Pursuit，仅标定且道路置信度足够时）
    steering_wheel_deg: float = math.nan      # 平滑方向盘角参考值 = 前轮角 × 转向比（仅参数齐全时）
    curvature_1pm: float = math.nan           # Pure Pursuit 曲率（1/m，仅标定模式）
    preview_x: float = math.nan               # 实际使用的预瞄距离（地面单位）
    lookahead_m: float = math.nan             # Pure Pursuit 预瞄距离（m，仅标定模式）
    preview_point_px: tuple | None = None
    mode: str = "reference"                   # reference（未标定）| calibrated
    note: str = ""
    direction_source: str = "road"            # road | visual_motion
    road_direction: str = "unknown"           # 保留道路模型原始方向，运动跟踪不改写道路角度
    path_reference_deg: float = math.nan      # 平滑预瞄方位角，尺度无关；不是前轮或方向盘角
    reference_status: str = "unavailable"
    reference_reason: str = "路径暂不可用"
    reference_segment: int = 0
    front_wheel_raw_deg: float = math.nan
    front_wheel_rate_deg_s: float = math.nan
    front_wheel_acceleration_deg_s2: float = math.nan
    requested_lookahead_m: float = math.nan
    target_x_m: float = math.nan
    target_y_m: float = math.nan
    command_status: str = "unavailable"
    command_reason: str = "未标定相机与车辆参数"
    command_segment: int = 0

    @property
    def path_reference_valid(self) -> bool:
        return self.reference_status == "tracking" and math.isfinite(self.path_reference_deg)

    @property
    def front_wheel_reference_valid(self) -> bool:
        return self.command_status == "tracking" and math.isfinite(self.front_wheel_deg)


@dataclass
class VisualMotion:
    valid: bool = False
    direction: str = "unknown"
    yaw_rate_deg_s: float = math.nan            # 当前光流估计，左转为正；不是道路方向角
    turn_angle_deg: float = math.nan            # 当前转弯事件的视觉偏航累计值
    confidence: float = 0.0
    n_tracks: int = 0
    n_inliers: int = 0
    sd_rate_deg_s: float = math.nan
    note: str = ""
    observation_dt_s: float = math.nan        # 当前光流观测实际跨度，供几何短时输运使用
    points_px: np.ndarray | None = None
    flow_px: np.ndarray | None = None
    raw_yaw_rate_deg_s: float = math.nan        # 当前未经显示低通的测量，供延迟/状态审计
    state_reason: str = ""
    local_turn_angle_deg: float = math.nan      # 当前转弯内、最近有限时间窗的实测车头偏转
    local_turn_window_s: float = 0.0            # 窗口实际连续观测时长；不外推缺失区间
    local_turn_horizon_s: float = 1.0           # 短时角目标窗口时长


@dataclass(frozen=True)
class VehicleTurn:
    """One explicitly identified angle shared by display and exports."""
    valid: bool = False
    angle_deg: float = math.nan
    direction: str = "unknown"
    confidence: float = 0.0
    note: str = "等待连续画面"
    source: str = "recent_yaw"
    raw_angle_deg: float = math.nan
    preview_distance_h: float = math.nan
    preview_point_px: tuple | None = None
    preview_bearing_deg: float = math.nan
    status: str = "unavailable"

    measurement_kind: str = "unavailable"     # measured | estimated | suggested | unavailable
    uncertainty_deg: float = math.nan         # model/measurement noise, not a calibrated accuracy bound
    yaw_rate_deg_s: float = math.nan
    speed_mps: float = math.nan
    wheelbase_m: float = math.nan
    steering_ratio: float = math.nan
    filtered_speed_mps: float = math.nan       # 模型实际使用的稳健车速；speed_mps保留原始观测
    filter_target_deg: float = math.nan         # 约束前滤波目标，供幅度与延迟审计
    # 换向暂停帧（valid=False，界面和导出都不显示）里车辆仍可跟的滤波目标：显示角还在旧方向上按限速回落，
    # 滤波目标已经到了新方向一侧或回正附近。只给 vehicle.steering.angle=filtered 用；其余帧为 NaN。
    vehicle_target_deg: float = math.nan
    angle_rate_deg_s: float = math.nan          # 估计角变化率，不是实测执行器速度
    angle_acceleration_deg_s2: float = math.nan # 估计角变化加速度，不是车辆横向加加速度
    corridor_curvature_1pm: float = math.nan
    corridor_lookahead_m: float = math.nan
    corridor_target_x_m: float = math.nan
    corridor_target_y_m: float = math.nan
    corridor_source: str = "unavailable"
    road_preview_weight: float = math.nan       # 道路预瞄在本帧目标中的权重；<1 表示弯道超出视野、并入实测转向曲率

    confidence_reason: str = ""              # 限制道路证据分的主要因素
    evidence_score: float = math.nan          # 本帧证据分 = 道路证据分与实测转向印证分中较高者；confidence 是近几帧证据分的中位数
    road_evidence_score: float = math.nan     # 本帧道路目标观测得怎样（单侧路缘评分或走廊来源分）
    motion_support_score: float = math.nan    # 显示角与车辆当前实测转向是否一致；NaN = 本帧没有连续的实测转向可比

    gentle_bend: bool = False
    # v0.33.0 转向提示分级（planning.turn_wording）：straight | slight | gentle | turn | sharp；"" = 未分级（沿用旧文字）
    grade: str = ""

    @property
    def direction_text(self) -> str:
        if self.status == "side_opening":
            return self.note
        if self.source == 'carla_front_wheel':
            return {'left': '前轮左转', 'right': '前轮右转', 'straight': '前轮 0°', 'unknown': '前轮未知'}[self.direction]
        if self.grade and self.valid:
            from .planning.turn_wording import grade_text
            return grade_text(self.grade, self.angle_deg)
        if self.gentle_bend and self.direction in ("left", "right"):
            return "轻微左转" if self.direction == "left" else "轻微右转"
        return DIRECTION_TEXT[self.direction]

    @property
    def definition(self) -> str:
        if self.source == 'carla_front_wheel':
            return 'carla_measured_front_wheel_angle'
        if self.source == "steering_wheel_sensor":
            return "sensor_measured_steering_wheel_angle"
        if self.source == "steering_wheel_kinematic":
            return "kinematic_estimated_steering_wheel_angle"
        if self.source == "steering_wheel_corridor":
            if self.corridor_source == "wiper_road_guidance":
                return "wiper_transported_road_steering_wheel_suggestion"
            if self.corridor_source == "visible_road_guidance":
                return "visible_road_corridor_steering_wheel_suggestion"
            if self.corridor_source == "pavement_supported_motion_preview":
                return "pavement_supported_motion_steering_wheel_suggestion"
            if self.corridor_source == "motion_trend_guidance":
                return "observed_motion_trend_steering_wheel_suggestion"
            return "predicted_corridor_steering_wheel_suggestion"
        return ("visible_road_preview_heading_relative_to_vehicle" if self.source == "road_preview_heading"
                else "measured_recent_yaw_within_current_turn")


@dataclass
class Obstacle:
    track_id: int | None
    cls: str
    score: float
    box: tuple                                # (x1, y1, x2, y2) 原图像素
    in_corridor: bool = False
    zone: str = "far"                         # far | mid | near | truncated（按图像位置划分，不是米制距离）
    ttc_s: float = math.inf                   # 尺度变化法估计的碰撞时间
    x_m: float = math.nan                     # 仅标定模式：接地点距离
    y_m: float = math.nan
    distance_m: float = math.nan              # distance_target 指定观测点的水平距离，单位米
    distance_forward_m: float = math.nan      # 相对测距原点，前向为正
    distance_lateral_m: float = math.nan      # 相对测距原点，向左为正
    distance_source: str = "unavailable"
    distance_estimated: bool = True           # 未经实测验证的结果必须显示“约”
    distance_origin: str = "camera_ground"
    distance_note: str = "缺少测距参数"
    distance_status: str = "unavailable"       # measured/estimated/low/conflict/near/partial/beyond_range/unavailable
    distance_confidence: float = 0.0           # 启发式可靠度，尚未做真值校准
    distance_std_m: float = math.nan           # 近似不确定度，不是实测精度
    distance_lower_m: float = math.nan         # 启发式 ±2σ 范围，不保证覆盖率
    distance_upper_m: float = math.nan
    distance_ground_m: float = math.nan        # 未融合的各方法观测，供对比/消融
    distance_depth_m: float = math.nan
    distance_height_m: float = math.nan
    distance_ground_depth_relative_error: float = math.nan  # 当帧两种水平位置之差 / 相机到接地点的水平距离
    distance_target: str = "ground_contact"    # ground_contact | visible_surface
    distance_unadjusted_m: float = math.nan    # 人工参考比例调整前的模型/几何估算
    distance_scale: float = 1.0               # 人工设置的参考距离比例，不是实测标定
    detection_source: str = "detector"        # detector | optical_flow（短暂漏检补跟）
    observation_age_s: float = 0.0            # 距最后一次检测网络观测的时间
    original_cls: str = ""                    # 语义复核改类时保留检测网络的原类别
    classification_source: str = "detector"   # detector | semantic_review | contrast
    classification_note: str = ""
    wiper_overlap: float = 0.0               # 当帧雨刷覆盖目标框的比例
    wiper_contact_occluded: bool = False
    pass_side: str = ""                      # 正前方静止目标旁经多帧确认的可绕行一侧：left | right | ""（未确认）
    pass_width_m: float = math.nan           # 该侧连续空闲路面宽度，估算值
    # 落石/石土堆/路面异物能否通过（perception.passing.HazardAssessor，多帧确认）：
    # "" 未评估 | pending 观测帧数不足 | low 低矮可压过 | small 小（pass_side 非空时该侧有整车宽的路）
    # | bypass 大、旁边有路 | blocked 大、两侧都不够宽
    clear_kind: str = ""
    size_width_m: float = math.nan           # 占路宽度，估算值
    size_height_m: float = math.nan          # 高度上限（框高按竖直物体换算；平铺在路面上的东西实际更矮），估算值
    clear_note: str = ""                     # blocked 时两侧各自不够的原因

    # Current accepted observation on the unadjusted scale, before temporal filtering.
    # A value carried from history or another object is not a new measurement.
    distance_observation_m: float = math.nan
    distance_conflict: bool = False
    distance_limited: bool = False
    distance_borrowed: bool = False
    detector_width_used: bool = False         # 本帧保留跟踪编号，左右边取自同一检测输入
    detector_box: tuple | None = None         # 当前帧检测框，供 CARLA 投影核对，未经跟踪平滑
    carla_road_cover: bool = False
    lane_outside: bool = False                # 当前帧经已确认车道标线证实在本车道外
    edge_flank: bool = False                  # 实时视觉无标线确认时，贴近画面边缘且未覆盖中心的旁车候选
    low_profile_confirmed: bool = False  # 当前检测和连续有效观测均满足低矮物通行高度
    compact_ground_match: bool = False   # 当前完整轮廓与相邻路面的运动一致，不代表通过高度复核
    compact_multiview: bool = False      # 同一轮廓在移动中有两次独立的路面配准
    compact_box: tuple | None = None    # 与本帧检测框唯一对应的双色轮廓，保留完整检测框测高

    # Current full extents reprojected into two independently registered road views.
    road_profile_m: tuple | None = None
    road_profile_key: tuple | None = None  # 同帧编号、实测外框及轮廓，禁止变化后沿用测量

    @property
    def distance_caveat(self) -> str:
        """Diagnostic detail for tooltips and export, not part of the visible distance line."""
        if not self.distance_valid:
            return ""
        if self.distance_source == "track_predicted":
            return "历史推算"
        if self.distance_borrowed:
            return "借用骑乘车辆"
        if self.distance_conflict or self.distance_status == "conflict":
            return "方法分歧"
        if self.distance_limited:
            return "跟踪限幅"
        if self.distance_source == "height_prior":
            return "按类别身高" if self.cls == "person" else "按类别高度"
        if self.distance_target == "visible_surface":
            return "可见表面"
        return ""

    @property
    def distance_display_text(self) -> str:
        # Keep the estimate marker and honest missing-distance text, not method badges.
        return self.distance_text

    @property
    def distance_valid(self) -> bool:
        return math.isfinite(self.distance_m) and self.distance_m >= 0.0

    @property
    def distance_text(self) -> str:
        if not self.distance_valid:
            if self.distance_status == "partial":
                return "近车距离暂不可用"
            if self.distance_status == "near":
                return "近车距离暂不可用"
            if self.distance_status == "beyond_range":
                return "超出测距范围"
            return "距离未知"
        return f"{'约 ' if self.distance_estimated else ''}{self.distance_m:.1f} m"


@dataclass(frozen=True)
class CameraDecision:
    """One exposure's behavior, independent vetoes and signal interlock."""
    initial_state: str
    initial_reason: str
    constraints: tuple[str, ...]
    signal_pending: bool
    waiting_for_green: bool
    visible_braking_speed_mps: float | None = None


@dataclass
class Advisory:
    state: str = "CRUISE"                     # CRUISE | SLOW | LOST | PASS | WAIT | STOP
    reason: str = ""
    # v0.33.0 一句话提示（planning.driving_tip），只供界面和标注视频；"" = 未生成，按状态名显示
    tip: str = ""
    tip_detail: str = ""
    tip_level: str = ""                       # ok | caution | warn | stop
    crosswalk: bool = False                  # 当前道路前方连续识别到斑马线
    crosswalk_only: bool = False             # 仅因斑马线从巡航切换至减速
    # Index in this frame's obstacles. Never carries across release hysteresis.
    blocker_index: int | None = None
    blocker_kind: str = ""                   # corridor | ahead
    decision: CameraDecision | None = None


@dataclass
class BypassSpace:
    """正前方静止目标旁的空闲路面（估算）。只说明画面内看得到的路面，后方来车看不到。"""
    track_id: int | None = None
    side: str = ""                            # left | right
    width_m: float = math.nan                 # 目标旁连续空闲路面的最小宽度；画面边缘截断处不计
    confirmed: bool = False                   # 多帧确认后才用于建议
    band_px: np.ndarray | None = None         # 绕行所需宽度的路面带（仅显示）
    note: str = ""


@dataclass
class TrafficLamp:
    box: tuple                                # 检测器给出的灯箱框（原图像素）
    score: float
    color: str = "off"                        # red | yellow | green | off
    shape: str = "unknown"                    # round | arrow_left | arrow_right | arrow_up | digits | unknown
    relevant: bool = False                    # 位于画面中部上方，作为本车方向的信号参与判断
    size_px: float = 0.0                      # 发光区域的最大边长
    size_pair_px: tuple | None = None         # 由双灯间距估算灯径时记录两端像素坐标
    surface_verified: bool = False            # 当前检测框已按非发光表面复核，区别于灯孔未亮


@dataclass
class StopTarget:
    kind: str = "none"                        # stop_line | crosswalk | lead_vehicle | none
    distance_m: float = math.nan              # 相机地面投影点到停车位置的前向距离，估算值
    row_v: float = math.nan
    segment_px: tuple | None = None           # 停止线 / 人行横道近端在图像中的线段 (u1, v1, u2, v2)
    note: str = ""
    band_px: np.ndarray | None = None         # 车头正前方到停车位置的车宽带（仅显示）
    reached: bool = False                     # 标线从可见地面最近处就开始：近端已在车头下方或已越过
    observation_age_s: float = math.inf        # 队列目标距上次被当前相机画面看见的时间
    stop_bar_m: float = math.inf               # 选中前车时保留本帧停止线对缓行的限制


@dataclass
class TrafficSignal:
    """本帧信号灯观测。state 按直行判断，经多帧确认；raw_state 为本帧单帧结果。"""
    enabled: bool = True
    state: str = "none"                       # none | red | yellow | green
    raw_state: str = "none"                   # none | red | yellow | green | unknown
    lamps: list = field(default_factory=list)
    note: str = ""
    observation_age_s: float = 0.0            # state 距最后一次被本帧观测支持的时间
    turning: bool = False                     # 转弯中：画面内的灯不作为本车信号
    light_distance_m: float = math.nan        # 按灯径估算的信号灯距离（假设灯径，未实测）
    stop: StopTarget | None = None            # 仅红灯 / 黄灯时给出
    right_turn: str = ""                      # 右转是否受红灯限制：allowed（未见右转红色箭头灯）| prohibited（右转箭头红灯）
                                              # | unknown（灯形未看清）| ""（没有红灯）
    # Keep the old positional arguments intact on Python 3.9 (CANN 8.0.RC3).
    stop_measured: bool = False               # 本帧米制停车点，缓存和灯径估距不计
    green_pair_frames: int = 0               # 已确认绿灯期间，连续复核到同一对绿灯的帧数
    distant_stop_candidate: bool = False    # 仅首帧远端未解红点，当前标定路面已排除近端停车依据
    unresolved_amber: bool = False         # 单帧弱黄灯，色块大于灯箱且没有独立发光孔
    amber_panel_at: float | None = None    # 单次疑似图案的原始画面时间，不能跨候选使用
    amber_panel_verified: bool = False      # 当前画面在同一位置重新确认了未发光图案
    queue_guard: StopTarget | None = None   # 车道归属未明的车辆只缩短制动距离，不能确定停车点


@dataclass
class PredictionOutput:
    """Constant speed/yaw projection from the camera ground origin, in metres."""
    valid: bool = False
    source: str = "unavailable"
    reason: str = "等待连续运动与车速观测"
    horizon_s: float = 0.0
    speed_mps: float = math.nan
    yaw_rate_deg_s: float = math.nan
    displacement_forward_m: float = math.nan
    displacement_left_m: float = math.nan
    heading_change_deg: float = math.nan
    center_ground: np.ndarray | None = None
    polygon_ground: np.ndarray | None = None
    confidence: float = 0.0
    speed_source: str = "unavailable"
    scale_source: str = "unavailable"
    width_m: float = math.nan
    radius_m: float = math.nan
    motion_observation_age_s: float = 0.0    # 雨刷短时模型预测所用运动观测的年龄，非当帧测量
    wiper_guard_active: bool = False        # 包括雨刷退出后的有限恢复窗
    motion_observation_status: str = "unavailable"
    raw_speed_mps: float = math.nan         # 当前原始车速；speed_mps为预测实际使用的稳定车速
    speed_conditioned: bool = False
    yaw_rate_std_deg_s: float = math.nan     # 当前接受的运动观测噪声；失测/模型桥接不冒充当前观测
    corridor_preview_source: str = "unavailable"
    corridor_preview_reason: str = ""
    corridor_preview_distance_m: float = 0.0 # 低速空间曲率预览的弧长；独立于时间位移预测
    corridor_preview_horizon_s: float = 0.0  # 当前速度走完预览弧长的等效时间
    corridor_preview_ground: np.ndarray | None = None
    corridor_preview_px: np.ndarray | None = None


@dataclass(frozen=True)
class VergeEvidence:
    fit_per_1280: float
    span_widths: float
    offset_m: float
    default_width: bool
    reference_m: np.ndarray
    previous_m: np.ndarray | None
    primary_y_at_target_m: float | None = None  # 本帧合格主路径在同前向距离处的横向位置
    fit_bound_widths: np.ndarray | None = None  # 每站位的路缘横向偏差范围 (下界, 上界) / 路宽
    road_width_m: float = math.nan
    width_error_bounds: np.ndarray | None = None  # 对应 reference_m 的逐站位上界；NaN 表示未观测
    primary_lost: bool = False  # 当帧主道路已进入 LOST；仅限制新的局部证据提分，不参与选路


@dataclass
class RoadGuidanceOutput:
    enabled: bool = True
    valid: bool = False
    source: str = "visible_road_guidance"
    reason: str = "等待本帧道路引导"
    confidence: float = 0.0
    speed_mps: float = math.nan
    center_ground: np.ndarray | None = None
    polygon_ground: np.ndarray | None = None
    polygon_px: np.ndarray | None = None
    target_x_m: float = math.nan
    target_y_m: float = math.nan
    lookahead_m: float = math.nan
    distance_m: float = 0.0
    width_m: float = math.nan
    observation_age_s: float = 0.0
    temporally_smoothed: bool = False
    partially_visible: bool = False
    near_connected: bool = False
    vehicle_anchored: bool = False             # 近端钉在车头中线（显示约定，不是实测横向位置）
    anchor_offset_m: float = math.nan          # 钉住前原始近端相对车头中线的横向偏移（左正）
    pavement_unverified: bool = False          # 带内路面未经本帧确认：仅依据实测运动趋势，或短时保持上一走廊
    near_pavement_fraction: float = math.nan   # 车头锚定过渡段（车身宽）落在本帧路面上的比例；仅报告，不移动近端
    # v0.33.0 显示用（planning.corridor_display）：保持 0.25 秒以上的来源与“路面未确认”标志；""/None = 未设置，按逐帧值显示
    display_source: str = ""
    display_unverified: bool | None = None
    display_group: str = ""                     # 界面文字的分组（路面确认走廊 / 雨刷推算 / 运动趋势），同样保持 0.25 秒

    @property
    def shown_source(self) -> str:
        return self.display_source or self.source

    @property
    def shown_group(self) -> str:
        from .planning.corridor_display import display_group
        return self.display_group or display_group(self.source)

    @property
    def shown_unverified(self) -> bool:
        return bool(self.pavement_unverified if self.display_unverified is None else self.display_unverified)

    verge_evidence: VergeEvidence | None = None  # 当帧单侧原始观测；仲裁可核对覆盖范围，不使用转角评分
    restart_path_verified: bool = False        # 本帧重新核对了从近端可见路面至预瞄点的完整车宽和余量
    restart_path_blocked: bool = False         # 可见近段有缺口。人工设速不代表车辆还在行驶


@dataclass
class FrameResult:
    frame_idx: int
    t_s: float
    road: RoadGeometry
    steer: SteeringOutput
    obstacles: list = field(default_factory=list)
    advisory: Advisory = field(default_factory=Advisory)
    timing_ms: dict = field(default_factory=dict)
    road_mask: np.ndarray | None = None       # 本车所在路面连通域（工作分辨率 uint8）
    corridor_px: np.ndarray | None = None     # 行驶走廊多边形（原图像素）
    calibrated: bool = False
    horizon_v: float = float("nan")           # 本帧使用的地平线行（原图像素，含在线修正）
    motion: VisualMotion = field(default_factory=VisualMotion)
    prediction: PredictionOutput = field(default_factory=PredictionOutput)
    road_turn: VehicleTurn | None = None       # None only for legacy offline records
    steering_wheel_turn: VehicleTurn | None = None
    wiper_mask: np.ndarray | None = None     # 当帧雨刷/模糊边缘，原图分辨率；不代表恢复真值
    wiper_active: bool = False
    wiper_coverage: float = 0.0
    wiper_confidence: float = 0.0
    wiper_note: str = ""
    road_guidance: RoadGuidanceOutput | None = None
    signal: TrafficSignal | None = None       # None only for legacy records / disabled recognition
    bypass: BypassSpace | None = None         # 正前方近处有目标时该目标旁的空闲路面；没有目标或未启用为 None
    lane_capture_time: float | None = None
    lane_estimate: object | None = None
    # Display-only simulator telemetry.  It remains separate from
    # ``VehicleTurn.speed_mps`` so a measured wheel angle cannot be mistaken
    # for the camera prediction speed used by the shared controller.
    carla_speed_kmh: float = math.nan

    @property
    def displayed_corridor_px(self):
        """Keep the time prediction distinct from a labelled spatial preview."""
        if self.road_guidance is not None and self.road_guidance.enabled:
            return self.road_guidance.polygon_px if self.road_guidance.valid else None
        if self.corridor_px is not None:
            return self.corridor_px
        return self.prediction.corridor_preview_px if self.prediction.valid else None

    @property
    def displayed_corridor_source(self) -> str:
        if self.road_guidance is not None and self.road_guidance.enabled:
            return self.road_guidance.source if self.road_guidance.valid else "unavailable"
        if self.corridor_px is not None:
            return self.prediction.source
        if self.prediction.valid and self.prediction.corridor_preview_px is not None:
            return self.prediction.corridor_preview_source
        return "unavailable"

    @property
    def shown_corridor_source(self) -> str:
        """Source named on screen: the one held for confirm_s (planning.corridor_display), else this frame's."""
        g = self.road_guidance
        if g is not None and g.enabled and g.valid:
            return getattr(g, "shown_source", g.source)
        return self.displayed_corridor_source

    @property
    def shown_turn_corridor_source(self) -> str:
        """corridor_source of the shown angle with the same hold, for status texts."""
        turn = self.vehicle_turn
        source = getattr(turn, "corridor_source", "")
        g = self.road_guidance
        if (g is not None and g.enabled and g.valid and turn.source == "steering_wheel_corridor"
                and source == g.source):
            return getattr(g, "shown_source", source)
        return source

    @property
    def shown_turn_corridor_group(self) -> str:
        """Display group of the shown angle's corridor source, held like shown_turn_corridor_source."""
        from .planning.corridor_display import display_group
        turn = self.vehicle_turn
        source = getattr(turn, "corridor_source", "")
        g = self.road_guidance
        if (g is not None and g.enabled and g.valid and turn.source == "steering_wheel_corridor"
                and source == g.source):
            return getattr(g, "shown_group", display_group(source))
        return display_group(source)

    @property
    def vehicle_turn(self) -> VehicleTurn:
        """Keep one angle definition across the panel, plot, video, and export."""
        if getattr(self, "steering_wheel_turn", None) is not None:
            return self.steering_wheel_turn
        if getattr(self, "road_turn", None) is not None:
            return self.road_turn
        return self.measured_vehicle_turn

    @property
    def measured_vehicle_turn(self) -> VehicleTurn:
        """Observed recent yaw; never replace it with a road reference."""
        m = self.motion
        if (m.valid and m.direction in ("left", "right", "straight")
                and math.isfinite(m.local_turn_angle_deg)):
            angle = 0.0 if m.direction == "straight" else m.local_turn_angle_deg
            if math.isfinite(angle):
                confidence = float(np.clip(m.confidence, 0.0, 1.0)) if math.isfinite(m.confidence) else 0.0
                return VehicleTurn(True, angle, m.direction, confidence, m.note or "当前连续画面跟踪",
                                   status="tracking", raw_angle_deg=angle)
        return VehicleTurn(note=m.note or "转向跟踪暂不可用")


def straight_motion_warning(turn: VehicleTurn) -> str:
    """A zero display can be a motion estimate, not a road-boundary observation."""
    if (turn.valid and turn.direction == "straight" and turn.confidence < .5
            and turn.source == "steering_wheel_corridor" and turn.status != "filtered" and not turn.confidence_reason
            and turn.corridor_source in ("motion_trend_guidance", "pavement_supported_motion_preview")):
        return "直行建议置信度较低：按车辆运动推算，前方路缘尚未确认"
    return ""


def motion_evidence_warning(result: FrameResult) -> str:
    turn, g = result.vehicle_turn, result.road_guidance
    if (not turn.valid or turn.source != "steering_wheel_corridor" or turn.confidence >= .5
            or turn.corridor_source not in ("motion_trend_guidance", "pavement_supported_motion_preview")):
        return ""
    if g is not None and g.observation_age_s > 0.:
        return f"沿用{g.observation_age_s:.2f}秒前的走廊，本帧未确认转角"
    return "按运动估算转角，前方路线未独立确认"


def local_turn_label(motion: VisualMotion) -> str:
    """Describe the configured angle horizon on every visible surface."""
    return f"近{motion.local_turn_horizon_s:g}秒车头偏转角"


def turn_label(result: FrameResult) -> str:
    if result.vehicle_turn.source == 'carla_front_wheel':
        return 'CARLA 前轮实测角'
    if result.vehicle_turn.source == "steering_wheel_corridor":
        return "方向盘建议转角"
    if result.vehicle_turn.source == "steering_wheel_sensor":
        return "方向盘转角（传感器）"
    if result.vehicle_turn.source == "steering_wheel_kinematic":
        return "方向盘转角估计"
    return ("道路预瞄转向角" if result.vehicle_turn.source == "road_preview_heading"
            else local_turn_label(result.motion))
