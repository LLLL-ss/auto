"""逐帧分析结果 → 车辆目标（行驶方式 + 协议转向数值）。

行驶方式取自行驶建议状态；转向取自方向盘建议转角，按转向比换成前轮转角，再按配置换成协议数值。
协议数值与前轮转角的换算未经实车标定，是 vehicle.steering.units_per_front_wheel_deg 的假设值。

用哪一个角（vehicle.steering.angle）：filtered（v0.32.6 起默认）取建议角的滤波目标 filter_target_deg，即界面
显示的建议角在“平稳显示”的转角速度和加速度限制（平时每秒 45°，入弯 75°，出弯回正 120°）之前的那一级：中值、
直行零位、起步确认和入弯出弯的跟随快慢都已包含在内，只是不再等显示角按限速转过去（四段录像上，显示角对原车的
最佳对齐滞后比滤波目标多 0–0.5 秒）；指令本身仍按 step_units / interval_s 逐步打方向。转角来源没有滤波目标时
（传感器、运动学估计）用显示角。shown 用显示角（v0.32.5 及以前）。

画面车速（录像原车的车速读数）为 0 时，“正常”“减速”“松油门”一律改为刹车等待：行驶建议只说明
画面里没有看到要停下的理由，原车却停着。不按车速判断的话，要等转向建议消失满 steer_timeout_s 才会
松油门：原车停下后接入的车辆还会带着油门走将近 1 秒，短于 1 秒的停车则全程不松。读不到车速时不适用
这一条（那时没有转向建议，由状态机的 steer_timeout_s 处理）。
"""
from __future__ import annotations

import math

from ..planning.advisory import STATE_TEXT
from .controller import DriveTarget

STOPPED_KMH = .5          # 画面车速是整数 km/h：低于它就是读数 0
MOVING_MODES = ("cruise", "slow", "coast")


def steer_basis(result, options: dict, default_ratio: float) -> tuple[float, float] | None:
    """车辆跟的方向盘角（度，左正）和所用的转向比；没有可用于控制的转角时返回 None。

    v0.34.0 从 steer_units 拆出，供车辆记录和窗口显示换算前的角度；选角规则与 v0.33.0 相同。"""
    steering = options["steering"]
    turn = getattr(result, "steering_wheel_turn", None)
    if turn is None:
        return None
    filtered_mode = steering.get("angle", "filtered") == "filtered"
    if not turn.valid:
        # 换向暂停帧（R7-1）：界面不显示旧方向的显示角，车辆跟的滤波目标已经换到新方向一侧。
        changeover = getattr(turn, "vehicle_target_deg", math.nan)
        if (not filtered_mode or "suggested" not in steering["accept"]
                or not isinstance(changeover, (int, float)) or isinstance(changeover, bool)
                or not math.isfinite(changeover)):
            return None
        ratio = turn.steering_ratio if math.isfinite(turn.steering_ratio) and turn.steering_ratio > 0 else default_ratio
        return float(changeover), float(ratio)
    if not math.isfinite(turn.angle_deg) or turn.measurement_kind not in steering["accept"]:
        return None
    angle = turn.angle_deg
    if filtered_mode:
        filtered = getattr(turn, "filter_target_deg", math.nan)
        if isinstance(filtered, (int, float)) and not isinstance(filtered, bool) and math.isfinite(filtered):
            angle = filtered
    ratio = turn.steering_ratio if math.isfinite(turn.steering_ratio) and turn.steering_ratio > 0 else default_ratio
    return float(angle), float(ratio)


def steer_units(result, options: dict, default_ratio: float) -> float | None:
    """协议转向数值（左正右负，未取整、未限幅）；没有可用于控制的转角时返回 None。"""
    basis = steer_basis(result, options, default_ratio)
    if basis is None:
        return None
    angle, ratio = basis
    steering = options["steering"]
    units = angle / float(ratio) * float(steering["units_per_front_wheel_deg"])
    return -units if steering.get("invert") else units


def recorded_speed_kmh(result) -> float:
    """录像原车此刻的车速（km/h）：这一帧用到的画面车速读数，没有平滑；读不到时为 NaN。"""
    speed = getattr(getattr(result, "prediction", None), "raw_speed_mps", math.nan)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed):
        return math.nan
    return float(speed) * 3.6


def target_from_result(result, options: dict, default_ratio: float) -> DriveTarget:
    state = result.advisory.state
    # 没有登记的建议状态一律刹车等待，不按“正常”处理。
    mode = options["advisory_map"].get(state, "hold")
    advice = STATE_TEXT.get(state, state)
    units = steer_units(result, options, default_ratio)
    # CARLA 的零车速是本车静止实测，允许起步。VehicleLink 仍须确认路线有效、无碰撞及回报新鲜。
    carla_speed = ((options.get('carla_navigation') or options.get('carla_local_lane')) and
                   getattr(getattr(result, 'prediction', None), 'speed_source', '') == 'carla_telemetry')
    if (mode in MOVING_MODES and not carla_speed and options.get("hold_at_zero_speed", True)
            and recorded_speed_kmh(result) < STOPPED_KMH):
        return DriveTarget("hold", units, f"画面车速为 0（行驶建议：{advice}）")
    return DriveTarget(mode, units, advice)
