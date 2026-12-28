"""车辆指令状态机：把目标（行驶方式 + 转向数值）变成符合协议时序的 AT 指令序列。

不做网络收发，时间由调用方传入，时序可以逐条核对。用法：
  poll(now) 给出此刻该发的一条指令（没有则为 None）；发出成功后调用 sent(now)，失败调用 failed(now)。
协议没有可依赖的状态回读，这里的挡位、油门、刹车、转向是“已成功发出的指令”对应的状态，不是车辆实测。

协议约束在这里落实：
  - 换挡先回空挡，换挡指令之间保持间隔（协议 ≥0.5 s）；
  - 起步用 AT+C200，之后加油门逐步进行，油门数值不低于配置下限（协议要求起步时大于 140）；
  - 转向不超过配置上限（协议上限 30，通常不超过 15），每条指令的变化量有限；取整到整数单位时只在反向变化时
    多等回差（hysteresis_reversal_only），入弯加深、出弯回落按 0.5 的边界换值，不晚于四舍五入；
    回正与 ±1 之间另用固定的回中带（center_band_units，默认 0.45 / 0.25）：已回正时建议超过 0.45 即发 ±1，
    打着 ±1 时低于 0.25 才回正，与上一次换值的方向、隔了多久无关（v0.32.6：回正之后同一侧再来的轻弯
    原先要到 0.75 才发 TL1/TR1）；
  - 起步前先把方向打到当前建议值，再发 AT+C200（set_before_start），利用换挡、挂挡的等待时间；离下一条
    换挡指令不到一个指令间隔时不插转向，换挡的时刻与原来相同；
  - 自动输出时超过看门狗时间没有新目标：松油门并刹车；
  - 自动输出时画面要行驶（巡航、减速）却超过 steer_timeout_s 没有转向建议：同样松油门并刹车，
    建议回来后重新起步。短暂缺失时保持上一条转向指令。录像原车停着（画面车速为 0）时目标本身就是
    刹车等待，不必等这段时间：那是 mapping.target_from_result 的事；
  - 人工急停一经提出就必须送达：发送失败、链路按中断处理之后仍按重试间隔继续发 AT+B1，直到发出成功；
  - 链路中断时车辆可能正按本软件的指令行驶：链路恢复后先停车并挂空挡（park_on_link_restore）；
  - 没有送达确认的链路（UDP）上急刹连发 estop_repeat 条，由链路按发送方式设定。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

from . import protocol
from .protocol import Command

MODES = ("cruise", "slow", "coast", "hold", "estop")
MODE_TEXT = {"cruise": "巡航", "slow": "减速", "coast": "松油门滑行", "hold": "刹车等待", "estop": "急停"}


@dataclass(frozen=True)
class DriveTarget:
    mode: str = "hold"                  # cruise | slow | coast | hold | estop
    steer_units: float | None = None    # 协议转向数值，左正右负，可为小数；None = 本帧没有可用转向，保持上一指令
    reason: str = ""
    valid_until: float | None = None
    throttle_floor: int = 0             # 仿真按车速收油，数值越大驱动力越小


@dataclass
class _Step:
    command: Command
    apply: Callable[[float], None]
    repeat: bool = False                # 已发出过一条的急刹的重复


class VehicleController:
    def __init__(self, options: dict):
        timing, gas, steering = options["timing"], options["throttle"], options["steering"]
        self.gear_interval = max(float(timing["gear_interval_s"]), protocol.GEAR_INTERVAL_S)
        self.command_interval = float(timing["command_interval_s"])
        self.start_delay = max(float(timing["start_delay_s"]), protocol.GEAR_INTERVAL_S)
        self.watchdog = float(timing["watchdog_s"])
        self.steer_timeout = float(timing["steer_timeout_s"])
        self.park_on_restore = bool(timing["park_on_link_restore"])
        self.estop_repeat = 1           # 每次急刹发出的条数；链路在没有送达确认的发送方式（UDP）下调大
        self.retry = float(timing["retry_s"])
        self.status_interval = float(timing["status_interval_s"])
        self.resume_delay = float(timing["resume_delay_s"])
        self.released = int(gas["released"])
        if self.released != protocol.VALUE_MAX:
            # 停车、刹车等待、滑行都发 AT+Y{released}；不是 254 就等于边刹车边给油。
            raise ValueError(f"throttle.released 必须为 {protocol.VALUE_MAX}（松开油门）：{self.released}")
        transport = options.get("transport", {})
        # 实车日志中 C200 后 3.24 秒才首次收到压力下降的回报。
        # 仅延后自动加油，不能把计时结束当作下位机执行确认。
        self.start_settle_s = 0.0
        if not (transport.get("dry_run", True) or options.get("carla_navigation") or options.get("carla_local_lane")):
            self.start_settle_s = 3.5
        self._accelerate_after = -math.inf
        carla_navigation = (options.get("carla_navigation") is True
                            and transport.get("kind") == "tcp"
                            and transport.get("host") == "127.0.0.1"
                            and transport.get("port") == 28002)
        configured_min = int(gas.get("active_min", protocol.THROTTLE_ACTIVE_MIN))
        self.manual_min = (max(protocol.THROTTLE_START_FLOOR + 1, min(configured_min, protocol.THROTTLE_ACTIVE_MIN))
                           if carla_navigation else protocol.THROTTLE_ACTIVE_MIN)
        self.active_min = self.manual_min
        if options.get('live_camera') is True and not (options.get('carla_navigation') or options.get('carla_local_lane')):
            self.active_min = max(protocol.LIVE_THROTTLE_MIN, min(configured_min, protocol.THROTTLE_ACTIVE_MIN))
        self.floor = min(protocol.THROTTLE_START,
                         max(int(gas["floor"]), self.active_min))
        self.throttle_for = {"cruise": self._limit_throttle(gas["cruise"]), "slow": self._limit_throttle(gas["slow"])}
        self.throttle_step = max(1, int(gas["step"]))
        self.throttle_interval = float(gas["interval_s"])
        self.tap_on_slow = bool(gas["tap_brake_on_slow"])
        self.hold_brake = int(options["brake"]["hold"])
        self.steer_limit = min(int(steering["max_units"]), protocol.STEER_MAX)
        self.steer_step = max(1, int(steering["step_units"]))
        self.steer_interval = float(steering["interval_s"])
        self.steer_hysteresis = float(steering["hysteresis_units"])
        # v0.32.5：回差只在反向变化时生效；起步前先打方向。false 恢复 v0.32.4 及以前的做法。
        self.hysteresis_reversal_only = bool(steering.get("hysteresis_reversal_only", True))
        self.set_before_start = bool(steering.get("set_before_start", True))
        # v0.32.6：回正与 ±1 之间的回中带 [离开回正的门限, 回到回正的门限]；None 恢复 v0.32.5 的取整。
        band = steering.get("center_band_units", (.45, .25))
        self.center_engage, self.center_release = (None, None) if band is None else (float(band[0]), float(band[1]))

        self.engaged = False
        self.estop_latched = False
        self.gear = "?"                 # ? | N | D | R
        self.motion = "unknown"         # unknown | braked | rolling | estop
        self.throttle: int | None = None
        self.brake: int | None = None
        self.steer: int | None = None
        self.note = "未开启自动输出"
        self.watchdog_active = False
        self.steer_missing = False      # 画面要行驶，但超过 steer_timeout 没有转向建议：按刹车等待处理
        self.failures = 0
        self.commanded = False          # 已成功发出过状态查询以外的指令
        self.link_down = False          # 链路已按中断处理，此后还没有任何指令发出成功
        self.remote = False             # 遥控器接管中：自动输出已暂停，指令只来自遥控器 / 人工指令

        self._target = DriveTarget()
        self._target_time: float | None = None
        self._steer_desired: int | None = None
        self._steer_trend = 0           # 转向目标上一次换值的方向：+1 变大、−1 变小、0 还没有换过
        self._steer_time: float | None = None       # 最近一次收到可用转向建议的时刻
        self._restore_stop = False      # 链路中断时车辆可能正按本软件的指令行驶：恢复后先停车
        self._estop_again = 0           # 急刹发出一条之后还要重复的条数
        self._estop_again_at = -math.inf
        self._estop_request = False
        self._pending_stop_until = -math.inf   # 已收到、尚未发出的相机急停，仅限本次自动输出
        self._rolling_stop = False      # 行驶中普通停车的松油门和制动是同一序列
        self._estop_clear_since: float | None = None
        self._parking = False
        self._slow_tapped = False
        self._status_request = False
        self._status_queries = deque(maxlen=64)
        self._query_started = -math.inf
        self._untracked_queries = 0
        self._manual: deque[Command] = deque()
        self._manual_epoch = 0          # 人工指令队列每被清空一次加一；在途的人工指令据此得知队列已不是原来那一个
        self._pending: _Step | None = None
        self.last_rolling_brake_at = -math.inf  # 行驶中发出停车制动的时刻，和相机采集时间用同一单调时钟
        self.last_brake_at = -math.inf  # 包括初次建立制动、重复急停，供近处占道清除确认使用
        self._in_sequence = False       # 这次规划处在换挡 / 起步 / 停车挂空挡的序列里（可能正在等间隔）
        self._retry_at: float | None = None
        self._t_send = self._t_gear = self._t_throttle = self._t_steer = self._t_status = -math.inf

    # ------------------------------------------------------------------ 调用方接口
    def engage(self, now: float) -> None:
        """开启自动输出。此前的车辆状态一律当作未知（别的控制端可能动过车）：
        先松油门、刹车，再按 空挡→前进挡→起步 的顺序进行。急刹之后不再发较弱的刹车指令，只重新挂挡。"""
        if self.estop_latched:
            raise RuntimeError("急停未解除，不能开启自动输出")
        self.engaged, self._parking, self.remote = True, False, False
        self._restore_stop, self._estop_again = False, 0
        self._drop_manual()
        self._target, self._target_time, self._steer_desired, self._steer_time = DriveTarget(), None, None, None
        self._pending_stop_until = -math.inf
        self._rolling_stop = False
        self._steer_trend = 0
        self.motion, self.gear = ("braked" if self.motion == "estop" else "unknown"), "?"
        self.throttle = self.brake = self.steer = None
        self.note = "等待画面结果"

    def disengage(self, now: float, *, command_rejected: bool = False) -> None:
        """关闭自动输出：松油门、刹车、方向回正、挂空挡。遥控接管中断开 / 关闭软件时同样停车挂空挡。"""
        if self.engaged and command_rejected:
            # 网络写入成功后才收到拒绝。重新执行完整停车序列，不能沿用推算的
            # 已松油门、已刹车或已回正状态。急刹后仍禁止发送较弱的比例刹车。
            self.gear, self.steer = "?", None
            if self.motion != "estop":
                self.motion, self.throttle, self.brake = "unknown", None, None
        if self.engaged or self.motion == "rolling" or self.remote:
            self._parking = True
            self._drop_manual()          # 还没发出的遥控指令（例如起步）不能排在停车之后再发
        self.engaged = self.remote = False
        self.note = "正在停车并挂空挡" if self._parking else "未开启自动输出"

    def take_over(self, now: float) -> bool:
        """遥控器接管：暂停自动输出，但**不**走停车序列（不松油门、不刹车、不回正、不挂空挡）——车辆保持当前状态，
        接下来操作员点哪条就发哪条。已排进计划的自动指令不再发，在途的那一条照常完成。

        与关闭自动输出（disengage）不同：关闭是“停下来交还”，接管是“我来开”。恢复要重新开启自动输出，
        它把车辆状态当作未知，从松油门、刹车、空挡→前进挡→起步重新开始。返回接管前自动输出是否在工作。"""
        was = self.engaged or self._parking
        self.engaged = self._parking = False
        self.remote = True
        self.note = "遥控接管：自动输出已暂停，车辆保持当前状态" if was else "遥控中"
        return was

    def queued(self, kind: str):
        """遥控器连点时的基准值：最后一条已排队（或在途）的同类人工指令生效之后的值，没有就用当前状态。

        kind：gear → "D"/"N"/"R"/"?"；throttle → 油门数值（起步指令算作 200）或 None；steer → 转向数值或 None。
        不这样算的话，连点两下“向左”在第一条还没发出时都会按当前值 +2，结果只打了 2 而不是 4。"""
        gears = {"AT+D249": "D", "AT+B249": "N", "AT+R249": "R"}
        pending = [self._pending.command] if self._pending is not None else []
        for command in reversed(pending + list(self._manual)):
            if kind == "gear" and command.kind == "gear":
                return gears[command.text]
            if kind == "throttle" and command.kind in ("throttle", "start"):
                return command.value
            if kind == "throttle" and command is protocol.TAP_BRAKE:
                return None
            if kind == "steer" and command.kind == "steer":
                return command.value
            if command.kind in ("raw", "estop"):
                return "?" if kind == "gear" else None
        return {"gear": self.gear, "throttle": self.throttle, "steer": self.steer}[kind]

    def emergency_stop(self, now: float) -> None:
        """人工急停：立即发 AT+B1 并锁定，解除后才能重新开启自动输出。
        链路不通时也接受：这项请求一直保留到 AT+B1 发出成功（见 link_lost）。"""
        self._request_emergency_stop()
        self.note = "人工急停"

    def _request_emergency_stop(self) -> None:
        self._estop_request = self.estop_latched = True
        self.engaged = self._parking = False
        self._restore_stop, self._estop_again = False, 0     # 急刹取代停车序列；重复的条数从这一次重新算
        self._drop_manual()
        self._retry_at = None           # 每次按下都立即发一次，不等上一次失败后的重试间隔

    def emergency_stop_sent(self, now: float | None = None) -> None:
        """AT+B1 已由链路在状态机之外直接发出成功（收发线程出错时）：未送达的人工急停不必再发，
        车辆按已急刹处理（随后的 link_lost 不再记“恢复后先停车”）。"""
        if now is not None:
            self.last_brake_at = now
        self._estop_request = False
        self.engaged = self._parking = False
        self.motion, self.gear, self.throttle, self.brake = "estop", "?", None, None

    def link_restored(self) -> bool:
        """链路恢复。自动输出不会自行恢复，车辆状态仍然未知。

        中断时车辆正按本软件的指令行驶（自动输出开着、正在停车，或人工起步后在行驶）：它多半还在按
        最后一条指令走，而此时没有人在控制它。先发停车序列（松油门、刹车、回正、挂空挡）。人工急停
        锁定着或还没送达时不发：那由 AT+B1 负责。返回是否开始停车。"""
        stop, self._restore_stop = self._restore_stop, False
        if (stop and self.park_on_restore and not self.engaged
                and not self.estop_latched and not self._estop_request):
            self._parking = True
            self.note = "链路已恢复：正在停车并挂空挡"
            return True
        if self.note.startswith("链路中断"):
            self.note = "链路已恢复；自动输出未开启，车辆状态未知"
        return False

    def reassert_emergency_stop(self) -> bool:
        """车辆有一段时间不应答之后重新应答：人工急停仍锁定着就再发一次 AT+B1。
        不应答期间发出的那一条是否到达无从知道，而操作员要的是车停着，直到他解除。返回是否重发。"""
        if not self.estop_latched or self._estop_request:
            return False
        self._estop_request, self._retry_at = True, None
        self.note = "车辆恢复应答：重发 AT+B1"
        return True

    def reset_emergency(self) -> None:
        self.estop_latched = False
        if not self._estop_request:
            self.note = "急停已解除；车辆仍处于急刹后的停车状态"

    def set_target(self, target: DriveTarget, now: float, *, stop_until: float | None = None) -> None:
        if target.mode not in MODES:
            raise ValueError(f"未知行驶方式：{target.mode!r}")
        # START releases the brake. A veto during the write must survive
        # until we have explicitly stopped, even if a clear frame arrives.
        starting = self._pending is not None and self._pending.command.kind == 'start'
        if self.engaged and (self.motion == 'rolling' or starting or self._rolling_stop):
            if target.mode == 'hold':
                self._rolling_stop = True
            elif self._rolling_stop and target.mode != 'estop':
                # 不缓存制动前的行驶目标，停车后由新画面重新决定。
                target = DriveTarget('hold', None, '等待停车制动完成')
        if target.mode == "estop":
            self._estop_clear_since = None
            # 收发线程可能还在处理上一条指令。后续帧不能抹掉尚未发出的急停，
            # 也不能刷新这次急停的曝光时间或绕过看门狗。
            if self.engaged and self.motion != "estop" and stop_until is not None:
                self._pending_stop_until = min(stop_until, now + self.watchdog)
        elif self._estop_clear_since is None:
            self._estop_clear_since = now
        self._target, self._target_time = target, now
        if target.steer_units is not None and math.isfinite(target.steer_units):
            desired = self._quantize(target.steer_units)
            if self._steer_desired is not None and desired != self._steer_desired:
                self._steer_trend = 1 if desired > self._steer_desired else -1
            self._steer_desired, self._steer_time = desired, now

    def limit_throttle(self, original: DriveTarget, limited: DriveTarget) -> None:
        """Apply only to the matching command. Keep exposure, watchdog and steering clocks."""
        if (original is self._target and original.mode in ('slow', 'cruise')
                and limited.mode in (original.mode, 'coast') and limited.throttle_floor >= original.throttle_floor
                and original.valid_until == limited.valid_until and original.steer_units == limited.steer_units):
            self._target = limited

    def request_status(self) -> None:
        self._status_request = True

    def reset_queries(self) -> None:
        self._status_queries.clear()
        self._untracked_queries = 0

    def answer_query(self, unmatched: float = -math.inf) -> float:
        """Old requests without retained times still own their reply slots."""
        if self._untracked_queries:
            self._untracked_queries -= 1
            return -math.inf
        return self._status_queries.popleft() if self._status_queries else unmatched

    def _allowed_while_latched(self, command: Command) -> bool:
        """急停锁定期间可以发的人工指令：急刹、状态查询、刹车（不含 AT+X0 松刹车）、松开油门、挂空挡、
        转向。挂前进挡 / 倒挡、起步、加油门和原样发送的指令一律拒绝：锁定的意思是车停着，直到操作员解除。"""
        if command.kind in ("estop", "status", "steer"):
            return True
        if command.kind == "brake":
            return command.value is None or command.value > 0
        if command.kind == "throttle":
            return command.value == protocol.VALUE_MAX
        if command.kind == "gear":
            return command.text == protocol.GEAR_NEUTRAL.text
        return False

    def send_manual(self, command: Command) -> None:
        if self.engaged or self._parking:
            raise RuntimeError("自动输出开启或停车过程中不接受人工指令（用遥控器按钮会先接管）")
        if self.estop_latched and not self._allowed_while_latched(command):
            raise RuntimeError(f"急停锁定中，不发送 {command.text}：先解除急停。锁定期间只接受急刹、刹车、"
                               f"松油门（Y{protocol.VALUE_MAX}）、挂空挡、转向和状态查询")
        if command.kind == "estop":
            # 手工输入的 AT+B1 与急停按钮相同：排在它前面、还没发出的人工指令不能在急刹之后再发。
            self._request_emergency_stop()
            self.note = "人工急停"
        else:
            self._manual.append(command)

    @property
    def can_adjust_throttle(self) -> bool:
        """Only before driving or after the controller has parked. Status polling may continue."""
        sending = self._pending is not None and self._pending.command.kind != 'status'
        return (not (self.engaged or self.remote or self._parking or self._manual or sending
                     or self._estop_request or self._estop_again or self.estop_latched or self._restore_stop)
                and (not self.commanded or (self.gear == 'N' and self.throttle == self.released)))

    @property
    def busy(self) -> bool:
        """是否还有未完成的停车 / 急停（含它的重复）/ 人工指令。"""
        return bool(self._parking or self._estop_request or self._estop_again or self._manual or self._pending)

    @property
    def steer_goal(self) -> int | None:
        """取整（含回差、回中带、上限）之后的转向目标；实际发出的 steer 按每条 step_units、间隔 interval_s
        向它靠拢。只读，供记录和窗口显示（v0.34.0）。"""
        return self._steer_desired

    @property
    def estop_pending(self) -> bool:
        """人工急停已提出，AT+B1 还没有发出成功。"""
        return self._estop_request

    @property
    def brake_in_flight(self) -> bool:
        """停车制动正在发送。点刹和松刹车不进入停车状态。"""
        if self._pending is None:
            return False
        command = self._pending.command
        return command.kind == 'estop' or (command.kind == 'brake' and command.value not in (None, 0))

    def camera_stop_pending(self, now: float) -> bool:
        """在原曝光有效期内，待发的自动急停同样禁止提前起步。"""
        return self.engaged and now <= self._pending_stop_until

    def stopping(self, now: float) -> bool:
        """从行驶中请求停车到制动发出，含重试间隔。滑行松油门不算停车。"""
        return (self.brake_in_flight or self.camera_stop_pending(now)
                or (self.engaged and self._rolling_stop))

    @property
    def in_control(self) -> bool:
        """本软件是否向车辆发过、或正要发状态查询以外的指令。只连接并查询过状态时为假。"""
        acting = self._pending is not None and self._pending.command.kind != "status"
        return bool(self.commanded or self.engaged or self._parking or self._estop_request or self._manual or acting)

    def poll(self, now: float) -> Command | None:
        if self._pending is not None:
            return None
        self._pending = self._plan(now)
        if self._pending is not None and self._pending.command.kind == 'status':
            # A reply may have been sampled while sendall was blocked. Only
            # the dispatch time is a lower bound on the sample timestamp.
            self._query_started = now
        return self._pending.command if self._pending else None

    def sent(self, now: float) -> None:
        if self.brake_in_flight:
            self.last_brake_at = now
            if self.motion == 'rolling' or self._rolling_stop:
                self.last_rolling_brake_at = now
        step, self._pending = self._pending, None
        if step is None:
            return
        kind = step.command.kind
        self._t_send = now
        if kind == "gear":
            self._t_gear = now
        elif kind in ("throttle", "start"):
            self._t_throttle = now
        elif kind == "steer":
            self._t_steer = now
        elif kind == "status":
            self._t_status = now
            if len(self._status_queries) == self._status_queries.maxlen:
                self._untracked_queries += 1
            self._status_queries.append(min(now, self._query_started))
        self.commanded = self.commanded or kind != "status"
        self._retry_at, self.failures, self.link_down = None, 0, False
        step.apply(now)

    def failed(self, now: float) -> None:
        step, self._pending = self._pending, None
        self._retry_at = now + self.retry
        self.failures += 1
        if step is not None and step.command.kind == 'start' and self.engaged:
            # A failed write does not prove that the brake stayed applied.
            self.motion, self.throttle, self.brake = 'unknown', None, None
            self._rolling_stop = True
            if self._target.mode != 'estop':
                self._target = DriveTarget('hold', None, '起步未确认，重新制动')
        if step is not None and step.command.kind == "status" and self.link_down:
            # 链路已按中断处理：查询照常按 status_interval_s 进行（用来发现恢复），不按重试间隔加密。
            self._t_status = now
        if step is not None and step.repeat and self.estop_latched:
            # 重复的急刹发不出去（UDP：此前的数据报被拒收）：先发的那一条是否到达已经存疑，
            # 人工急停重新算作没有送达，按重试间隔发到成功。
            self._estop_request = True

    def link_lost(self) -> None:
        """链路中断：已发指令是否到达不再可知，停止自动输出并把状态改回未知。

        还没有送达的人工急停不在此列：操作员要车停下，而车辆可能仍按最后一条指令行驶。
        这项请求保留，此后按重试间隔继续发 AT+B1（见 _plan），链路一恢复就送达。
        中断时车辆正按本软件的指令行驶的，记下来：链路恢复后先让它停下（见 link_restored）。"""
        if self.engaged or self._parking or self.motion == "rolling":
            self._restore_stop = True
        self._estop_again = 0
        self.engaged = self._parking = False
        self._status_request = False
        self._drop_manual()
        self._pending = None
        self.link_down = True
        self.gear, self.motion, self.throttle, self.brake, self.steer = "?", "unknown", None, None, None
        self.note = ("链路中断：人工急停尚未送达，正在重试 AT+B1" if self._estop_request else
                     "链路中断：自动输出已停止，车辆状态未知")

    def server_control_lost(self, reason: str) -> None:
        """服务端仍在线但不再授予网络控制权；停止发驾驶指令并把车辆状态标为未知。"""
        self.engaged = self.remote = self._parking = False
        self._status_request = False
        self._drop_manual()
        self._pending = None
        self.gear, self.motion, self.throttle, self.brake, self.steer = "?", "unknown", None, None, None
        self.watchdog_active = self.steer_missing = False
        self.note = reason

    # ------------------------------------------------------------------ 规划
    def _drop_manual(self) -> None:
        self._manual.clear()
        self._manual_epoch += 1

    def _limit_throttle(self, value) -> int:
        return int(min(max(int(value), self.floor), protocol.THROTTLE_ACTIVE_MAX))

    def _quantize(self, units: float) -> int:
        """四舍五入到协议的整数单位，带回差，避免在相邻两个数值之间来回切换。

        回差只用在反向变化上（与上一次换值的方向相反）：沿上一次的方向继续变化——入弯加深、出弯回落——
        按 0.5 的边界换值，与四舍五入同时。来回切换仍要摆过整个回差带（例如 0↔1 要低于 0.25、高于 0.75），
        防抖与原来相同。hysteresis_reversal_only: false 时两个方向都带回差（v0.32.4 及以前：建议要到 0.75
        才发出第一条 1，回落到 0.25 才回正）。

        回正与 ±1 之间用固定的回中带（center_band_units）：回正时超过离开门限（0.45）即换到 ±1（更大的建议照常
        四舍五入），打着 ±1 时同侧低于回到门限（0.25）才回正。不看上一次换值的方向：v0.32.5 在回正之后记着
        “上一次是变小”，同一侧再来的轻弯算反向变化，要到 0.75（约 11° 方向盘）才发 TL1/TR1。"""
        units = max(-self.steer_limit, min(self.steer_limit, units))
        current = self._steer_desired
        if current is not None and self.center_engage is not None:
            if current == 0:
                if abs(units) <= self.center_engage:
                    return 0
                return int(math.copysign(max(1, math.floor(abs(units) + .5)), units))
            if abs(current) == 1 and units * current > 0 and abs(units) < 1.:
                return current if abs(units) >= self.center_release else 0
        if current is not None:
            margin = .5 + self.steer_hysteresis
            if self.hysteresis_reversal_only and self._steer_trend * (units - current) >= 0:
                margin = .5
            if abs(units - current) <= margin:
                return current
        return int(math.floor(units + .5))

    def _mode(self, now: float) -> str:
        self.watchdog_active = self.steer_missing = False
        if self._target_time is None:
            return "hold"
        deadline = self._target.valid_until
        if now - self._target_time > self.watchdog or (deadline is not None and not now <= deadline):
            self.watchdog_active = True
            return "hold"
        mode = self._target.mode
        if mode in ("cruise", "slow") and self.steer_timeout > 0:
            # 画面说可以行驶，却没有给出往哪打方向：不带着上一条转向指令加油门走下去。行驶中容许短暂缺失；
            # 没有在行驶时（刚开启、刹车等待之后、原车停过）要这一帧就有建议才起步：凭不到 1 秒前的旧建议
            # 起步，建议若没有跟着回来，起步指令发出零点几秒后又得松油门。
            stale = self._steer_time is None or now - self._steer_time > self.steer_timeout
            if stale or (self.motion != "rolling" and self._steer_time != self._target_time):
                self.steer_missing = True
                return "hold"
        return mode

    def _plan(self, now: float) -> _Step | None:
        if self._estop_request:
            # 不受指令间隔限制，失败后立即重发。链路已按中断处理之后改为按重试间隔发，直到发出成功。
            if self.link_down and self._retry_at is not None and now < self._retry_at:
                return None
            return _Step(protocol.EMERGENCY_STOP, self._after_estop)
        if self._estop_again:
            # 没有送达确认的链路：急刹隔一个指令间隔再发，发完之前不发别的指令。
            if now < self._estop_again_at or (self._retry_at is not None and now < self._retry_at):
                return None
            return _Step(protocol.EMERGENCY_STOP, self._after_estop_again, repeat=True)
        mode = self._mode(now) if self.engaged else None
        if self.motion != "estop" and (mode == "estop" or self.camera_stop_pending(now)):
            reason = self._target.reason if mode == "estop" else "先前画面要求停车"
            self.note = f"急停：{reason}" if reason else "急停"
            return _Step(protocol.EMERGENCY_STOP, self._after_estop)
        if self._retry_at is not None and now < self._retry_at:
            return None
        # Compare clock readings directly. Subtracting e.g. 10.1 - 10.
        # can miss the first legal brake/start slot by one polling cycle.
        if now < self._t_send + self.command_interval:
            return None
        if self._manual:
            command = self._manual[0]
            if command.kind == "gear" and now < self._t_gear + self.gear_interval:
                self.note = "人工换挡：等待换挡间隔"
                return None
            if command.kind == "start" and now < self._t_gear + self.start_delay:
                self.note = "人工起步：等待挂挡完成"
                return None
            return _Step(command, self._after_manual(command))
        self._in_sequence = False
        step = self._park(now) if self._parking else self._drive(mode, now) if self.engaged else None
        if step is None and self._status_request:
            return _Step(protocol.STATUS, self._after_status)
        if (step is None and self.status_interval > 0 and now - self._t_status >= self.status_interval
                and self._status_slot(now)):
            # 没有别的指令要发时定时查询：巡航稳定后软件不发指令，不查询就无从知道链路是否还在。
            return _Step(protocol.STATUS_POLL, self._after_status)
        return step

    def _status_slot(self, now: float) -> bool:
        if not self._in_sequence:
            return True
        # 相机起步时，空挡→前进挡→起步的等待可长于车速回报的有效期。
        # 只用空闲时隙续查，保留下一条换挡或起步指令的间隔。挂挡等待
        # 结束后若方向还没到位，空闲时仍可查询。停车、录像时序不变。
        if self._parking or self._target.valid_until is None:
            return False
        wait = self.start_delay if self.gear == "D" else self.gear_interval
        remaining = self._t_gear + wait - now
        return remaining <= 0. or remaining >= self.command_interval + 1e-3

    def _stop_rolling(self) -> _Step | None:
        """松油门，再刹车。已处于刹车状态时返回 None。"""
        if self.motion == "braked":
            return None
        if self.motion == 'rolling':
            # 看门狗或转向缺失也可直接触发停车，未必经过 set_target(hold)。
            self._rolling_stop = True
        if self.throttle != self.released:
            return _Step(protocol.throttle(self.released), self._set_throttle(self.released))
        return _Step(protocol.brake(self.hold_brake), self._after_brake)

    def _drive(self, mode: str, now: float) -> _Step | None:
        if self.motion == "estop":
            if mode == "estop":
                self.note = f"急停保持：{self._target.reason}" if self._target.reason else "急停保持"
                return None
            if self._estop_clear_since is None:
                # 最后一帧仍是“停车”，此后没有新的画面结果（暂停、卡顿）：建议并没有解除。
                self.note = "急停保持：等待新的画面结果"
                return None
            waited = now - self._estop_clear_since
            if waited < self.resume_delay:
                self.note = f"停车建议已解除，{self.resume_delay - waited:.1f} s 后重新起步"
                return None
            self.motion, self.gear = "braked", "?"
        reason = f"：{self._target.reason}" if self._target.reason else ""
        if mode == "hold":
            advice = f"（行驶建议：{self._target.reason}）" if self._target.reason else ""
            self.note = ("画面结果超时：松油门并刹车" if self.watchdog_active else
                         f"没有转向建议：松油门并刹车{advice}" if self.steer_missing else
                         "等待画面结果" if self._target_time is None else f"刹车等待{reason}")
            return self._stop_rolling()
        if self.motion == "unknown":
            self.note = "建立初始状态：松油门并刹车"
            return self._stop_rolling()
        if mode == "coast":
            self.note = f"松油门{reason}"
            if self.motion != "rolling":
                return None
            if self.throttle != self.released:
                return _Step(protocol.throttle(self.released), self._set_throttle(self.released))
            return self._steer_step(now)
        if self.motion == "braked":
            return self._start(now)
        self.note = MODE_TEXT[mode] + reason
        return self._steer_step(now) or self._throttle_step(mode, now)

    def _start(self, now: float) -> _Step | None:
        """车辆刹着：挂前进挡（先回空挡），等挂挡完成后起步。set_before_start：换挡、挂挡的等待里先把方向
        打到当前建议值，方向到位才发 AT+C200，车辆按建议的方向起步，不带着停车前的转向走出去。"""
        self._in_sequence = True
        if self.gear != "D":
            gear_ready = self._t_gear + self.gear_interval
            if now < gear_ready:
                # 任何指令发出后要隔 command_interval 才能发下一条：离换挡不到一个指令间隔（另留 1 ms 抵消浮点误差）
                # 时不再插转向，换挡指令仍在原来的时刻发出，转向留到换挡之后。
                room = gear_ready - now >= self.command_interval + 1e-3
                return self._steer_before_start(now, "起步准备：等待换挡间隔", room)
            if self.gear != "N":
                self.note = "起步准备：挂空挡"
                return _Step(protocol.GEAR_NEUTRAL, self._set_gear("N"))
            self.note = "起步准备：挂前进挡"
            return _Step(protocol.GEAR_DRIVE, self._set_gear("D"))
        if now < self._t_gear + self.start_delay:
            return self._steer_before_start(now, "起步准备：等待挂挡完成")
        if self.set_before_start and (self.steer is None or self._steer_desired not in (None, self.steer)):
            return self._steer_before_start(now, "起步准备：等待方向到位")
        self.note = "起步"
        return _Step(protocol.START, self._after_start)

    def _steer_before_start(self, now: float, waiting: str, room: bool = True) -> _Step | None:
        """起步前的等待里先打方向（set_before_start）。车辆刹着；转向仍按每条最多 step_units、间隔 interval_s。
        room 为假（离换挡已不到一个指令间隔）时这一次不发。"""
        step = self._steer_step(now) if self.set_before_start and room else None
        self.note = waiting if step is None else "起步准备：先把方向打到建议值"
        return step

    def _throttle_step(self, mode: str, now: float) -> _Step | None:
        goal = self.throttle_for[mode]
        if mode == "slow" and self._target.throttle_floor:
            goal = max(goal, self._limit_throttle(self._target.throttle_floor))
        if mode == "cruise":
            self._slow_tapped = False
        elif self.tap_on_slow and not self._slow_tapped:
            return _Step(protocol.TAP_BRAKE, self._after_tap)
        if now < self._accelerate_after and (self.throttle is None or goal < self.throttle):
            self.note = f"起步指令已发，等待 {self._accelerate_after - now:.1f} 秒后再按当前建议加油"
            return None
        if self.throttle is None:
            # After a tap brake, reapply the requested target without a higher throttle pulse.
            value = goal
            return _Step(protocol.throttle(value), self._set_throttle(value))
        if goal > self.throttle:
            return _Step(protocol.throttle(goal), self._set_throttle(goal))
        if goal < self.throttle and now - self._t_throttle >= self.throttle_interval:
            value = max(goal, self.throttle - self.throttle_step)
            return _Step(protocol.throttle(value), self._set_throttle(value))
        return None

    def _steer_step(self, now: float) -> _Step | None:
        if self.steer is None:
            return _Step(protocol.STEER_CENTER, self._set_steer(0))
        desired = self._steer_desired
        if desired is None or desired == self.steer or now - self._t_steer < self.steer_interval:
            return None
        value = self.steer + max(-self.steer_step, min(self.steer_step, desired - self.steer))
        return _Step(protocol.steer(value), self._set_steer(value))

    def _park(self, now: float) -> _Step | None:
        self._in_sequence = True
        if self.motion != "estop":
            step = self._stop_rolling()
            if step is not None:
                return step
        if self.steer != 0:
            return _Step(protocol.STEER_CENTER, self._set_steer(0))
        if self.gear != "N":
            if now < self._t_gear + self.gear_interval:
                return None
            return _Step(protocol.GEAR_NEUTRAL, self._after_parked)
        self._parking, self._in_sequence = False, False
        self.note = "已停车并挂空挡"
        return None

    # ------------------------------------------------------------------ 指令发出后的状态
    def _set_throttle(self, value: int):
        def apply(_now):
            self.throttle = value
        return apply

    def _set_gear(self, gear: str):
        def apply(_now):
            self.gear = gear
        return apply

    def _set_steer(self, value: int):
        def apply(_now):
            self.steer = value
        return apply

    def _after_brake(self, _now) -> None:
        self._rolling_stop = False
        self.motion, self.brake = "braked", self.hold_brake

    def _after_start(self, now) -> None:
        self._accelerate_after = now + self.start_settle_s
        self.motion, self.throttle, self.brake = "rolling", protocol.THROTTLE_START, 0
        self._slow_tapped = False

    def _after_tap(self, _now) -> None:
        self._slow_tapped, self.throttle = True, None

    def _after_status(self, _now) -> None:
        self._status_request = False

    def _after_parked(self, _now) -> None:
        self.gear, self._parking = "N", False
        self.note = "已停车并挂空挡"

    def _after_estop(self, now) -> None:
        # 急刹后的挡位由车辆决定，这里按未知处理：重新起步必须再走 空挡→前进挡。
        self._rolling_stop = False
        self._pending_stop_until = -math.inf
        manual, self._estop_request = self._estop_request, False
        self.motion, self.gear, self.throttle, self.brake = "estop", "?", None, None
        # 有的执行端会在 AT+B1 后自行回正，有的保留原角度。不能把急刹前的
        # 非零转角当成已经到位；自动复起时重新回正，再逐步打至本帧建议值。
        if self.engaged and self.steer != 0:
            self.steer = None
        self._estop_clear_since = None
        self._estop_again, self._estop_again_at = max(0, self.estop_repeat - 1), now + self.command_interval
        if manual or self.estop_latched:
            self.note = "人工急停：已发送 AT+B1"

    def _after_estop_again(self, now) -> None:
        # 这一条在途时计数可能已被清零（重新开启自动输出、再次急停、链路中断）：不能减成负数。
        self._estop_again, self._estop_again_at = max(0, self._estop_again - 1), now + self.command_interval

    def _after_manual(self, command: Command):
        epoch = self._manual_epoch

        def apply(now):
            if epoch != self._manual_epoch:
                # 指令在途时队列已被急停或开启自动输出清空：队列里没有它了，不能再去取，更不能取走之后新排
                # 进来的指令。指令确实发出了，但不在此后的计划里，车辆状态按未知处理：急停随后发 AT+B1；
                # 自动输出重新松油门、刹车，再走 空挡→前进挡→起步，不沿用人工挂的挡位和人工起步。
                self.gear, self.motion, self.throttle, self.brake, self.steer = "?", "unknown", None, None, None
                return
            self._manual.popleft()
            if command.kind == "gear":
                self.gear = {"AT+D249": "D", "AT+B249": "N", "AT+R249": "R"}[command.text]
            elif command.kind == "start":
                self._after_start(now)
            elif command.kind == "throttle":
                self.throttle = command.value
            elif command.kind == "brake":
                if command is protocol.TAP_BRAKE:
                    self.throttle = None
                else:
                    self.brake = command.value
                    if command.value:
                        self.motion = "braked"
                    elif self.motion == "braked":
                        self.motion = "unknown"
            elif command.kind == "steer":
                self.steer = command.value
            elif command.kind == "raw":
                self.gear, self.motion, self.throttle, self.brake, self.steer = "?", "unknown", None, None, None
            self.note = f"人工指令已发送：{command.text}"
        return apply
