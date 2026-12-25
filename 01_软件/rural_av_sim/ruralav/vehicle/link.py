"""车辆链路：后台线程按状态机给出的时序收发指令，界面线程只提交目标和读取快照。

每次会话都要显式 connect() 并 set_auto(True) 才会向车辆发送行驶指令；软件启动时不自动连接。
协议没有心跳：本程序被强行结束或电脑断网时，车辆会保持最后一条指令，实车测试必须有人随时可以人工急停。

链路是否还在，靠有效的 AT+STA 状态回包确认；TCP/UDP 写入成功本身不算已连接。
初次连接没有有效状态回包即判为未确认，不能遥控；已确认连接连续 3 次查询没有回包时按中断处理。
UDP 接收方必须把状态回包发回本机源地址；只展示收到的数据、不回包的旧式 UDP 端口不能安全确认连接。
链路按中断处理之后只发两种指令：定时查询（用来发现链路恢复），和还没送达的人工急停（按重试间隔发到成功）。
链路恢复时，中断前车辆正按本软件的指令行驶的，先发停车序列（松油门、刹车、回正、挂空挡）：这段时间里
没有人在控制它。自动输出不会自行恢复。
"""
from __future__ import annotations

import atexit
import csv
import json
import math
import re
import threading
import time
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from . import protocol
from .carla_status import MAX_LANE_STATUS_AGE_S, MAX_REPLY_AGE_S, CarlaStatus, parse_carla_status
from .controller import MODE_TEXT, DriveTarget, VehicleController
from .mapping import MOVING_MODES, STOPPED_KMH, recorded_speed_kmh, steer_basis, target_from_result
from .transport import UDP_REJECTED, RemoteRejected, SendResult, ServerControlApi, create_transport, estop_repeat
from ..config import camera_vision_active, carla_live_vehicle
from ..planning.advisory import can_approach_stop, pending_start_signal

# Includes analysis, result queue and any prior exposure used for guidance.
MAX_CAMERA_AGE_S = .6
START_SIGNAL_HOLD = "起步信号待确认，等待当前画面确认绿灯或人工接管"

CONNECTION_TEXT = {
    "idle": "未连接", "checking": "正在等待服务端状态回包…", "online": "已连接（状态回包已确认）",
    "sent": "已发送（未确认连接）",
    "dry_run": "演练模式（不发送）", "no_vehicle": "中继可达，车辆未注册", "unreachable": "链路不通",
    "lost": "链路中断"}
USABLE = ("online", "dry_run")
MAX_FAILURES = 3
NO_ANSWER = f"车辆不再回传：连续 {MAX_FAILURES} 次状态查询没有应答"
CARLA_REPLY_GRACE_S = 1.5
NO_STATUS_RESPONSE = "未收到有效的 AT+STA 状态回包，连接未确认；请检查服务端和回传路由"
LOG_COLUMNS = ("wall_time", "elapsed_s", "event", "command", "label", "ok", "detail",
               "frame_idx", "video_t_s", "advisory", "mode", "steer_target_units", "controller_note")
# v0.34.0（vehicle.log.precision_columns）：接在原有各列之后，原有列的名称和顺序不变。
#   steer_wheel_deg       车辆跟的方向盘角（度，左正；换算成协议数值之前）
#   steer_ratio           换算所用的转向比
#   steer_units_exact     连续期望值：方向盘角 / 转向比 × units_per_front_wheel_deg，未限幅、未取整（同 steer_target_units，多两位小数）
#   steer_units_limited   按 max_units 限幅后的连续期望值
#   steer_goal_units      取整（含回差、回中带）后的整数目标
#   steer_sent_units      此刻已发出的转向数值（每条最多 step_units、间隔 interval_s 向目标靠拢）
#   steer_round_err       steer_units_limited − steer_goal_units：取整与回差造成的差
#   steer_track_err       steer_units_limited − steer_sent_units：车辆此刻实际收到的与连续期望之差
PRECISION_COLUMNS = ("steer_wheel_deg", "steer_ratio", "steer_units_exact", "steer_units_limited", "steer_goal_units",
                     "steer_sent_units", "steer_round_err", "steer_track_err")


def _start_speed_kmh(result):
    from ..planning.steering_wheel import SteeringWheelEstimator
    speed = recorded_speed_kmh(result)
    source = getattr(result.prediction, 'speed_source', None)
    if source in SteeringWheelEstimator.OBSERVED_SPEED_SOURCES and 0. <= speed < math.inf:
        return speed
    return math.nan


class VehicleLink:
    def __init__(self, cfg: dict, transport=None, clock=time.monotonic, log_dir: str | Path | None = None):
        self.options = cfg["vehicle"]
        self.camera_control = (camera_vision_active(cfg) or self.options.get("live_camera", False)
                               or carla_live_vehicle(self.options))
        signal = cfg.get('advisory', {}).get('signal') or {}
        self._signal_limits = dict(moving=float(signal.get('moving_speed_mps', .8)),
                                   reaction=float(signal.get('reaction_s', 1.)),
                                   decel=float(signal.get('comfort_decel_mps2', 2.5)),
                                   signal_near=float(signal.get('stop_within_m', 25.)))
        self.default_ratio = float(cfg.get("steering_wheel", {}).get("steering_ratio") or 15.)
        self.controller = VehicleController(self.options)
        self._injected_transport = transport is not None
        self.transport = transport if transport is not None else create_transport(self.options["transport"])
        self.remote_api = ServerControlApi(self.options["transport"])
        self.controller.estop_repeat = estop_repeat(self.options, self.transport)
        self.clock = clock
        self.return_delay = float(self.options["transport"].get("return_delay_s", .8))
        self.video_gap = float(self.options["timing"]["video_gap_s"])
        self.connection = "idle"
        self.error = ""
        self.last_reply = ""
        self.brake_pressure_raw = None
        self._pressure_at = -math.inf
        self._last_reply_at: float | None = None
        # 仅用于显示。远端回包可能晚于当前控制周期，不能写回驾驶状态机。
        self._reported_vehicle = {}
        self._reported_at = -math.inf
        self._server_stamp = 0
        self._refresh_thread = None
        self._refresh_until = 0.
        self._human_takeover = False
        self._carla_status: CarlaStatus | None = None
        self._lane_frame = None
        self._lane_frame_at = -math.inf
        self._collision_latched = False
        self._collision_hits: int | None = None
        self.server_control: bool | None = None
        self.server_upper_enabled: bool | None = None
        self.server_control_reason = ""
        self.sent_count = self.failed_count = 0
        self.events: deque = deque(maxlen=300)
        self.event_total = 0
        self.target = DriveTarget()
        self._rolling_only = False
        self._unverified_rolling_frame = False
        self._approach_signal = None
        self._start_signal_pending = False
        self._awaiting_green_start = False
        self._yellow_recheck: tuple[float, int] | None = None  # latest exposure, consecutive clear frames
        self._amber_region = None
        self._yellow_release = max(8, int(cfg.get('advisory', {}).get('release_frames', 8)))
        self.steer_basis: tuple[float, float] | None = None   # 车辆跟的方向盘角、转向比（v0.34.0，只用于记录和显示）
        self.frame = (None, None, "")
        log = self.options.get("log", {})
        self._precision_columns = bool(log.get("precision_columns", True))
        self._frame_rows = bool(log.get("frame_rows", True))
        self.log_path: Path | None = None
        self._log_dir = Path(log_dir) if log_dir else None
        self._log_file = self._log_writer = None
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = False
        self._t0 = clock()
        self._reply_due: float | None = None
        self._reply_visible = False                 # 待读的回传里有人工查询的：显示在窗口记录里
        # 只有有效的 AT+STA 回包才证明服务端在线。已确认的链路连续丢失三次回包才判中断。
        self._answers = False
        self._unanswered = 0
        self._silent = False
        self._outage = False                        # 链路被判为不通之后、恢复之前
        self._alive_at = -math.inf                  # 最近一次有证据表明对端在接收的时刻
        self._estop_at: float | None = None         # 最近一次发出急刹的时刻
        self._last_video_t: float | None = None
        self._latest_exposure = -math.inf
        self._last_frame: tuple | None = None       # 最近一次提交的（帧号, 视频时间）；开启自动输出时不清除
        self._hold_until = 0.

    # ------------------------------------------------------------------ 界面线程接口
    def connect(self) -> None:
        """启动收发线程并用 AT+STA 检查链路；结果通过 snapshot() 读取。"""
        with self._lock:
            self._clear_report()
            if self._thread is not None and self._thread.is_alive():
                self.connection, self.error = "checking", ""
                self._unanswered = 0
                self.controller.request_status()
                self._wake.set()
                return
            self._stop = False
            self._open_log()
            self.connection, self.error = "checking", ""
            self._unanswered, self._silent, self._reply_due = 0, False, None
            self._event("INFO", detail=f"连接：{self.transport.describe()}")
            self.controller.request_status()
            self._thread = threading.Thread(target=self._run, name="vehicle-link", daemon=True)
            self._thread.start()
            atexit.register(self.close)

    def set_auto(self, enabled: bool, reason: str = "") -> None:
        """reason：不是操作员关闭的（例如软件内部出错）时说明原因，写入记录。可在任何线程调用。"""
        with self._lock:
            now = self.clock()
            if enabled:
                if self.connection not in USABLE:
                    raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}），不能开启自动输出")
                if self.server_control is False:
                    raise RuntimeError(self.server_control_reason or "车载服务端未授予上位机控制权限")
                if self._collision_latched:
                    raise RuntimeError(self._collision_lock_reason())
                if carla_live_vehicle(self.options):
                    if self._carla_status is not None and not self._carla_status.vision_tl14:
                        raise RuntimeError('仿真转向标尺不匹配，请从启动菜单重新启动 CARLA')
                    status = self._fresh_carla_status(now)
                    if not self._camera_status_ready(status):
                        raise RuntimeError('等待本机 CARLA 相机回报' if self.options.get('carla_navigation')
                                           else '等待本机 CARLA 无导航模式回报')
                self.controller.engage(now)
                self._last_video_t = None
                self._event("INFO", detail="开启自动输出")
            elif self.controller.engaged or self.controller.remote:
                if self._server_api_controls_commands():
                    self._remote_via_server("park")
                    self.controller.remote = False
                    self.controller.engaged = self.controller._parking = False
                    self.controller._drop_manual()
                    self.controller.note = "停车指令已交由车载服务端执行"
                    self._event("INFO", detail="关闭自动输出：服务端停车" + (f"（{reason}）" if reason else ""))
                else:
                    self.controller.disengage(now)
                    self._event("INFO", detail="关闭自动输出：停车并挂空挡" + (f"（{reason}）" if reason else ""))
        self._wake.set()

    def _camera_target(self, result, target, now):
        """Use the timestamp of the evidence, even when the UI carries a band forward."""
        from ..planning.corridor_steering import CorridorSteeringEstimator
        captured = getattr(result, 'lane_capture_time', None)
        guidance = getattr(result, 'road_guidance', None)
        # Telemetry can establish standstill but cannot supply a path for
        # starting. A steering sample alone may outlive a lost corridor.
        if guidance is None and getattr(result.prediction, "raw_speed_mps", None) == 0.:
            return DriveTarget('hold', None, '起步等待本帧视觉走廊')
        # A turn computed before a road or speed dropout may still look
        # valid. Releasing a brake requires both inputs on this exposure.
        if self.controller.engaged and self.controller.motion in ('braked', 'estop'):
            if not getattr(guidance, 'enabled', False):
                return DriveTarget('hold', None, '起步等待本帧视觉走廊')
            if not math.isfinite(_start_speed_kmh(result)):
                return DriveTarget('hold', None, '起步等待本帧有效车速')
        age = getattr(guidance, 'observation_age_s', 0.)
        turn = getattr(result, 'steering_wheel_turn', None)
        # steer_basis accepts the current filtered changeover target even
        # when the display is waiting for the old angle to cross zero.
        if (not isinstance(captured, (float, int)) or not isinstance(age, (float, int))
                or not 0. <= age <= MAX_CAMERA_AGE_S or not 0. <= now - captured <= MAX_CAMERA_AGE_S - age
                or getattr(turn, 'source', None) != CorridorSteeringEstimator.SOURCE
                or target.steer_units is None or not math.isfinite(target.steer_units)
                or (guidance is not None and not guidance.valid)):
            return DriveTarget('hold', None, '等待新鲜视觉转向建议')
        # A result can arrive during the send or just after it. Its image
        # may still predate the brake even if it meets the normal age limit.
        observed = captured - age
        if (self.controller.camera_stop_pending(now) or self.controller.brake_in_flight
                or observed <= self.controller.last_rolling_brake_at):
            return DriveTarget('hold', None, '等待制动指令发出后的新画面')
        if self.controller.motion != 'rolling' and getattr(guidance, 'restart_path_blocked', False):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        return replace(target, valid_until=observed + MAX_CAMERA_AGE_S)

    def _camera_speed_target(self, result, target, speed_kmh, feedback_source):
        """Apply the same stop envelope to new feedback without promoting a WAIT or STOP."""
        signal = getattr(result, 'signal', None)
        stop = getattr(signal, 'stop', None)
        if (result.advisory.state == 'SLOW' and not getattr(result.advisory, 'crosswalk_only', False)
                and getattr(signal, 'state', None) in ('red', 'yellow')
                and (getattr(stop, 'kind', None) in ('stop_line', 'crosswalk') or getattr(stop, 'approach', False))):
            # A setpoint, recording or throttle estimate is not live vehicle
            # feedback. Only a matched speed adapter supplies speed_kmh.
            if speed_kmh is None or getattr(result.prediction, 'speed_source', None) != feedback_source:
                return DriveTarget('hold', None, '红黄灯前缺少实测车速，停车等待')
            guide = result.road_guidance
            verified = (result.calibrated and guide is not None and guide.valid and guide.vehicle_anchored
                        and guide.polygon_ground is not None and not guide.pavement_unverified
                        and guide.observation_age_s == 0.)
            speeds = (recorded_speed_kmh(result), speed_kmh)
            if (self.controller.motion != 'rolling'
                    or not all(can_approach_stop(signal, speed/3.6, verified_path=verified, **self._signal_limits)
                               for speed in speeds)):
                return DriveTarget('hold', None, '红黄灯前缓行条件不足，停车等待')
            self._approach_signal = signal
            coast_only = math.isfinite(getattr(stop, 'coast_range_m', math.nan))
            mode = 'coast' if coast_only or speed_kmh >= 5.5 or target.mode == 'coast' else 'slow'
            return replace(target, mode=mode, reason=result.advisory.reason)
        if speed_kmh is None:
            return target
        if self._restart_needs_road(speed_kmh):
            return DriveTarget('hold', None, '停车后等待本帧近处路面确认')
        # Actuator calibration for the feedback-equipped simulator. A zebra
        # alone can limit gas, but never substitutes for the stop-bar checks.
        zebra = target.mode == 'slow' and getattr(result.advisory, 'crosswalk', False)
        if zebra and speed_kmh < 11. and getattr(result.advisory, 'crosswalk_only', False):
            floor = round(max(204., min(233., 219. + 3.*(speed_kmh-7.))))
            return replace(target, reason=result.advisory.reason, throttle_floor=floor)
        if speed_kmh >= (9. if target.mode == 'slow' else 12.):
            return replace(target, mode='coast', reason='仿真控速')
        return replace(target, reason=result.advisory.reason, throttle_floor=219 if zebra else 0)

    def _restart_needs_road(self, speed_kmh):
        # A post-brake image may have used the last rolling speed. A halt
        # reported before or after analysis must veto the same pending start.
        return (self._unverified_rolling_frame and self.controller.motion in ('braked', 'estop')
                and speed_kmh < STOPPED_KMH)

    def _guard_rolling_only(self, result, target, speed_kmh):
        """A held display corridor may bridge a short gap, never authorize a restart."""
        guidance = getattr(result, 'road_guidance', None)
        self._rolling_only = bool(target.valid_until is not None and guidance is not None and
                                  (guidance.pavement_unverified or guidance.observation_age_s > 0.))
        if not self._rolling_only:
            return target
        c = self.controller
        braking = c._pending is not None and c._pending.command.kind in ('brake', 'estop')
        # Initial gear and motion are unknown until the mandatory brake was
        # sent. Check again before issuing a command, including during setup.
        stopped = (c.motion in ('braked', 'estop') or (c.motion != 'rolling' and c.gear == 'D')
                   or recorded_speed_kmh(result) < STOPPED_KMH
                   or (speed_kmh is not None and speed_kmh < STOPPED_KMH))
        if stopped or braking:
            return DriveTarget('hold', None, '起步等待本帧路面确认')
        return target

    def _guard_approach_feedback(self, speed_kmh):
        # Between images the chassis can veto an already verified approach.
        # Feedback alone must never refresh the exposure or permit a start.
        if self._approach_signal is not None and not can_approach_stop(
                self._approach_signal, speed_kmh/3.6, verified_path=True, **self._signal_limits):
            self.hold('红黄灯前缓行条件不足，停车等待')

    def _amber_region_clear(self, signal):
        # A dark housing at the candidate itself prevents clearance. An
        # unrelated unlit detection elsewhere is not a second colour vote.
        for lamp in signal.lamps:
            if not lamp.relevant:
                continue
            if self._amber_region is None or lamp.color != 'off':
                return False
            x, y, r, b = self._amber_region
            left, top, right, bottom = lamp.box
            pad = max(8., r-x, b-y)
            if left < r+pad and right > x-pad and top < b+pad and bottom > y-pad:
                return False
        return True

    def _recheck_stationary_yellow(self, result, target, now, fresh):
        """Only an isolated, unconfirmed amber seen at rest can be ruled out without green."""
        signal, c = getattr(result, 'signal', None), self.controller
        expected_raw = 'yellow' if self._yellow_recheck is None else 'none'
        if self._yellow_recheck is None:
            self._amber_region = None
        if (c.motion not in ('unknown', 'braked') or c.brake_in_flight or c.remote
                or c.estop_latched or c.camera_stop_pending(now) or target.mode == 'estop'
                or (signal is not None and (signal.state != 'none' or signal.stop is not None
                                            or signal.raw_state != expected_raw))):
            self._yellow_recheck = None
            return
        # WAIT may be the advisory's own amber veto. Inspect the exposure
        # directly, but only a fully authorised target can remove the veto.
        captured = getattr(result, 'lane_capture_time', None)
        guide = getattr(result, 'road_guidance', None)
        speed = _start_speed_kmh(result)
        current = (self.camera_control and fresh and not self._outage and not c.link_down
                   and math.isfinite(speed) and type(captured) in (float, int)
                   and 0. <= now - captured <= MAX_CAMERA_AGE_S and captured > c.last_rolling_brake_at
                   and signal is not None and signal.enabled and not signal.turning and signal.observation_age_s == 0.
                   and (self._yellow_recheck is None or self._amber_region_clear(signal))
                   and guide is not None and guide.enabled and guide.valid and guide.vehicle_anchored
                   and guide.restart_path_verified and not guide.restart_path_blocked
                   and not guide.pavement_unverified and guide.observation_age_s == 0.)
        if self._yellow_recheck is None:
            # A resolved lens can be occluded. Missing its housing later
            # is never sufficient to dismiss that sighting.
            if current and speed < STOPPED_KMH:
                lit = [lamp for lamp in signal.lamps if lamp.relevant and lamp.color != 'off']
                if all(lamp.shape == 'unknown' and lamp.size_px == 0. for lamp in lit):
                    self._yellow_recheck = (captured, 0)
                    if len(lit) == 1:
                        self._amber_region = lit[0].box
            return
        previous, count = self._yellow_recheck
        if not current or captured <= previous:
            self._yellow_recheck = (previous, 0)
            return
        count = count + 1 if captured - previous <= MAX_CAMERA_AGE_S else 1
        self._yellow_recheck = (captured, count)
        if count >= self._yellow_release and target.mode in MOVING_MODES and target.valid_until is not None:
            self._start_signal_pending = False
            self._yellow_recheck = None

    def _guard_start_signal(self, result, target, was_approaching, now, fresh):
        """Veto a new start during a stop-colour vote. Never issue a movement command."""
        signal = getattr(result, "signal", None)
        # A WAIT frame can carry the only stop-colour observation. Latch
        # it even when another gate already vetoed motion. A green can
        # clear it only after age, pause, route, steering and obstacle gates.
        moving_target = target.mode in MOVING_MODES
        # A stop for a car can coincide with the last sighting of a signal.
        # The controller still reports rolling until the brake is sent.
        stopped = (not moving_target or self.controller.motion != 'rolling'
                   or self.controller.brake_in_flight or self.controller.camera_stop_pending(now))
        # A watchdog brake or intervening obstacle may catch the light
        # above the image. Require a new green before moving off again.
        if was_approaching and stopped:
            self._start_signal_pending = True
            self._yellow_recheck = None
        # A green can permit shifting or steering without sending START.
        # Recheck every new image until the controller actually starts.
        was_pending = self._start_signal_pending or (
            self._awaiting_green_start and self.controller.motion != 'rolling')
        # A single unresolved red/yellow pixel can appear long after an
        # unrelated obstacle or road-quality stop. It must not create a new
        # start veto once the braking event is over. Keep the conservative
        # behavior for an active/recent brake, an explicit planner stop, or an
        # already latched signal. Confirmed red/yellow states still go through
        # pending_start_signal unchanged.
        pending_signal = signal
        after_non_signal_stop = False
        if (signal is not None and not was_pending and not self._start_signal_pending
                and getattr(signal, 'state', 'none') == 'none'
                and getattr(signal, 'raw_state', 'none') in ('red', 'yellow')
                and getattr(signal, 'stop', None) is None):
            last_brake = getattr(self.controller, 'last_rolling_brake_at', -math.inf)
            recent_brake = (self.controller.brake_in_flight
                            or self.controller.camera_stop_pending(now)
                            or (math.isfinite(last_brake) and 0. <= now-last_brake <= MAX_CAMERA_AGE_S))
            cold_start = not math.isfinite(last_brake)
            advisory_state = getattr(getattr(result, 'advisory', None), 'state', '')
            after_non_signal_stop = bool(recent_brake and advisory_state not in ('WAIT', 'STOP'))
            if not recent_brake and not cold_start and advisory_state not in ('WAIT', 'STOP'):
                pending_signal = replace(signal, raw_state='none')
        self._start_signal_pending = pending_start_signal(
            pending_signal, was_pending, stopped=stopped, can_release=moving_target and fresh,
            after_non_signal_stop=after_non_signal_stop)
        self._awaiting_green_start = was_pending and not self._start_signal_pending
        if not self._start_signal_pending:
            self._yellow_recheck = None
        elif self._yellow_recheck is not None or not was_pending:
            # An oversized reflection may coincide with an obstacle brake.
            # Keep the veto until the brake is complete AND the advisory and
            # current road have independently cleared on fresh exposures.
            # A previously confirmed latch never enters this branch.
            candidates = [lamp for lamp in getattr(signal, 'lamps', ()) if lamp.relevant and lamp.color != 'off']
            if (fresh and self.camera_control and getattr(signal, 'unresolved_amber', False)
                    and len(candidates) == 1 and candidates[0].color == 'yellow'
                    and candidates[0].shape == 'unknown' and not self._outage and not self.controller.link_down
                    and signal.enabled and not signal.turning and signal.state == 'none'
                    and signal.raw_state == 'yellow' and signal.stop is None
                    and signal.observation_age_s == 0. and not self.controller.remote
                    and not self.controller.estop_latched and target.mode != 'estop'
                    and 0. <= _start_speed_kmh(result) < STOPPED_KMH):
                self._yellow_recheck = (result.lane_capture_time, 0)
                self._amber_region = candidates[0].box
            else:
                self._recheck_stationary_yellow(result, target, now, fresh)
        if not moving_target or not self._start_signal_pending:
            return target
        return DriveTarget("hold", None, START_SIGNAL_HOLD)

    def update(self, result, live: bool = True) -> None:
        """提交一帧分析结果。只有播放中送来的新画面才是行驶目标：

        - 与上一次提交是同一帧（暂停时切换图层、改参考比例引起的重绘）：不是新的画面结果，直接忽略，
          看门狗继续从上一帧新画面算起；
        - live=False（播放已暂停：逐帧移动、跳转后停在某一帧）：刹车等待；
        - 视频时间不连续（跳转、后退）：禁止行驶 video_gap_s，正向实时新画面仍可请求急停。
        """
        frame = (result.frame_idx, result.t_s)
        target = target_from_result(result, self.options, self.default_ratio)
        basis = steer_basis(result, self.options, self.default_ratio)
        with self._lock:
            if frame == self._last_frame:
                return
            self._last_frame = frame
            now = self.clock()
            previous, self._last_video_t = self._last_video_t, result.t_s
            video_step = result.t_s - previous if previous is not None else 0.
            if not 0. <= video_step <= self.video_gap:
                self._hold_until = now + self.video_gap
            # 实时相机也会跳帧。仅让当前曝光的急停优先，录像跳转、倒退和暂停仍刹车等待。
            captured = getattr(result, "lane_capture_time", None)
            stop_until = None
            if (live and target.mode == "estop" and (previous is None or 0. < video_step < math.inf)
                    and type(captured) in (int, float) and 0. <= now - captured <= MAX_CAMERA_AGE_S):
                stop_until = captured + MAX_CAMERA_AGE_S
            if now < self._hold_until and stop_until is None:
                target = DriveTarget("hold", None, "视频跳转")
            elif not live:
                target = DriveTarget("hold", None, "播放暂停")
            elif target.mode in MOVING_MODES and (self.camera_control or captured is not None):
                target = self._camera_target(result, target, now)
            speed_kmh = feedback_source = None
            if carla_live_vehicle(self.options) and target.mode in MOVING_MODES:
                status = self._fresh_carla_status(now)
                if not self._camera_status_ready(status) or self._collision_latched:
                    target = DriveTarget('hold', None, '等待本机 CARLA 相机回报')
                elif not status.vision_tl14:
                    target = DriveTarget('hold', None, '仿真转向标尺不匹配，请从启动菜单重新启动 CARLA')
                elif status.speed_kmh >= 16.:
                    target = DriveTarget('hold', None, '仿真限速制动')
                else:
                    deadline = min(target.valid_until, self._lane_frame_at + MAX_LANE_STATUS_AGE_S)
                    target = replace(target, valid_until=deadline)
                    speed_kmh = status.speed_kmh
                    feedback_source = 'carla_telemetry'
            was_approaching = self._approach_signal is not None
            self._approach_signal = None
            self._unverified_rolling_frame = (speed_kmh is not None and recorded_speed_kmh(result) >= STOPPED_KMH
                                              and not getattr(result.road_guidance, 'restart_path_verified', False))
            if target.mode in MOVING_MODES and target.valid_until is not None:
                target = self._camera_speed_target(result, target, speed_kmh, feedback_source)
            target = self._guard_rolling_only(result, target, speed_kmh)
            fresh = live and now >= self._hold_until and (previous is None or video_step > 0.)
            # A new frame ID can refer to another analysis of the same exposure.
            # It can still veto motion but cannot undo a more recent signal stop.
            if self.camera_control or captured is not None:
                if type(captured) in (int, float) and 0. <= now - captured <= MAX_CAMERA_AGE_S:
                    fresh = fresh and captured > self._latest_exposure
                    self._latest_exposure = max(self._latest_exposure, captured)
                else:
                    fresh = False
            target = self._guard_start_signal(result, target, was_approaching, now, fresh)
            self.target = target
            self.steer_basis = basis if target.steer_units is not None else None
            self.frame = (result.frame_idx, result.t_s, result.advisory.state)
            self.controller.set_target(target, now, stop_until=stop_until)
            if self._frame_rows and self._log_writer is not None:
                # 在起步和新鲜度检查之后记录最终目标，避免把视觉建议误当成执行原因。
                self._event("FRAME", detail=self._frame_detail(result), quiet=True)
        self._wake.set()

    def hold(self, reason: str) -> None:
        """立即改为刹车等待（暂停播放、开始拖动进度条）。暂停之后不再有新帧，update 里 live=False 那一支
        走不到，不在这里刹车就要等看门狗。之后的新帧照常按 update 的规则决定目标。"""
        with self._lock:
            target = DriveTarget("hold", None, reason)
            if self._approach_signal is not None:
                self._start_signal_pending = True
                self._approach_signal = None
            if self.target == target:
                return
            self.target = target
            self.steer_basis = None
            self.controller.set_target(target, self.clock())
        self._wake.set()

    def emergency_stop(self) -> None:
        """将实车刹车交给车载服务端，演练模式仍通过本地状态机记录。"""
        if self._server_api_controls_commands():
            try:
                data = self.remote_api.remote("brake")
            except (OSError, RuntimeError, ValueError) as exc:
                with self._lock:
                    self._event("ERR", ok=False, detail=f"服务端刹车 API 失败：{exc}")
                raise RuntimeError(f"服务端刹车 API 失败：{exc}") from exc
            else:
                with self._lock:
                    self.controller.emergency_stop_sent()
                    self.controller.estop_latched = True
                    self._sync_server_snapshot(data.get("state"))
                    self._event("INFO", detail="人工刹车已交由车载服务端处理")
                self._wake.set()
                return
        with self._lock:
            self.controller.emergency_stop(self.clock())
            self._event("INFO", detail="人工急停")
            if self._thread is not None and not self._thread.is_alive() and not self._stop:
                self._thread = threading.Thread(target=self._run, name="vehicle-link", daemon=True)
                self._thread.start()
        self._wake.set()

    def reset_emergency(self) -> None:
        with self._lock:
            if self._collision_latched:
                status = self._fresh_carla_status(self.clock())
                if status is None or status.hits != 0:
                    self.controller.note = self._collision_lock_reason()
                    self._event("WARN", detail=self.controller.note)
                    return
                self._collision_latched = False
                self._collision_hits = 0
            self.controller.reset_emergency()
            self._event("INFO", detail="解除急停锁定")

    def query_status(self) -> None:
        with self._lock:
            self.controller.request_status()
        self._wake.set()

    def configure_throttle(self, values: dict, persist) -> None:
        """Commit just these three values while idle. Never restart or arm the link."""
        with self._lock:
            c = self.controller
            if self.connection not in USABLE or not c.can_adjust_throttle:
                raise RuntimeError('请先关闭自动输出并等待停车挂空挡，或断开连接后再调整最低油门。')
            if (set(values) != {'floor', 'cruise', 'slow'} or any(type(v) is not int for v in values.values())
                    or not c.active_min <= values['floor'] <= protocol.THROTTLE_START
                    or not values['floor'] <= values['cruise'] <= values['slow'] <= protocol.THROTTLE_ACTIVE_MAX):
                raise ValueError('最低油门或巡航、减速油门超出允许范围。')
            # Commit only after the atomic settings write succeeds. Keep the
            # transport, queue, interlocks and watchdog timestamps intact.
            persist({'throttle': dict(values)})
            c.floor = values['floor']
            c.throttle_for = {mode: values[mode] for mode in ('cruise', 'slow')}
            self.options['throttle'].update(values)
            self._event('INFO', detail=f"最低油门 {c.floor}，巡航 {values['cruise']}，减速 {values['slow']}")

    def send_manual(self, text: str) -> None:
        with self._lock:
            command = protocol.raw(text, active_min=self.controller.manual_min)
            minimum = max(self.controller.floor, self.controller.manual_min)
            if command.kind == 'throttle' and command.value < minimum:
                raise ValueError(f'低于当前人工油门下限 {minimum}，没有发送。')
            if self.connection not in USABLE:
                raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}）")
            if command.kind not in ("status", "estop") and self.server_control is False:
                raise RuntimeError(self.server_control_reason or "车载服务端未授予上位机控制权限")
            self.controller.send_manual(command)
        self._wake.set()

    # ------------------------------------------------------------------ 遥控器
    REMOTE_ACTIONS = ("drive", "neutral", "reverse", "start", "faster", "slower", "release", "brake", "unbrake", "tap",
                      "left", "right", "center", "status")
    REMOTE_THROTTLE_STEP = 10        # 数值减小会加大驱动力；254 专用于松油门

    def remote(self, action: str) -> list[str]:
        """遥控器按钮：先接管（暂停自动输出，车辆保持当前状态，不走停车序列），再把这一下对应的指令排进人工队列。

        换挡按协议先回空挡、间隔 gear_interval_s（由状态机保证）；活动油门不低于 throttle.floor（软件保护下限 170），
        转向每次 step_units、不超过 max_units。急停仍走急停按钮。返回排进队列的指令文本。"""
        if action not in self.REMOTE_ACTIONS:
            raise ValueError(f"未知的遥控动作：{action!r}")
        if self._server_api_controls_commands():
            return self._remote_via_server(action)
        with self._lock:
            if self.connection not in USABLE:
                raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}），遥控指令没有发送")
            if action == "status":
                self.query_status()
                return [protocol.STATUS.text]
            if self.server_control is False:
                raise RuntimeError(self.server_control_reason or "车载服务端未授予上位机控制权限")
            c = self.controller
            commands = self._remote_commands(action, c)
            if c.estop_latched:
                for command in commands:
                    if not c._allowed_while_latched(command):
                        raise RuntimeError(f"急停锁定中，不发送 {command.text}：先解除急停")
            now = self.clock()
            if not c.remote or c.engaged or c._parking:
                if c.take_over(now):
                    self._event("INFO", detail="遥控接管：自动输出已暂停（车辆保持当前状态，不停车）")
                else:
                    self._event("INFO", detail="遥控开始")
            for command in commands:
                c.send_manual(command)
        self._wake.set()
        return [command.text for command in commands]

    def _remote_via_server(self, action: str) -> list[str]:
        with self._lock:
            if self.connection not in USABLE:
                raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}），遥控指令没有发送")
            if action not in ("status", "connect_handback"):
                if self.server_control is False:
                    raise RuntimeError(self.server_control_reason or "车载服务端未授予上位机控制权限")
                if self.controller.estop_latched and action in (
                        "drive", "reverse", "start", "faster", "slower", "unbrake"):
                    raise RuntimeError("急停锁定中，请先解除急停")
                self.controller.take_over(self.clock())
                self._wake.set()
        try:
            data = self.remote_api.remote(action)
        except (OSError, RuntimeError, ValueError) as exc:
            with self._lock:
                if isinstance(exc, RemoteRejected):
                    self._sync_server_snapshot(exc.state)
                self._event("ERR", ok=False, detail=f"服务端遥控 API {action} 失败：{exc}")
            raise RuntimeError(str(exc)) from exc
        sent = data.get("sent", [])
        if not isinstance(sent, list) or any(not isinstance(command, str) for command in sent):
            raise RuntimeError("车载服务端遥控接口返回了无效的指令列表")
        with self._lock:
            self._sync_server_snapshot(data.get("state"))
            if self._server_stamp and self._reported_vehicle.get("queued") and action != "connect_handback":
                self._refresh_until = time.monotonic() + 2.5
                if self._refresh_thread is None:
                    self._refresh_thread = threading.Thread(target=self._follow_remote_write,
                                                            name="vehicle-remote-state", daemon=True)
                    self._refresh_thread.start()
            detail = f"服务端遥控 API：{action}"
            if sent:
                detail += f"（已接受 {', '.join(sent)}）"
            self._event("INFO", detail=detail)
        return sent

    def _follow_remote_write(self) -> None:
        """等待已接受的遥控指令写入。只读 HTTP，连点共用一个线程，断线后丢弃迟到的结果。"""
        worker = threading.current_thread()
        delay = .06
        while True:
            time.sleep(delay)
            with self._lock:
                if self._refresh_thread is not worker:
                    return
                if (self._stop or self.controller.engaged or not self._reported_vehicle.get("queued")
                        or time.monotonic() >= self._refresh_until):
                    self._refresh_thread = None
                    return
            try:
                state = self.remote_api.remote_state()
            except (OSError, RuntimeError, ValueError):
                delay = .4
                continue
            with self._lock:
                if self._refresh_thread is worker and not self._stop and not self.controller.engaged:
                    self._sync_server_snapshot(state)
            delay = .12

    def _server_api_controls_commands(self) -> bool:
        explicit_api_host = bool(str(self.options["transport"].get("control_api_host") or "").strip())
        return (self.transport.kind != "dry_run" and self.remote_api.configured
                and (not self._injected_transport or explicit_api_host))

    def _clear_report(self) -> None:
        self._refresh_thread = None
        self.last_reply = ""
        self._last_reply_at = None
        self._reported_vehicle = {}
        self._reported_at = self._pressure_at = -math.inf
        self._server_stamp = 0
        self._human_takeover = False
        self.brake_pressure_raw = None

    def _sync_server_snapshot(self, snapshot, *, reply="") -> None:
        if not isinstance(snapshot, dict):
            return
        stamp = snapshot.get("stamp")
        if type(stamp) is int:
            if stamp < self._server_stamp:
                return
            self._server_stamp = stamp
            if self._carla_status is None:
                self.last_reply = reply
        vehicle = snapshot.get("vehicle")
        if (isinstance(vehicle, dict) and self._carla_status is None
                and not self.options.get("carla_navigation") and not self.options.get("carla_local_lane")):
            gear = vehicle.get("gear")
            motion = vehicle.get("motion")
            queued = snapshot.get("queued")
            self._reported_vehicle = {
                "queued": queued if type(queued) is int and queued >= 0 else 0,
                "gear": gear if gear in ("D", "N", "R") else "?",
                "motion": motion if motion in ("rolling", "stopped", "braked", "estop") else "unknown",
            }
            for key in ("throttle", "brake", "steer", "pending_steer"):
                value = vehicle.get(key)
                lo, hi = (-protocol.STEER_MAX, protocol.STEER_MAX) if key.endswith("steer") else (0, protocol.VALUE_MAX)
                self._reported_vehicle[key] = value if type(value) is int and lo <= value <= hi else None
            self._reported_at = self.clock()
        if "human_takeover" in snapshot:
            self._human_takeover = snapshot["human_takeover"] is True
        if "upper_enabled" in snapshot:
            self.server_upper_enabled = snapshot["upper_enabled"] is True
        control = snapshot.get("control")
        if self._human_takeover:
            self.server_control = False
            self.server_control_reason = "驾驶员人工接管中，请在车载服务端取消人工接管"
        elif self.server_upper_enabled is False:
            self.server_control = False
            self.server_control_reason = "车载服务端未开启上位机控制权限；请在车载服务端勾选“允许上位机控制”"
        elif control == "local":
            self.server_control = False
            self.server_control_reason = "车载服务端正由本机遥控接管；点击“交还上位机”后可恢复"
        elif control == "network":
            self.server_control = True
            self.server_control_reason = ""
        self._stop_if_revoked()

    def _stop_if_revoked(self) -> None:
        c = self.controller
        if self.server_control is False and (c.engaged or c.remote or c._parking or c._manual):
            c.server_control_lost(self.server_control_reason)
            self._event("WARN", ok=False, detail=self.server_control_reason)
            self._wake.set()

    def _read_status_fields(self, reply: str, fields: dict, stamp: int) -> None:
        state = {"stamp": stamp} if stamp else {}
        if fields.get("UPPER") in ("0", "1"):
            state["upper_enabled"] = fields["UPPER"] == "1"
        if fields.get("CTRL") in ("NET", "LOCAL"):
            state["control"] = "network" if fields["CTRL"] == "NET" else "local"
            state["human_takeover"] = fields.get("HUMAN") == "1"
        if re.fullmatch(r"[0-9]{1,10}", fields.get("QUEUED", "")):
            state["queued"] = int(fields["QUEUED"])
        if ("CARLA" not in fields and self.transport.kind != "dry_run"
                and ("T" in fields or "X" in fields or "Y" in fields)):
            vehicle = {"gear": fields.get("G"), "motion": fields.get("MOTION")}
            for code, key in (("T", "steer"), ("PENDING_T", "pending_steer")):
                turn = protocol.parse("AT+T" + fields.get(code, ""))
                vehicle[key] = turn.value if turn and turn.kind == "steer" else None
            for code, key in (("Y", "throttle"), ("X", "brake")):
                if re.fullmatch(r"[0-9]{1,3}", fields.get(code, "")):
                    vehicle[key] = int(fields[code])
            state["vehicle"] = vehicle
        self._sync_server_snapshot(state, reply=reply)

    def _remote_commands(self, action: str, c: VehicleController) -> list:
        if action in ("drive", "reverse", "neutral"):
            want = {"drive": protocol.GEAR_DRIVE, "reverse": protocol.GEAR_REVERSE, "neutral": protocol.GEAR_NEUTRAL}[action]
            gear = c.queued("gear")
            if want is protocol.GEAR_NEUTRAL:
                return [] if gear == "N" else [want]
            if gear == {"drive": "D", "reverse": "R"}[action]:
                return []
            # 协议：切换挡位要先回空挡
            return [want] if gear == "N" else [protocol.GEAR_NEUTRAL, want]
        if action == "start":
            gear = c.queued("gear")
            if gear in ("D", "R"):
                return [protocol.START]
            if gear == "N":
                return [protocol.GEAR_DRIVE, protocol.START]
            return [protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START]
        if action in ("faster", "slower"):
            base = c.queued("throttle")
            base = protocol.THROTTLE_START if base is None or int(base) == c.released else int(base)
            value = base - self.REMOTE_THROTTLE_STEP if action == "faster" else base + self.REMOTE_THROTTLE_STEP
            value = max(c.manual_min, c.floor, min(protocol.THROTTLE_ACTIVE_MAX, value))
            return [] if value == base and c.queued("throttle") is not None else [protocol.throttle(value)]
        if action == "release":
            return [protocol.throttle(c.released)]
        if action == "brake":
            return [protocol.throttle(c.released), protocol.brake(c.hold_brake)]
        if action == "unbrake":
            return [protocol.START]
        if action == "tap":
            return [protocol.TAP_BRAKE]
        if action in ("left", "right"):
            base = c.queued("steer") or 0
            value = base + (c.steer_step if action == "left" else -c.steer_step)
            if base * value < 0:
                value = 0
            value = max(-c.steer_limit, min(c.steer_limit, value))
            return [] if value == base and c.queued("steer") is not None else [protocol.steer(value)]
        if action == "center":
            return [protocol.STEER_CENTER]
        return [protocol.STATUS]

    def snapshot(self) -> dict:
        with self._lock:
            c = self.controller
            age = self.clock() - self._reported_at
            fresh = self.connection in USABLE and age <= max(3., 2 * c.status_interval + self.return_delay)
            if self._reported_vehicle and fresh:
                vehicle = dict(self._reported_vehicle)
            elif self._reported_vehicle:
                vehicle = dict(gear="?", motion="unknown", throttle=None, brake=None, steer=None)
            else:
                vehicle = dict(gear=c.gear, motion=c.motion, throttle=c.throttle, brake=c.brake, steer=c.steer)
            # A remote API action can bypass c entirely. Use one simulator reply
            # for all display fields and never feed it back to the command FSM.
            sim = self.options.get('carla_local_lane') or self.options.get('carla_navigation')
            if sim:
                status = self._fresh_carla_status()
                fresh = status is not None
                vehicle = dict(gear="?", motion="unknown", throttle=None, brake=None, steer=None)
                if status:
                    age = self.clock() - self._last_reply_at
                    motion = ("braked" if status.brake else "unknown" if status.speed_kmh is None
                              else "rolling" if status.speed_kmh >= .1 else "stopped")
                    vehicle.update(gear=status.gear, throttle=status.throttle, brake=status.brake,
                                   steer=status.protocol_steer, motion=motion)
            reported = bool(self._reported_vehicle) or bool(sim and self._carla_status)
            queued = vehicle.pop("queued", len(c._manual))
            return {
                "connection": self.connection, "connection_text": CONNECTION_TEXT[self.connection],
                "error": self.error, "transport": self.transport.describe(),
                "dry_run": self.transport.kind == "dry_run", "usable": self.connection in USABLE,
                "reply_age_s": (None if self._last_reply_at is None
                                else max(0., self.clock() - self._last_reply_at)),
                'lane_status_age_s': (self.clock() - self._lane_frame_at
                                      if math.isfinite(self._lane_frame_at) else None),
                "collision_latched": self._collision_latched, "collision_hits": self._collision_hits,
                "carla_navigation": self.options.get("carla_navigation", False),
                "carla_local_lane": self.options.get('carla_local_lane', False),
                "carla_live_vision": self.options.get("carla_live_vision", False),
                "server_control": self.server_control,
                "server_upper_enabled": self.server_upper_enabled,
                "server_control_reason": self.server_control_reason,
                "can_control": self.connection in USABLE and self.server_control is not False,
                "can_remote": (self.connection in USABLE and
                               (self.transport.kind == "dry_run" or self.remote_api.configured)
                               and self.server_control is not False),
                "can_adjust_throttle": self.connection in USABLE and c.can_adjust_throttle,
                "engaged": c.engaged, "busy": c.busy, "estop_latched": c.estop_latched, "remote": c.remote,
                "queued": queued,
                "estop_pending": c.estop_pending,
                "brake_pressure_raw": self.brake_pressure_raw,
                "brake_pressure_age_s": self.clock() - self._pressure_at,
                **vehicle,
                "reported_age_s": age if reported and math.isfinite(age) else None,
                "report_stale": reported and not fresh,
                "human_takeover": self._human_takeover,
                "sent_steer": c.steer,
                "note": self._collision_lock_reason() if self._collision_latched else c.note,
                "mode": self.target.mode, "mode_text": MODE_TEXT[self.target.mode],
                "reason": self.target.reason, "steer_target": self.target.steer_units,
                "steer_goal": c.steer_goal, "steer_limit": c.steer_limit,
                "steer_wheel_deg": None if self.steer_basis is None else self.steer_basis[0],
                "steer_ratio": None if self.steer_basis is None else self.steer_basis[1],
                "steer_missing": c.engaged and c.steer_missing,
                "sent": self.sent_count, "failed": self.failed_count, "last_reply": self.last_reply,
                "events": list(self.events), "event_total": self.event_total,
                "log_path": str(self.log_path) if self.log_path else ""}

    def wait_idle(self, timeout_s: float) -> bool:
        """等待停车、急停和人工指令发完。链路不通时不再等，除非还有没送达的人工急停：它仍在重试。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if not self.controller.busy or (self.connection not in USABLE and not self.controller.estop_pending):
                    return True
            time.sleep(.02)
        return False

    def close(self, timeout_s: float = 4.) -> None:
        """停车、挂空挡后断开。从未开启过自动输出时不发送任何行驶指令。"""
        thread = self._thread
        if thread is None:
            return
        with self._lock:
            should_park = self.controller.in_control or self.controller.remote or self.controller.motion == "rolling"
        if should_park and self._server_api_controls_commands():
            try:
                self._remote_via_server("park")
            except RuntimeError as exc:
                with self._lock:
                    self._event("ERR", ok=False, detail=f"关闭时服务端停车 API 失败：{exc}")
            with self._lock:
                self.controller.engaged = self.controller.remote = self.controller._parking = False
                self.controller._drop_manual()
                self.controller._pending = None
                self.controller.note = "客户端已断开，停车由车载服务端执行"
                self._stop = True
            self._wake.set()
            if thread.is_alive():
                thread.join(timeout=2.)
            with self._lock:
                self._thread = None
                self.transport.close()
                self._event("INFO", detail="断开")
                if self._log_file is not None:
                    self._log_file.close()
                    self._log_file = self._log_writer = None
                self.connection = "idle"
            atexit.unregister(self.close)
            return
        with self._lock:
            if self.controller.engaged or self.controller.motion == "rolling":
                self._event("INFO", detail="断开前停车并挂空挡")
            self.controller.disengage(self.clock())
        self._wake.set()
        if thread.is_alive():
            self.wait_idle(timeout_s)
        self._stop = True
        self._wake.set()
        thread.join(timeout=2.)
        with self._lock:
            self._thread = None
            self.transport.close()
            self._event("INFO", detail="断开")
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = self._log_writer = None
            self.connection = "idle"
        atexit.unregister(self.close)

    # ------------------------------------------------------------------ 收发线程
    def _run(self) -> None:
        try:
            self._serve()
        except Exception as exc:        # noqa: BLE001  意料之外的错误也不能让线程无声无息地结束
            self._abort(exc)

    def _abort(self, exc: Exception) -> None:
        """收发线程无法继续：此后不会再有指令发出（包括急停），必须让界面显示出来。
        本软件发出的行驶指令可能还在起作用时，直接经链路发一次 AT+B1。"""
        detail = f"收发线程出错，已停止：{type(exc).__name__}: {exc}"
        with self._lock:
            stop = self.controller.in_control
        result = None
        if stop:
            try:
                result = self.transport.send(protocol.EMERGENCY_STOP)
            except Exception as failure:        # noqa: BLE001
                result = SendResult(False, error=f"{type(failure).__name__}: {failure}")
        with self._lock:
            if result is not None and result.ok:
                self.controller.emergency_stop_sent()
            self.controller.link_lost()
            self._clear_report()
            if self.controller.estop_pending:
                # 这个线程不会再重试；再按一次急停或重新连接会启动新的线程，先发这条 AT+B1。
                self.controller.note = "收发线程已停止：人工急停尚未送达，再按急停或重新连接后发送 AT+B1"
            self.connection, self.error, self._outage = "lost", detail, True
            self._event("ERR", ok=False, detail=detail)
            if result is not None:
                self.sent_count += result.ok
                self.failed_count += not result.ok
                self._event("TX" if result.ok else "ERR", protocol.EMERGENCY_STOP, result.ok,
                            "收发线程出错后发出的急刹" if result.ok else f"收发线程出错后急刹没有发出：{result.error}")

    def _serve(self) -> None:
        while not self._stop:
            now = self.clock()
            with self._lock:
                if (self._rolling_only and self.controller.engaged and self.controller.motion != 'rolling'
                        and self.target.mode in MOVING_MODES):
                    self.hold('起步等待本帧路面确认')
                command = self.controller.poll(now)
                # 指令优先：读取回传在中继上是一次 HTTP 请求，不能排在待发的指令（可能是急停）前面。
                reply_due = command is None and self._reply_due is not None and now >= self._reply_due
                if reply_due:
                    self._reply_due = None
            if command is None:
                if reply_due:
                    self._read_reply()
                else:
                    self._wake.wait(.02)
                    self._wake.clear()
                continue
            result = self.transport.send(command)
            now = self.clock()
            with self._lock:
                routine = command is protocol.STATUS_POLL
                if result.ok:
                    self.controller.sent(now)
                    self.sent_count += 1
                    if command.kind == "status":
                        if self._reply_due is None:     # 上一次查询的回传还没读：不把读取时刻往后推
                            self._reply_due = now + self.return_delay
                        self._reply_visible = self._reply_visible or not routine
                    elif command.kind == "estop":
                        self._estop_at = now
                    restored = self._delivered()
                    self._event("TX", command, True, result.reply, quiet=routine and not restored)
                    if result.reply:
                        # yunweb 中继把车辆尚未取走的回传带在这条指令的答复里：稍后的 atreturn 会是空的。
                        visible, self._reply_visible, self._reply_due = self._reply_visible, False, None
                        self._consume_reply(result.reply, visible, query_completed=command.kind == "status")
                else:
                    self.controller.failed(now)
                    self.failed_count += 1
                    was_checking = self.connection == "checking"
                    state = self.connection
                    if was_checking or result.fatal or self.controller.failures >= MAX_FAILURES:
                        state = ("no_vehicle" if "未连接" in result.error else
                                 "unreachable" if was_checking or result.fatal or state == "no_vehicle" else
                                 "lost" if state in USABLE else state)
                        self._outage = True
                        self.controller.link_lost()
                        self._clear_report()
                    # 链路已经不通、原因也没变时，定时查询的失败只写进文件，不在窗口里一秒一条地刷。
                    quiet = routine and state == self.connection and result.error == self.error
                    self.connection, self.error = state, result.error
                    self._event("ERR", command, False, result.error, quiet=quiet)

    def _delivered(self) -> bool:
        """一条指令发出成功之后，链路是否由不可用恢复为可用。

        UDP 的“发出成功”不说明有人接收；车辆不再应答时，TCP 和中继的“发出成功”也不说明它在听。
        这两种情况留给状态查询之后的回传检查（_read_reply）去判断。"""
        if self.connection in USABLE:
            self.error = ""
            return False
        if self.transport.kind != "dry_run":
            return False
        state = "dry_run"
        self.connection, self.error, self._outage = state, "", False
        self._restored()
        return True

    def _restored(self) -> None:
        """链路由不通恢复为可用：中断时车辆正按本软件的指令行驶的，先让它停下。"""
        if self.controller.link_restored():
            self._event("INFO", detail="链路恢复：中断时车辆正按本软件的指令行驶，先停车并挂空挡")
            self._wake.set()

    def _read_reply(self) -> None:
        """状态查询发出 return_delay_s 之后：读取回传，并据此判断对端是否还在接收。"""
        reply = self.transport.read_reply()
        with self._lock:
            visible, self._reply_visible = self._reply_visible, False
            if getattr(self.transport, "rejected", False):
                # UDP：状态查询被对端拒收。指令没有人接收，不能显示为已连接。
                self.transport.rejected = False
                self._down("unreachable", UDP_REJECTED)
            else:
                self._consume_reply(reply, visible, query_completed=True)

    def _consume_reply(self, reply: str, visible: bool, query_completed: bool = False) -> None:
        """解析随发送或延迟读取返回的同一套状态/拒绝回复。"""
        lines = [line.strip() for line in reply.splitlines() if line.strip()]
        # 按接收顺序处理，防止交还前的拒绝覆盖同批更新的控制权回报。
        answered = False
        for line in lines:
            if line.startswith("STA "):
                answered = True
                self._answered(line, visible)
            elif line.startswith("ERR "):
                self._rejected_reply(line, visible)
            elif re.fullmatch(r"[0-9]{1,10}(?:BrakPressure|BrakePressure|SteeringWheel)", line):
                # 原始读数没有经过标定，只供诊断。链路确认仍使用 STA。
                if line.endswith("Pressure"):
                    self.brake_pressure_raw = line.split("B", 1)[0]
                    self._pressure_at = self.clock()
                self._event("VEH", detail=line, quiet=True)
        if answered or not query_completed:
            return
        if self._answers:
            self._unanswered += 1
            # CARLA polls at 5 Hz. A brief simulator stall can span several
            # queries. Retain the independent video and server watchdogs.
            if (carla_live_vehicle(self.options) and self.connection == "online"
                    and self._carla_status is not None and self._last_reply_at is not None
                    and 0 <= self.clock() - self._last_reply_at < CARLA_REPLY_GRACE_S):
                return
            if self._unanswered >= MAX_FAILURES or (self._silent and self.connection == "checking"):
                self._silent = True
                self._down("lost", NO_ANSWER)
        elif self.connection == "checking":
            self._down("unreachable", self.error or NO_STATUS_RESPONSE)

    def _rejected_reply(self, reply: str, visible: bool) -> None:
        parts = reply.split(maxsplit=2)
        reason = parts[-1]
        if "权限" in reason or "本机遥控中" in reason:
            match = re.search(r" STAMP=([0-9]{1,20})$", reason)
            if match:
                stamp = int(match[1])
                if stamp < self._server_stamp:
                    self._event("RX", detail=reply, quiet=True)
                    return
                self._server_stamp = stamp
                reason = reason[:match.start()]
            self.server_control = False
            self.server_control_reason = reason
            if "权限" in reason:
                self.server_upper_enabled = False
        self.error = f"车载服务端拒绝指令：{reason}"
        self._stop_if_revoked()
        # 控制权仍在上位机时，明确的操车拒绝也会使已发指令推算的状态失效。
        # 状态查询的失败沿用应答计数，人工接管或急停后不插入停车序列。
        rejected = protocol.parse(parts[1]) if len(parts) == 3 else None
        if self.controller.engaged and rejected is not None and rejected.kind != "status":
            self.controller.disengage(self.clock(), command_rejected=True)
            self._wake.set()
            visible = True
        self._event("ERR", ok=False, detail=reply, quiet=not visible)

    def _answered(self, reply: str, visible: bool) -> None:
        if not reply.startswith("STA "):
            return
        fields = dict(part.split("=", 1) for part in reply.split()[1:] if "=" in part)
        raw_stamp = fields.get("STAMP", "")
        stamp = int(raw_stamp) if re.fullmatch(r"[0-9]{1,20}", raw_stamp) else 0
        # 同批下位机简报和过时的服务端状态保留在日志中，避免覆盖较新的回报。
        if stamp < self._server_stamp and "CARLA" not in fields:
            self._unanswered = 0
            self._event("RX", detail=reply, quiet=True)
            return
        connecting = self.connection == "checking"
        first = not self._answers
        self.last_reply = reply
        self._last_reply_at = self.clock()
        self._carla_status = parse_carla_status(reply)
        if carla_live_vehicle(self.options):
            status = self._carla_status
            # The camera clock also drives read-only telemetry. A missing
            # steering calibration prevents motion, not a speed reading.
            ready = self._camera_status_ready(status)
            if ready and (self._lane_frame is None or status.frame > self._lane_frame):
                self._lane_frame = status.frame
                self._lane_frame_at = self._last_reply_at
            elif not ready or status.frame != self._lane_frame:
                self._lane_frame_at = -math.inf
            if self.controller.engaged and self.target.mode in MOVING_MODES:
                if not ready or not math.isfinite(self._lane_frame_at):
                    self.hold('仿真回报失效')
                elif not status.vision_tl14:
                    self.hold('仿真转向标尺不匹配')
                elif self._rolling_only and status.speed_kmh < STOPPED_KMH:
                    self.hold('起步等待本帧路面确认')
                elif self._restart_needs_road(status.speed_kmh):
                    self.hold('停车后等待本帧近处路面确认')
                else:
                    self._guard_approach_feedback(status.speed_kmh)
        self._answers, self._unanswered = True, 0
        changed = self._alive("dry_run" if self.transport.kind == "dry_run" else "online")
        self._handle_carla_status(self._carla_status)
        self._read_status_fields(reply, fields, stamp)
        # 仅显式连接后的首次回复可申请交还，不能让定时查询撤销本机接管。
        if (connecting and fields.get("CTRL") == "LOCAL" and fields.get("UPPER") == "1"
                and fields.get("HUMAN") == "0" and fields.get("QUEUED") == "0"
                and fields.get("MOTION") in ("stopped", "braked") and fields.get("SER") == "OK"
                and not self.controller.in_control and not self.controller.busy
                and self._server_api_controls_commands()):
            try:
                self._remote_via_server("connect_handback")
            except RuntimeError as exc:
                self.server_control_reason = f"连接成功，交还上位机失败：{exc}"
        if self.server_control is True:
            self.error = ""
        # 定时状态查询只写入文件；拒绝原因始终显示在窗口，避免把“在线”误认为“可控”。
        self._event("RX", detail=reply, quiet=not (visible or first or changed))

    def _camera_status_ready(self, status: CarlaStatus | None) -> bool:
        # Every camera profile, including the legacy route launch option,
        # must identify itself as vision-ready with the same camera-only handshake.
        return bool(status and status.local_lane_ready and status.vision_tl14)

    def _fresh_carla_status(self, now: float | None = None) -> CarlaStatus | None:
        status = self._carla_status
        replied_at = self._last_reply_at
        if status is None or replied_at is None or self.connection not in USABLE:
            return None
        limit = MAX_REPLY_AGE_S
        if carla_live_vehicle(self.options) and self._camera_status_ready(status):
            replied_at = min(replied_at, self._lane_frame_at)
            limit = MAX_LANE_STATUS_AGE_S
        age = (self.clock() if now is None else now) - replied_at
        return status if 0. <= age <= limit else None

    def _collision_lock_reason(self) -> str:
        status = self._fresh_carla_status()
        if status is not None and status.hits == 0:
            return "碰撞锁止：已确认 CARLA 的 HIT=0，请人工解除急停"
        if status is not None and status.hits is not None and status.hits > 0:
            return f"碰撞锁止：累计 {status.hits} 次；重启 CARLA 并确认 HIT=0 后再解除急停"
        return "碰撞锁止：等待 CARLA 新鲜 HIT=0 回报后再解除急停"

    def _handle_carla_status(self, status: CarlaStatus | None) -> None:
        if status is None or status.hits is None:
            return
        self._collision_hits = status.hits
        if status.hits <= 0:
            return

        self._collision_latched = True
        if not self.controller.estop_latched:
            self.controller.emergency_stop(self.clock())
            self._event("WARN", detail=self._collision_lock_reason())
            self._wake.set()

    def _alive(self, state: str) -> bool:
        """有效状态回包证明对端在线；返回链路状态是否因此改变。"""
        before, alive_before, self._alive_at = self.connection, self._alive_at, self.clock()
        if before == state:
            return False
        recovered, self._outage = self._outage, False
        self.connection, self.error, self._silent = state, "", False
        if recovered:
            self._event("INFO", detail=f"链路恢复：{CONNECTION_TEXT[state]}")
            self._restored()
            # 中断期间发出的急刹是否到达无从知道；人工急停还锁定着就再发一次。
            if self._estop_at is not None and self._estop_at >= alive_before and self.controller.reassert_emergency_stop():
                self._event("INFO", detail="人工急停仍锁定：链路中断期间发出的 AT+B1 是否到达未知，重发")
                self._wake.set()
        return True

    def _down(self, state: str, reason: str) -> None:
        """状态查询表明对端没有在接收。重复的同一结论只写进文件。"""
        changed = self.connection != state or self.error != reason
        self.connection, self.error, self._outage = state, reason, True
        self._clear_report()
        self.controller.link_lost()
        self._event("ERR", ok=False, detail=reason, quiet=not changed)

    # ------------------------------------------------------------------ 记录
    def _frame_detail(self, result) -> str:
        """仅在 FRAME 的原有 detail 列写入诊断字段，保留其他行和 CSV 表头。"""
        def text(obj, key):
            value = getattr(obj, key, "")
            return value if isinstance(value, str) else ""

        def number(obj, key):
            value = getattr(obj, key, None)
            return round(float(value), 3) if isinstance(value, (float, int)) and math.isfinite(value) else None

        signal = getattr(result, "signal", None)
        stop = getattr(signal, "stop", None)
        index = getattr(result.advisory, "blocker_index", None)
        boxes = getattr(result, "obstacles", ())
        blocker = boxes[index] if isinstance(index, int) and 0 <= index < len(boxes) else None
        guidance = getattr(result, "road_guidance", None)
        turn = getattr(result, "steering_wheel_turn", None)
        return json.dumps({
            "advisory_reason": text(result.advisory, "reason"),
            "target_reason": text(self.target, "reason"),
            "signal_state": text(signal, "state"),
            "signal_raw_state": text(signal, "raw_state"),
            "speed_mps": number(getattr(result, "prediction", None), "raw_speed_mps"),
            "stop_kind": text(stop, "kind"),
            "stop_distance_m": number(stop, "distance_m"),
            "stop_measured": bool(getattr(signal, "stop_measured", False)),
            "stop_approach": bool(getattr(stop, "approach", False)),
            "blocker_forward_m": number(blocker, "distance_forward_m"),
            "blocker_lateral_m": number(blocker, "distance_lateral_m"),
            "blocker_in_corridor": bool(getattr(blocker, "in_corridor", False)),
            "near_pavement_fraction": number(guidance, "near_pavement_fraction"),
            "restart_path_verified": bool(getattr(guidance, "restart_path_verified", False)),
            "start_signal_pending": self._start_signal_pending,
            "unresolved_amber": bool(getattr(signal, "unresolved_amber", False)),
            "amber_clear_frames": self._yellow_recheck[1] if self._yellow_recheck else None,
            "light_distance_m": number(signal, "light_distance_m"),
            "signal_candidates": [
                [text(lamp, "color"), text(lamp, "shape"), number(lamp, "score"), number(lamp, "size_px")]
                for lamp in getattr(signal, "lamps", ()) if lamp.relevant and lamp.color != "off"],
            "guidance_source": text(guidance, "source"),
            "guidance_reason": text(guidance, "reason"),
            "guidance_speed_mps": number(guidance, "speed_mps"),
            "target_x_m": number(guidance, "target_x_m"),
            "target_y_m": number(guidance, "target_y_m"),
            "steer_direction": text(turn, "direction"),
            "steer_note": text(turn, "note"),
        }, ensure_ascii=False, separators=(",", ":"))

    def _precision_values(self, units) -> list:
        """PRECISION_COLUMNS 的取值；没有的一律为空。"""
        c = self.controller
        basis = self.steer_basis
        exact = units if units is not None and math.isfinite(units) else None
        limited = None if exact is None else max(-c.steer_limit, min(c.steer_limit, exact))
        goal, sent = c.steer_goal, c.steer
        def number(value, digits):
            return "" if value is None else f"{value:.{digits}f}"
        return [number(None if basis is None else basis[0], 2), number(None if basis is None else basis[1], 2),
                number(exact, 4), number(limited, 4), "" if goal is None else str(goal),
                "" if sent is None else str(sent),
                number(None if limited is None or goal is None else limited - goal, 4),
                number(None if limited is None or sent is None else limited - sent, 4)]

    def _open_log(self) -> None:
        if self._log_dir is None or not self.options.get("log", {}).get("enabled", True):
            return
        if self._log_file is not None:      # 收发线程出错后重新连接：接着写同一个文件
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self._log_dir / f"vehicle_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
            self._log_file = self.log_path.open("w", encoding="utf-8-sig", newline="", buffering=1)
            self._log_writer = csv.writer(self._log_file)
            self._log_writer.writerow(LOG_COLUMNS + (PRECISION_COLUMNS if self._precision_columns else ()))
        except OSError as exc:
            self._drop_log(f"无法创建指令记录文件，本次连接不写入文件：{exc}")
            self.log_path = None

    def _drop_log(self, reason: str) -> None:
        """记录写不进去（磁盘已满、文件被占用、目录不可写）不能影响指令收发：停止写文件，窗口里的记录照常。"""
        stream, self._log_file, self._log_writer = self._log_file, None, None
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        self.events.append((datetime.now().strftime("%H:%M:%S.%f")[:-3], "ERR", "", "", reason))
        self.event_total += 1

    def _event(self, kind: str, command=None, ok=True, detail: str = "", quiet: bool = False) -> None:
        """quiet：只写进记录文件，不进窗口和命令行的记录（定时查询和它没有变化的结果）。"""
        wall = datetime.now()
        detail = " ".join(str(detail).split())
        text, label = (command.text, command.label) if command is not None else ("", "")
        if not quiet:
            self.events.append((wall.strftime("%H:%M:%S.%f")[:-3], kind, text, label, detail))
            self.event_total += 1
        if self._log_writer is not None:
            frame_idx, video_t, advisory = self.frame
            units = self.target.steer_units
            row = [
                wall.isoformat(timespec="milliseconds"), f"{self.clock() - self._t0:.3f}", kind, text, label,
                int(bool(ok)), detail, "" if frame_idx is None else frame_idx,
                "" if video_t is None else f"{video_t:.3f}", advisory, self.target.mode,
                "" if units is None else f"{units:.2f}", self.controller.note]
            if self._precision_columns:
                row += self._precision_values(units)
            try:
                self._log_writer.writerow(row)
            except (OSError, ValueError) as exc:
                self._drop_log(f"指令记录写入失败，已停止写入文件：{exc}")
