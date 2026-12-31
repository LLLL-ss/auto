"""车载服务端的核心：收指令 → 检查 → 排队（换挡间隔、指令间隔）→ 串口；车辆状态、控制权、看门狗、日志。

控制权：
  network  上位机（行车画面分析软件）经 UDP / TCP 发来的指令照常执行（默认）；
  local    网页人工接管、操车或关闭授权。上位机的行驶指令一律拒绝（回 ERR），AT+STA 照常应答、
           刹车 AT+B1 谁发都执行。点“交还上位机”才恢复。接管时还没发出的上位机指令作废，车辆保持当前状态。

看门狗：车辆挂着挡在走（起步后 / 给着油门）时，控制方超过 safety.watchdog_s 没有任何动静
（上位机没有指令也没有 AT+STA；本机遥控时网页停止刷新，例如浏览器被关掉）——松油门、刹车、回正、挂空挡。
"""
from __future__ import annotations

import csv
import logging
import math
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from . import rules
from .rules import Cmd
from .serial_link import SerialLink, sim_opener

log = logging.getLogger(__name__)

CONTROL_TEXT = {"network": "上位机", "local": "本机遥控"}
MOTION_TEXT = {"unknown": "未知", "stopped": "停止驱动", "braked": "刹车", "rolling": "行驶", "estop": "刹车"}
THROTTLE_STEP = 10
STEER_STEP = 2
UPPER_HTTP = "上位机HTTP"
CARLA_REPLY_MAX_AGE_S = 2.5


class VehicleServer:
    def __init__(self, cfg: dict, serial: SerialLink | None = None, clock=time.monotonic, *, carla: bool = False):
        self.cfg = cfg
        self.clock = clock
        s, r, safety = cfg["serial"], cfg["rules"], cfg["safety"]
        self.enforce = bool(r["enforce"])
        self.throttle_min = max(int(r["throttle_min"]), rules.THROTTLE_ACTIVE_MIN)
        # CARLA 使用独立的仿真范围，不继承实时画面的行驶下限。
        self.carla = carla is True and serial is not None and s.get("simulate") is True
        if self.carla and cfg["network"]["host"] == "127.0.0.1" and cfg["network"]["tcp_port"] == 28002:
            self.throttle_min = rules.CARLA_THROTTLE_ACTIVE_MIN
        self.drive_throttle_min = self.throttle_min
        if not carla:
            limit = max(rules.LIVE_THROTTLE_MIN, int(r.get('drive_throttle_min', rules.THROTTLE_ACTIVE_MIN)))
            if self.throttle_min > rules.THROTTLE_ACTIVE_MIN:
                limit = max(limit, self.throttle_min)
            self.drive_throttle_min = limit
        self.steer_warn = int(r["steer_warn"])
        self.gear_interval = max(float(r["gear_interval_s"]), rules.GEAR_INTERVAL_S)
        self.min_interval = float(s["min_interval_s"])
        self.watchdog_s = float(safety["watchdog_s"])
        self.simulated = bool(s.get("simulate"))
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._last_stamp = 0
        self.serial = serial or SerialLink(s["port"], s["baud"], s["line_ending"], s["reconnect_s"],
                                           opener=sim_opener if self.simulated else None)
        self.serial.on_line = self._serial_line
        self.serial.on_state = self._serial_state
        self.serial.simulated = self.simulated
        # 车辆状态（按已发出的指令推算，不是实测）
        self.gear, self.motion = "?", "unknown"
        self.throttle = self.brake = self.steer = None
        self.upper_enabled = bool(cfg["network"].get("allow_upper_machine", False))
        self.control = "network" if self.upper_enabled else "local"
        self.human_takeover = False
        self.note = "启动中"
        self.queue: deque = deque()          # [(Cmd, 来源)]
        self._estop = None                   # 待发的急停（来源）
        self.inflight = None                 # 已从队列取出、正在写串口的指令
        self._projected_gear = "?"           # 排队中的换挡生效后的挡位（检查“先回空挡”用）
        self._t_write = self._t_gear = -math.inf
        # Keep network readers available for brakes during slow status I/O.
        # Preserve FIFO order for the client's conservative speed timestamps.
        self._queries = deque(maxlen=4)
        self._query_ready = threading.Condition(self._lock)
        self.peer = None                     # 最近一个上位机（转发下位机回传用）：(描述, 回复函数)
        self.peer_seen = -math.inf           # 上位机最近一次有动静（任何指令或 AT+STA）
        self.web_seen = -math.inf            # 本机网页最近一次刷新
        self.last_vehicle_reply = ""
        self.last_vehicle_reply_t = -math.inf
        self.raw_feedback = {}
        self.recent_commands: deque = deque(maxlen=40)
        self.last_rejection = None
        self.watchdog_fired = False
        self.counters = {"rx": 0, "tx": 0, "rejected": 0, "serial_errors": 0}
        self.events: deque = deque(maxlen=400)
        self.event_seq = 0
        self._stop = False
        self.maintenance = False
        self.exit_parked = False
        self._threads: list[threading.Thread] = []
        self._log_file = self._log = None
        self._open_log()

    # ================================================================ 日志 / 事件
    def _open_log(self) -> None:
        try:
            folder = Path(self.cfg["log"]["dir"])
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"vserver_{datetime.now():%Y%m%d_%H%M%S}.csv"
            try:
                self._log_file = open(path, "x", newline="", encoding="utf-8-sig")
            except FileExistsError:
                # 快速重启或试运行回滚可能发生在同一秒，保留原诊断日志。
                path = folder / f"vserver_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
                self._log_file = open(path, "x", newline="", encoding="utf-8-sig")
            self._log = csv.writer(self._log_file)
            self._log.writerow(["time", "kind", "source", "command", "detail", "gear", "throttle", "brake", "steer",
                                "control", "motion", "projected_gear", "queue_depth", "inflight", "serial_connected"])
            self.log_path = str(path)
        except OSError as exc:
            self.log_path = f"（日志无法写入：{exc}）"

    def event(self, kind: str, source: str = "", command: str = "", detail: str = "") -> None:
        """kind：RX 收到 / TX 已发到串口 / REJ 拒绝 / VEH 车辆回传 / WARN / INFO。"""
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        with self._lock:
            self.event_seq += 1
            entry = {"id": self.event_seq, "t": stamp, "kind": kind, "source": source,
                     "command": command, "detail": detail}
            self.events.append(entry)
            # 保留操作记录，避免周期性状态查询和传感器回传挤掉起步指令。
            if kind == "REJ":
                self.last_rejection = entry
            if kind in ("REJ", "WARN") or (kind in ("RX", "TX") and command != "AT+STA"):
                self.recent_commands.append(entry)
            if self._log is not None:
                try:
                    self._log.writerow([datetime.now().isoformat(timespec="milliseconds"), kind, source, command, detail,
                                        self.gear, self.throttle, self.brake, self.steer, self.control, self.motion,
                                        self._projected_gear, len(self.queue), self.inflight.text if self.inflight else "",
                                        self.serial.connected])
                    self._log_file.flush()
                except (OSError, ValueError):
                    pass

    # ================================================================ 启动 / 停止
    def start(self) -> None:
        self.serial.start()
        t = threading.Thread(target=self._sender, name="sender", daemon=True)
        w = threading.Thread(target=self._watchdog, name="watchdog", daemon=True)
        reader = threading.Thread(target=self._status_worker, name="vehicle-feedback", daemon=True)
        self._threads += [t, w, reader]
        reader.start()
        t.start()
        w.start()
        self.event("INFO", "本机", "", f"启动：串口 {self.serial.port} @ {self.serial.baud}"
                   + ("（模拟车辆）" if self.simulated else ""))
        # 启动停车放到串口连上之后（_serial_state）：串口还没打开时排进去的指令会因“串口未连接”被作废。

    def shutdown(self, park: bool = True) -> None:
        """退出：先停车（松油门、刹车、回正、挂空挡），最多等 3 秒发完，再关串口。"""
        if self._stop:
            return
        if park and self.cfg["safety"]["park_on_exit"]:
            errors = self.counters["serial_errors"]
            self.park("服务端退出", source="本机")
            deadline = time.monotonic() + 3.
            while time.monotonic() < deadline:
                with self._lock:
                    if not self.queue and self._estop is None and self.inflight is None:
                        self.exit_parked = (self.counters["serial_errors"] == errors and self.parked_for_update())
                        break
                time.sleep(.02)
        with self._lock:
            self._stop = True
            self._queries.clear()
            self._query_ready.notify_all()
            self._wake.notify_all()
        for t in self._threads:
            t.join(timeout=2.)
        self.serial.close()
        self.event("INFO", "本机", "", "已退出")
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = self._log = None

    # ================================================================ 收指令
    def handle_line(self, line: str, source: str, reply=None, *, defer_status=False) -> None:
        """上位机经网络发来的一行。reply(text)：给对方回一行（ERR、状态）。"""
        now = self.clock()
        with self._lock:
            self.counters["rx"] += 1
            self.peer_seen = now
            if reply is not None:
                self.peer = (source, reply)
        try:
            cmd = rules.parse(line)
        except ValueError as exc:
            self._reject(source, line.strip()[:40], str(exc), reply)
            return
        if cmd.kind == "status":
            self.event("RX", source, cmd.text, "状态查询")
            if defer_status:
                with self._query_ready:
                    if not self._stop and len(self._queries) < self._queries.maxlen:
                        self._queries.append((now, source, reply))
                        self._query_ready.notify()
                    else:
                        self.event("WARN", source, cmd.text, "状态查询队列已满或已停止，未回传")
            else:
                self._answer_status(source, reply)
            return
        if cmd.kind == "estop":
            self.event("RX", source, cmd.text, "刹车：立即执行")
            self.emergency_stop(source)
            return
        with self._lock:
            reason = self._upper_denial()
            if reason:
                self._reject(source, cmd.text, reason, reply, stamped=True)
                return
            priority = (cmd.kind == "tap" or
                        (cmd.kind == "brake" and cmd.value is not None and cmd.value > 0))
            self.submit(cmd, source, reply, network=True, priority=priority)

    def parked_for_update(self) -> bool:
        """Only a completed parking sequence. This is not a speed measurement."""
        with self._lock:
            return (self.serial.connected and self.gear == "N" and self.motion in ("estop", "braked")
                    and self.steer == 0 and self.throttle in (None, rules.VALUE_MAX)
                    and not self.moving() and not self._queue_depth())

    def _upper_denial(self) -> str:
        if self.maintenance:
            return "服务端更新中，暂不接受操车指令"
        if not self.upper_enabled:
            return "车载服务端未开启上位机控制权限（请在网页勾选“允许上位机控制”）"
        if self.control == "local" or self.human_takeover:
            return "本机遥控中：上位机的行驶指令不执行（在车载服务端网页点“交还上位机”恢复）"
        return ""

    def submit(self, cmd: Cmd, source: str, reply=None, *, network: bool = False, priority: bool = False,
               allow_neutral_start: bool = False) -> str:
        """检查并排队。接受返回 ""，拒绝返回原因。"""
        with self._lock:
            problem = self._check(cmd, network=network, allow_neutral_start=allow_neutral_start)
            if problem and self.enforce:
                self._reject(source, cmd.text, problem, reply)
                return problem
            if problem:
                self.event("WARN", source, cmd.text, f"{problem}（rules.enforce 关闭：照发）")
            elif cmd.kind == "steer" and abs(cmd.value) > self.steer_warn:
                self.event("WARN", source, cmd.text, f"转向超过 {self.steer_warn}（协议建议通常不超过 15）")
            dropped = 0
            if priority:
                preserved = []
                if cmd.kind == "brake":
                    preserved = [(queued, queued_source) for queued, queued_source in reversed(self.queue)
                                 if queued.kind == "throttle" and queued.value == rules.VALUE_MAX
                                 and queued_source == source][:1]
                    preserved.reverse()
                dropped = len(self.queue) - len(preserved)
                self.queue = deque(preserved)
                self._projected_gear = self.gear
            if cmd.gear is not None:
                self._projected_gear = cmd.gear
            self.queue.append((cmd, source))
            detail = cmd.label + (f"（优先执行，作废 {dropped} 条待发指令）" if dropped else "（优先执行）" if priority else "")
            self.event("RX", source, cmd.text, detail)
            self._wake.notify_all()
        return ""

    def _check(self, cmd: Cmd, *, network: bool = False, allow_neutral_start: bool = False) -> str:
        if not self.serial.connected:
            return f"串口未连接（{self.serial.message}），指令无法送到车辆"
        if cmd.gear in ("D", "R") and self._projected_gear in ("D", "R") and cmd.gear != self._projected_gear:
            return "换挡前须先挂空挡（协议：切换挡位时先切到空挡，再挂挡）"
        if cmd.kind == "start" and self._projected_gear == "N" and not allow_neutral_start:
            return "空挡下起步：先挂前进挡或倒挡"
        if cmd.kind in ("throttle", "start"):
            released = cmd.kind == "throttle" and cmd.value == rules.VALUE_MAX
            if cmd.kind == "start" and cmd.value == rules.VALUE_MAX:
                return "起步值不能使用松油门值 254"
            # Only the authorized upper controller can adjust driving throttle after the forward start
            # has been written. Local buttons, AT+C, reverse and a pending gear change retain their limits.
            minimum = self.throttle_min
            if (network and cmd.kind == 'throttle' and self.gear == self._projected_gear == 'D'
                    and self.motion == 'rolling' and not self.brake):
                minimum = self.drive_throttle_min
            if not released and cmd.value < minimum:
                return f"活动油门数值 {cmd.value} 低于下限 {minimum}（数值越小驱动力越大；254 为松油门）"
            if not released and cmd.value > rules.THROTTLE_ACTIVE_MAX:
                return f"活动油门数值不能超过 {rules.THROTTLE_ACTIVE_MAX}（254 为松油门）"
        return ""

    def _reject(self, source: str, text: str, reason: str, reply, *, stamped: bool = False) -> None:
        with self._lock:
            self.counters["rejected"] += 1
        self.event("REJ", source, text, reason)
        if reply is not None:
            try:
                suffix = f" STAMP={self._next_stamp()}" if stamped else ""
                reply(f"ERR {text} {reason}{suffix}")
            except OSError:
                pass

    def _status_worker(self) -> None:
        while True:
            with self._query_ready:
                while not self._stop and not self._queries:
                    self._query_ready.wait()
                if self._stop:
                    return
                stamp, source, reply = self._queries.popleft()
            try:
                self._answer_status(source, reply, stamp)
            except Exception:
                log.exception("状态查询失败，未回传")

    def _query_expired(self, stamp):
        # Queued requests cannot keep a disconnected device alive.
        if stamp is None:
            return False
        limit = min(.5, self.watchdog_s) if self.watchdog_s > 0 else .5
        return self._stop or not 0 <= self.clock() - stamp < limit

    def _answer_status(self, source: str, reply, stamp=None) -> None:
        """AT+STA：串口连着就转给下位机（它的回传随后原样转回），同时立刻回一行本机状态。

        串口没连上（又不是模拟车辆）时不回：车辆其实收不到指令，上位机应当发现“车辆不再回传”、关闭自动输出。"""
        if self._query_expired(stamp):
            return
        if not self.serial.connected:
            self.event("INFO", source, "AT+STA", "串口未连接：不回状态（上位机会判为车辆不应答）")
            return
        try:
            vehicle_status = self.serial.status_line()
        except OSError as exc:
            self._reject(source, "AT+STA", f"无法读取车辆状态：{exc}", reply)
            return
        if self._query_expired(stamp):
            self.event("WARN", source, "AT+STA", "读取车辆状态超时，未回传")
            return
        if vehicle_status is not None:
            self.event("RX", source, "AT+STA", "读取仿真车辆实时状态")
            # 仿真设备提供车辆数据，控制权由服务端决定。
            with self._lock:
                if self.carla or self.control == "local":
                    fields = [part for part in vehicle_status.split()
                              if not part.startswith(("UPPER=", "CTRL=", "HUMAN=", "STAMP="))]
                    vehicle_status = " ".join(fields) + f" {self._control_fields()} STAMP={self._next_stamp()}"
            self._serial_line(vehicle_status, recipient=(source, reply))
            return
        with self._lock:
            line = self.status_line()
            self.queue.append((rules.STATUS, source))
            self._wake.notify_all()
        if reply is not None:
            try:
                reply(line)
            except OSError:
                pass

    def _display_motion(self) -> str:
        # 空挡松刹仍需沿用控制器原有的看门狗判定，界面只描述指令。
        if self.gear == "N" and self.motion == "rolling":
            return "stopped"
        return self.motion

    def _pending_steer(self):
        target = self._queued("steer")
        return target if target != self.steer else None

    def _queue_depth(self):
        return len(self.queue) + (self.inflight is not None) + (self._estop is not None)

    def _next_stamp(self) -> int:
        # Windows 上连续的状态、拒绝与 HTTP 回报可能在同一个时钟刻度内产生。
        with self._lock:
            self._last_stamp = max(time.monotonic_ns(), self._last_stamp + 1)
            return self._last_stamp

    def _control_fields(self) -> str:
        return (f"UPPER={int(self.upper_enabled)} CTRL={'LOCAL' if self.control == 'local' else 'NET'} "
                f"HUMAN={int(self.human_takeover)}")

    def status_line(self) -> str:
        steer = "?" if self.steer is None else rules.steer(self.steer).text[4:]
        pending = self._pending_steer()
        target = "?" if pending is None else rules.steer(pending).text[4:]
        return (f"STA G={self.gear} Y={'?' if self.throttle is None else self.throttle} "
                f"X={'?' if self.brake is None else self.brake} T={steer} "
                f"SER={'SIM' if self.simulated else 'OK' if self.serial.connected else 'DOWN'} "
                f"{self._control_fields()} MOTION={self._display_motion()} "
                f"PENDING_T={target} QUEUED={self._queue_depth()} STAMP={self._next_stamp()}")

    # ================================================================ 本机操作
    def emergency_stop(self, source: str) -> None:
        """刹车 AT+B1：清空队列，排在一切之前立即发出。本机发起的刹车同时接管控制权。"""
        with self._lock:
            dropped = len(self.queue)
            self.queue.clear()
            self._estop = source
            self._projected_gear = "?"
            if source == "本机":
                self.human_takeover = False
                self.control = "local"
                self.web_seen = self.clock()
            self._wake.notify_all()
        self.event("INFO", source, "AT+B1", "刹车" + (f"（作废 {dropped} 条待发指令）" if dropped else ""))

    def take_local(self, action: str = "") -> bool:
        """本机遥控接管：上位机的待发指令作废，车辆保持当前状态。返回是否刚刚接管。"""
        with self._lock:
            changed = self.control != "local"
            dropped = [c for c, src in self.queue if src != "本机"]
            self.queue = deque((c, src) for c, src in self.queue if src == "本机")
            # 客户端红色急停和遥控刹车均为人工请求，接管不能吞掉尚未写出的刹车。
            dropped_estop = self._estop not in (None, "本机", UPPER_HTTP)
            if dropped_estop:
                self._estop = None
            self._projected_gear = self._queued_gear()
            self.control = "local"
            self.web_seen = self.clock()
        if changed:
            detail = "本机遥控接管：上位机指令暂停执行，车辆保持当前状态"
            if action:
                detail += f"（操作：{action}）"
            if dropped:
                detail += f"（作废 {len(dropped)} 条上位机待发指令）"
            if dropped_estop:
                detail += "（作废 1 条待发上位机急刹）"
            self.event("INFO", "本机", "", detail)
        else:
            self.event("INFO", "本机", "", "人工接管已确认：保持当前车辆状态")
        return changed

    def hand_back(self) -> None:
        with self._lock:
            if not self.upper_enabled:
                self.event("WARN", "本机", "", "上位机控制权限未开启，不能交还控制权")
                return
            if self.control == "network":
                return
            self.control = "network"
            self.human_takeover = False
            self.peer_seen = self.clock()           # 从交还时刻起算看门狗，不因交还前的空档立即停车
        self.event("INFO", "本机", "", "交还上位机控制")

    def park(self, reason: str, source: str = "本机") -> None:
        """停车序列：松油门、刹车、回正、挂空挡（换挡间隔由发送线程保证）。"""
        with self._lock:
            self.queue.clear()
            for cmd in (rules.throttle(rules.VALUE_MAX), rules.ESTOP, rules.CENTER, rules.GEAR_NEUTRAL):
                self.queue.append((cmd, source))
            self._projected_gear = "N"
            self._wake.notify_all()
        self.event("INFO", source, "", f"停车并挂空挡：{reason}")

    def _queued_gear(self) -> str:
        for cmd, _ in reversed(self.queue):
            if cmd.gear is not None:
                return cmd.gear
        return self.gear

    def _queued(self, kind: str):
        for cmd, _ in reversed(self.queue):
            if kind == "throttle" and cmd.kind in ("throttle", "start"):
                return cmd.value
            if kind == "steer" and cmd.kind == "steer":
                return cmd.value
        if kind == "steer" and self.inflight is not None and self.inflight.kind == "steer":
            return self.inflight.value
        return self.throttle if kind == "throttle" else self.steer

    REMOTE = ("drive", "neutral", "reverse", "start", "faster", "slower", "release", "brake", "unbrake", "tap",
              "left", "right", "center", "status", "park", "estop", "takeover", "handback", "connect_handback")

    def remote(self, action: str, *, upper: bool = False) -> list[str]:
        """网页和上位机共享指令映射。权限检查、接管和入队不可被另一端插入。"""
        if action not in self.REMOTE:
            raise ValueError(f"未知操作：{action}")
        source = UPPER_HTTP if upper else "本机"
        with self._lock:
            if self.maintenance and action not in ("brake", "estop", "status"):
                raise ValueError("服务端更新中，暂不接受操车指令")
            if action == "connect_handback":
                if (self.control == "local" and self.upper_enabled and not self.human_takeover
                        and self.serial.connected and not self._queue_depth()
                        and self._display_motion() in ("stopped", "braked")):
                    self.hand_back()
                return []
            if action in ("handback", "takeover"):
                if upper:
                    raise ValueError("请在车载服务端操作控制权")
                if action == "handback" or self.human_takeover:
                    self.hand_back()
                else:
                    self.take_local(action)
                    self.human_takeover = True
                return []
            if upper:
                if action not in ("status", "brake", "estop"):
                    reason = self._upper_denial()
                    if reason:
                        self._reject(source, action, reason, None)
                        raise ValueError(reason)
                self.peer_seen = self.clock()
            if action in ("estop", "brake"):
                self.emergency_stop(source)
                return [rules.ESTOP.text]
            if action == "status":
                self.queue.append((rules.STATUS, source))
                self._wake.notify_all()
                return [rules.STATUS.text]
            if not upper:
                self.take_local(action)
            elif action != "park":
                # 从自动输出切换到遥控，撤掉未执行的自动驾驶动作，保留连点和保护性指令。
                self.queue = deque((cmd, src) for cmd, src in self.queue
                                   if src in (UPPER_HTTP, "本机", "看门狗")
                                   or cmd.kind in ("status", "estop", "brake", "tap")
                                   or (cmd.kind == "throttle" and cmd.value == rules.VALUE_MAX))
                self._projected_gear = self._queued_gear()
            if action == "park":
                self.park("上位机请求停车" if upper else "本机点击“停车”", source=source)
                return ["AT+Y254", rules.ESTOP.text, "AT+TM", "AT+B249"]
            # HTTP 遥控沿用人工油门下限，不使用自动行驶专用下限。
            accepted = []
            for cmd in self._remote_cmds(action):
                priority = (cmd.kind == "tap" or
                            (cmd.kind == "brake" and cmd.value is not None and cmd.value > 0))
                problem = self.submit(cmd, source, priority=priority, allow_neutral_start=action == "unbrake")
                if problem:
                    raise ValueError(problem)
                accepted.append(cmd.text)
            return accepted

    def _remote_cmds(self, action: str) -> list[Cmd]:
        gear = self._queued_gear()
        if action in ("drive", "reverse"):
            want = rules.GEAR_DRIVE if action == "drive" else rules.GEAR_REVERSE
            if gear == want.gear:
                return []
            return [want] if gear == "N" else [rules.GEAR_NEUTRAL, want]
        if action == "neutral":
            return [] if gear == "N" else [rules.GEAR_NEUTRAL]
        if action == "start":
            return [rules.start(200)]
        if action in ("faster", "slower"):
            base = self._queued("throttle")
            base = 200 if base is None or int(base) == rules.VALUE_MAX else int(base)
            value = base - THROTTLE_STEP if action == "faster" else base + THROTTLE_STEP
            return [rules.throttle(max(self.throttle_min, min(rules.THROTTLE_ACTIVE_MAX, value)))]
        if action == "release":
            return [rules.throttle(rules.VALUE_MAX)]
        if action == "brake":
            return [rules.ESTOP]
        if action == "unbrake":
            return [rules.start(200)]
        if action == "tap":
            return [rules.TAP]
        if action in ("left", "right"):
            base = self._queued("steer") or 0
            value = base + (STEER_STEP if action == "left" else -STEER_STEP)
            if base * value < 0:
                return [rules.CENTER]
            limit = max(0, min(self.steer_warn, rules.STEER_MAX))
            return [rules.steer(max(-limit, min(limit, value)))]
        if action == "center":
            return [rules.CENTER]
        return []

    def send_text(self, text: str) -> str:
        """网页手工输入的一条指令（可省略 AT+）：本机接管后发送。"""
        cmd = rules.parse(text, lenient=True)
        if cmd.kind == "estop":
            self.emergency_stop("本机")
            return cmd.text
        if cmd.kind == "status":
            return self.remote("status")[0]
        with self._lock:
            if self.maintenance:
                raise ValueError("服务端更新中，暂不接受操车指令")
            self.take_local(cmd.text)
            problem = self.submit(cmd, "本机")
        if problem:
            raise ValueError(problem)
        return cmd.text

    def touch_web(self) -> None:
        with self._lock:
            self.web_seen = self.clock()

    # ================================================================ 发送线程
    def _sender(self) -> None:
        while True:
            with self._lock:
                while not self._stop and self._estop is None and not self.queue:
                    self._wake.wait(.1)
                if self._stop:
                    return
                now = self.clock()
                if self._estop is not None:
                    item = (rules.ESTOP, self._estop)
                    self._estop = None
                else:
                    cmd, src = self.queue[0]
                    urgent = (cmd.kind == "estop"
                              or (cmd.kind == "throttle" and cmd.value == rules.VALUE_MAX)
                              or cmd.kind == "tap"
                              or (cmd.kind == "brake" and cmd.value is not None and cmd.value > 0))
                    wait = max((0. if urgent else self._t_write + self.min_interval - now),
                               (self._t_gear + self.gear_interval - now) if cmd.gear is not None else 0.)
                    if wait > 0:
                        self._wake.wait(min(wait, .05))
                        continue
                    item = self.queue.popleft()
                self.inflight = item[0]
            cmd, src = item
            error = self.serial.write(cmd.text)
            now = self.clock()
            with self._lock:
                self._t_write = now
                self.inflight = None
                if error:
                    self.counters["serial_errors"] += 1
                    dropped = len(self.queue)
                    if cmd.kind != "status":
                        self.queue.clear()
                        self._projected_gear = self.gear
                else:
                    self.counters["tx"] += 1
                    if cmd.gear is not None:
                        self._t_gear = now
                    self._apply(cmd)
            if error:
                self.event("REJ", src, cmd.text, error + (f"；作废 {dropped} 条待发指令" if cmd.kind != "status" and dropped else ""))
                if cmd.kind == "estop":
                    with self._lock:            # 急停没发出去：一直重试，直到串口恢复
                        if self._estop is None:
                            self._estop = src
                    time.sleep(.2)
            else:
                self.event("TX", src, cmd.text, f"{cmd.label}（串口写入成功，未确认车辆执行）")

    def _apply(self, cmd: Cmd) -> None:
        if cmd.gear is not None:
            self.gear = cmd.gear
            self._projected_gear = self._queued_gear()
            if cmd.gear == "N" and self.motion == "rolling":
                self.motion = "braked" if self.brake else "stopped"
        elif cmd.kind == "start":
            self.motion, self.throttle, self.brake = "rolling", cmd.value, 0
            self.watchdog_fired = False
        elif cmd.kind == "throttle":
            self.throttle = cmd.value
        elif cmd.kind == "brake":
            self.brake = cmd.value
            if cmd.value:
                self.motion = "braked"
            elif self.motion == "braked":
                self.motion = "stopped"
        elif cmd.kind == "tap":
            self.note = "点刹"
        elif cmd.kind == "estop":
            self.motion, self.gear, self.throttle, self.brake = "estop", "?", None, None
            self._projected_gear = "?"
        elif cmd.kind == "steer":
            self.steer = cmd.value

    # ================================================================ 看门狗
    def moving(self) -> bool:
        return self.motion == "rolling" or (self.gear in ("D", "R") and self.throttle is not None
                                            and self.throttle < rules.VALUE_MAX and not self.brake)

    def _watchdog(self) -> None:
        while not self._stop:
            time.sleep(.1)
            if self.watchdog_s <= 0:
                continue
            with self._lock:
                if self.human_takeover or not self.moving() or self.watchdog_fired:
                    continue
                seen = self.web_seen if self.control == "local" else self.peer_seen
                quiet = self.clock() - seen
                if quiet <= self.watchdog_s:
                    continue
                who = "本机网页" if self.control == "local" else "上位机"
                self.event("WARN", "看门狗", "", f"{who} {quiet:.1f} 秒没有动静：自动停车")
                self.park(f"看门狗：{who} {quiet:.1f} 秒没有动静", source="看门狗")
                # 最后才置位：不加锁读取 watchdog_fired 的一方（网页快照之外的调用方、测试）看到它时，
                # 停车指令一定已经在队列里，不会误以为“队列空了 = 已经停好”
                self.watchdog_fired = True

    # ================================================================ 串口回调
    def _serial_line(self, text: str, *, recipient=None) -> None:
        with self._lock:
            self.last_vehicle_reply, self.last_vehicle_reply_t = text, self.clock()
            match = re.fullmatch(r"([0-9]{1,10})(BrakPressure|BrakePressure|SteeringWheel)", text.strip())
            if match:
                sensor = "steering_wheel" if match.group(2) == "SteeringWheel" else "brake_pressure"
                self.raw_feedback[sensor] = (int(match.group(1)), datetime.now().isoformat(timespec="milliseconds"),
                                             self.last_vehicle_reply_t)
            peer = self.peer if recipient is None else recipient
        self.event("VEH", "车辆", "", text)
        if peer is not None and peer[1] is not None:
            try:
                peer[1](text)
            except OSError:
                pass

    def _serial_state(self, ok: bool, message: str) -> None:
        self.event("INFO" if ok else "WARN", "串口", "", ("已连接 " if ok else "") + message)
        if ok and self.cfg["safety"]["park_on_start"]:
            # 刚连上（启动或断线重连）：车辆此前收到过什么不得而知，先停车挂空挡建立已知状态。
            self.park("串口连上：建立已知状态", source="本机")
        if not ok:
            with self._lock:
                self.queue = deque((c, s) for c, s in self.queue if c.kind == "estop")
                self.gear, self.motion = "?", "unknown"
                self.throttle = self.brake = self.steer = None
                self.raw_feedback.clear()
                self.last_vehicle_reply, self.last_vehicle_reply_t = "", -math.inf
                self._projected_gear = "?"

    # ================================================================ 状态
    def _carla_measurements(self, now: float) -> dict | None:
        """网页只读最近一次回包，主动向适配器查询会重置断联看门狗。"""
        if not self.carla:
            return None
        if not self.serial.connected or not 0 <= now - self.last_vehicle_reply_t <= CARLA_REPLY_MAX_AGE_S:
            return {}
        parts = self.last_vehicle_reply.split()
        if not parts or parts[0] != "STA" or "CARLA=1" not in parts:
            return {}
        fields = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
        measurements = {}
        for key, name in (("WH", "wheel_deg"), ("HD", "heading_deg"), ("LAT", "lateral_m")):
            try:
                value = float(fields[key])
            except (KeyError, ValueError):
                continue
            if math.isfinite(value):
                measurements[name] = value
        return measurements

    def snapshot(self, since: int = 0) -> dict:
        now = self.clock()
        with self._lock:
            peer_age = None if math.isinf(self.peer_seen) else round(now - self.peer_seen, 1)
            motion = self._display_motion()
            return {
                "stamp": self._next_stamp(),
                "serial": {"port": self.serial.port, "baud": self.serial.baud, "connected": self.serial.connected,
                           "message": self.serial.message, "simulated": self.simulated},
                "peer": {"source": self.peer[0] if self.peer else "", "age_s": peer_age,
                         "online": peer_age is not None and peer_age < 3.},
                "vehicle": {"gear": self.gear, "gear_text": rules.GEAR_TEXT.get(self.gear, self.gear),
                            "motion": motion, "motion_text": MOTION_TEXT[motion],
                            "pending_steer": self._pending_steer(),
                            "throttle": self.throttle, "brake": self.brake, "steer": self.steer,
                            "carla": self._carla_measurements(now),
                            "reply": self.last_vehicle_reply,
                            "reply_age_s": None if math.isinf(self.last_vehicle_reply_t)
                            else round(now - self.last_vehicle_reply_t, 1)},
                "control": self.control, "control_text": "驾驶员人工接管" if self.human_takeover else CONTROL_TEXT[self.control],
                "human_takeover": self.human_takeover,
                "upper_enabled": self.upper_enabled,
                "throttle_min": self.throttle_min,
                "drive_throttle_min": self.drive_throttle_min,
                "queued": self._queue_depth(),
                "watchdog_s": self.watchdog_s, "watchdog_fired": self.watchdog_fired,
                "enforce": self.enforce, "counters": dict(self.counters), "log_path": getattr(self, "log_path", ""),
                "events": [e for e in self.events if e["id"] > since][-200:], "event_seq": self.event_seq,
            }

    def diagnostics(self, since: int = 0) -> dict:
        """仅取内存快照，不查询设备、不刷新控制方心跳。"""
        with self._lock:
            snap = self.snapshot(since)
            now = self.clock()
            snap["raw"] = {
                sensor: {"value": value, "at": at, "age_s": round(max(0., now - received), 3)}
                for sensor, (value, at, received) in self.raw_feedback.items()
            }
            snap["commands"] = list(self.recent_commands)
            snap["last_rejection"] = self.last_rejection
            snap["inflight"] = self.inflight.text if self.inflight else None
            snap["projected_gear"] = self._projected_gear
            snap["events_truncated"] = bool(snap["events"] and snap["events"][0]["id"] > since + 1)
            return snap

    def set_options(self, watchdog_s=None, enforce=None, allow_upper_machine=None) -> None:
        revoke = False
        with self._lock:
            if self.maintenance:
                raise ValueError("服务端更新中，暂不能修改设置")
            if watchdog_s is not None:
                self.watchdog_s = max(0., min(30., float(watchdog_s)))
            if enforce is not None:
                self.enforce = bool(enforce)
            if allow_upper_machine is not None:
                new_value = bool(allow_upper_machine)
                revoke = self.upper_enabled and not new_value and self.control == "network"
                self.upper_enabled = new_value
                if not new_value:
                    self.human_takeover = False
            if revoke:
                was_moving = self.moving()
                self.take_local("关闭上位机权限")
                if was_moving:
                    self.park("关闭上位机权限：交由本机接管并停车", source="本机")
        self.event("INFO", "本机", "", f"设置：看门狗 {self.watchdog_s:g} 秒，违规指令{'拦截' if self.enforce else '只提示'}，"
                   f"上位机权限{'开启' if self.upper_enabled else '关闭'}")
