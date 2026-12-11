"""车辆链路：后台线程按状态机给出的时序收发指令，界面线程只提交目标和读取快照。

每次会话都要显式 connect() 并 set_auto(True) 才会向车辆发送行驶指令；软件启动时不自动连接。
协议没有心跳：本程序被强行结束或电脑断网时，车辆会保持最后一条指令，实车测试必须有人随时可以人工急停。

链路是否还在，靠定时的 AT+STA（vehicle.timing.status_interval_s，默认 1 秒，0 为关闭）判断：
  - 发送失败（TCP、中继）：连续 3 次按中断处理；
  - UDP 的目标端口拒收（对端程序没有在运行）：下一次检查时发现；
  - 车辆回传过、之后连续 3 次查询没有回传：按中断处理，要等它再次回传才算恢复。
    从不回传的对端（例如只显示收到内容的 yunweb UDP 端口）无法用这一条判断。
链路按中断处理之后只发两种指令：定时查询（用来发现链路恢复），和还没送达的人工急停（按重试间隔发到成功）。
链路恢复时，中断前车辆正按本软件的指令行驶的，先发停车序列（松油门、刹车、回正、挂空挡）：这段时间里
没有人在控制它。自动输出不会自行恢复。
"""
from __future__ import annotations

import atexit
import csv
import math
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from . import protocol
from .controller import MODE_TEXT, DriveTarget, VehicleController
from .mapping import steer_basis, target_from_result
from .transport import UDP_REJECTED, SendResult, create_transport, estop_repeat

CONNECTION_TEXT = {
    "idle": "未连接", "checking": "正在检查链路…", "online": "已连接", "sent": "已发送（UDP 无送达确认）",
    "dry_run": "演练模式（不发送）", "no_vehicle": "中继可达，车辆未注册", "unreachable": "链路不通",
    "lost": "链路中断"}
USABLE = ("online", "sent", "dry_run")
MAX_FAILURES = 3
NO_ANSWER = f"车辆不再回传：连续 {MAX_FAILURES} 次状态查询没有应答"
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


class VehicleLink:
    def __init__(self, cfg: dict, transport=None, clock=time.monotonic, log_dir: str | Path | None = None):
        self.options = cfg["vehicle"]
        self.default_ratio = float(cfg.get("steering_wheel", {}).get("steering_ratio") or 15.)
        self.controller = VehicleController(self.options)
        self.transport = transport if transport is not None else create_transport(self.options["transport"])
        self.controller.estop_repeat = estop_repeat(self.options, self.transport)
        self.clock = clock
        self.return_delay = float(self.options["transport"].get("return_delay_s", .8))
        self.video_gap = float(self.options["timing"]["video_gap_s"])
        self.connection = "idle"
        self.error = ""
        self.last_reply = ""
        self.sent_count = self.failed_count = 0
        self.events: deque = deque(maxlen=300)
        self.event_total = 0
        self.target = DriveTarget()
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
        # 链路是否还在：见 _read_reply。车辆回传过（_answers）之后，连续查询没有应答就按中断处理（_silent），
        # 要等它再次回传才算恢复；从没回传过的对端（例如只显示不答复的 yunweb UDP 端口）只能看是否被拒收。
        self._answers = False
        self._unanswered = 0
        self._silent = False
        self._outage = False                        # 链路被判为不通之后、恢复之前
        self._alive_at = -math.inf                  # 最近一次有证据表明对端在接收的时刻
        self._estop_at: float | None = None         # 最近一次发出急刹的时刻
        self._last_video_t: float | None = None
        self._last_frame: tuple | None = None       # 最近一次提交的（帧号, 视频时间）；开启自动输出时不清除
        self._hold_until = 0.

    # ------------------------------------------------------------------ 界面线程接口
    def connect(self) -> None:
        """启动收发线程并用 AT+STA 检查链路；结果通过 snapshot() 读取。"""
        with self._lock:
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
                self.controller.engage(now)
                self._last_video_t = None
                self._event("INFO", detail="开启自动输出")
            elif self.controller.engaged:
                self.controller.disengage(now)
                self._event("INFO", detail="关闭自动输出：停车并挂空挡" + (f"（{reason}）" if reason else ""))
        self._wake.set()

    def update(self, result, live: bool = True) -> None:
        """提交一帧分析结果。只有播放中送来的新画面才是行驶目标：

        - 与上一次提交是同一帧（暂停时切换图层、改参考比例引起的重绘）：不是新的画面结果，直接忽略，
          看门狗继续从上一帧新画面算起；
        - live=False（播放已暂停：逐帧移动、跳转后停在某一帧）：刹车等待；
        - 视频时间不连续（跳转、后退）：先刹车等待 video_gap_s。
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
            if previous is not None and not 0. <= result.t_s - previous <= self.video_gap:
                self._hold_until = now + self.video_gap
            if now < self._hold_until:
                target = DriveTarget("hold", None, "视频跳转")
            elif not live:
                target = DriveTarget("hold", None, "播放暂停")
            self.target = target
            self.steer_basis = basis if target.steer_units is not None else None
            self.frame = (result.frame_idx, result.t_s, result.advisory.state)
            self.controller.set_target(target, now)
            if self._frame_rows:
                # 每个新画面一行（只写文件）：连续期望值、取整后的目标和已发出的数值逐帧可核对（v0.34.0）。
                self._event("FRAME", quiet=True)
        self._wake.set()

    def hold(self, reason: str) -> None:
        """立即改为刹车等待（暂停播放、开始拖动进度条）。暂停之后不再有新帧，update 里 live=False 那一支
        走不到，不在这里刹车就要等看门狗。之后的新帧照常按 update 的规则决定目标。"""
        with self._lock:
            target = DriveTarget("hold", None, reason)
            if self.target == target:
                return
            self.target = target
            self.steer_basis = None
            self.controller.set_target(target, self.clock())
        self._wake.set()

    def emergency_stop(self) -> None:
        """任何链路状态下都接受。收发线程因出错已经停止时重新启动它，把 AT+B1 发出去。"""
        with self._lock:
            self.controller.emergency_stop(self.clock())
            self._event("INFO", detail="人工急停")
            if self._thread is not None and not self._thread.is_alive() and not self._stop:
                self._thread = threading.Thread(target=self._run, name="vehicle-link", daemon=True)
                self._thread.start()
        self._wake.set()

    def reset_emergency(self) -> None:
        with self._lock:
            self.controller.reset_emergency()
            self._event("INFO", detail="解除急停锁定")

    def query_status(self) -> None:
        with self._lock:
            self.controller.request_status()
        self._wake.set()

    def send_manual(self, text: str) -> None:
        command = protocol.raw(text)
        with self._lock:
            if self.connection not in USABLE:
                raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}）")
            self.controller.send_manual(command)
        self._wake.set()

    # ------------------------------------------------------------------ 遥控器
    REMOTE_ACTIONS = ("drive", "neutral", "reverse", "start", "faster", "slower", "release", "brake", "tap",
                      "left", "right", "center", "status")
    REMOTE_THROTTLE_STEP = 10        # 每点一次“加油 / 减油”油门数值的变化（越小油门越大）

    def remote(self, action: str) -> list[str]:
        """遥控器按钮：先接管（暂停自动输出，车辆保持当前状态，不走停车序列），再把这一下对应的指令排进人工队列。

        换挡按协议先回空挡、间隔 gear_interval_s（由状态机保证）；油门不低于 throttle.floor（协议要求大于 140），
        转向每次 step_units、不超过 max_units。急停仍走急停按钮。返回排进队列的指令文本。"""
        if action not in self.REMOTE_ACTIONS:
            raise ValueError(f"未知的遥控动作：{action!r}")
        with self._lock:
            if self.connection not in USABLE:
                raise RuntimeError(f"链路不可用（{CONNECTION_TEXT[self.connection]}），遥控指令没有发送")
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
            return [protocol.START]
        if action in ("faster", "slower"):
            base = c.queued("throttle")
            base = protocol.THROTTLE_START if base is None else int(base)
            value = base - self.REMOTE_THROTTLE_STEP if action == "faster" else base + self.REMOTE_THROTTLE_STEP
            value = max(c.floor, min(c.released, value))
            return [] if value == base and c.queued("throttle") is not None else [protocol.throttle(value)]
        if action == "release":
            return [protocol.throttle(c.released)]
        if action == "brake":
            return [protocol.throttle(c.released), protocol.brake(c.hold_brake)]
        if action == "tap":
            return [protocol.TAP_BRAKE]
        if action in ("left", "right"):
            base = c.queued("steer") or 0
            value = base + (c.steer_step if action == "left" else -c.steer_step)
            value = max(-c.steer_limit, min(c.steer_limit, value))
            return [] if value == base and c.queued("steer") is not None else [protocol.steer(value)]
        if action == "center":
            return [protocol.STEER_CENTER]
        return [protocol.STATUS]

    def snapshot(self) -> dict:
        with self._lock:
            c = self.controller
            return {
                "connection": self.connection, "connection_text": CONNECTION_TEXT[self.connection],
                "error": self.error, "transport": self.transport.describe(),
                "dry_run": self.transport.kind == "dry_run", "usable": self.connection in USABLE,
                "engaged": c.engaged, "busy": c.busy, "estop_latched": c.estop_latched, "remote": c.remote,
                "queued": len(c._manual),
                "estop_pending": c.estop_pending,
                "gear": c.gear, "motion": c.motion, "throttle": c.throttle, "brake": c.brake, "steer": c.steer,
                "note": c.note, "mode": self.target.mode, "mode_text": MODE_TEXT[self.target.mode],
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
                    restored = self._delivered(now)
                    self._event("TX", command, True, result.reply, quiet=routine and not restored)
                    if result.reply:
                        # yunweb 中继把车辆尚未取走的回传带在这条指令的答复里：稍后的 atreturn 会是空的。
                        visible, self._reply_visible, self._reply_due = self._reply_visible, False, None
                        self._answered(result.reply, visible)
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
                    # 链路已经不通、原因也没变时，定时查询的失败只写进文件，不在窗口里一秒一条地刷。
                    quiet = routine and state == self.connection and result.error == self.error
                    self.connection, self.error = state, result.error
                    self._event("ERR", command, False, result.error, quiet=quiet)

    def _delivered(self, now: float) -> bool:
        """一条指令发出成功之后，链路是否由不可用恢复为可用。

        UDP 的“发出成功”不说明有人接收；车辆不再应答时，TCP 和中继的“发出成功”也不说明它在听。
        这两种情况留给状态查询之后的回传检查（_read_reply）去判断。"""
        confirmed = self.transport.confirms_delivery and not self._answers
        if confirmed:
            self._alive_at = now
        if self.connection in USABLE:
            self.error = ""
            return False
        if self.transport.kind == "dry_run":
            state = "dry_run"
        elif self.transport.confirms_delivery and not self._silent:
            state = "online"
        else:
            return False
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
            elif reply:
                self._answered(reply, visible)
            elif self._answers:
                # 这辆车回传过，现在不回了。连续几次才算数：单个回传可能丢。
                self._unanswered += 1
                if self._unanswered >= MAX_FAILURES or (self._silent and self.connection == "checking"):
                    self._silent = True
                    self._down("lost", NO_ANSWER)
            elif self.transport.kind == "udp":
                # 查询发出去了，没有被拒收，也没有回传：只能说明目标端口有程序在接收。
                self._alive("sent")

    def _answered(self, reply: str, visible: bool) -> None:
        first = not self._answers
        self.last_reply = reply
        self._answers, self._unanswered = True, 0
        changed = self._alive("dry_run" if self.transport.kind == "dry_run" else "online")
        # 定时查询的回传只写进文件；窗口里的“车辆回传”一栏显示最新的一条。
        self._event("RX", detail=reply, quiet=not (visible or first or changed))

    def _alive(self, state: str) -> bool:
        """有证据表明对端在接收（回传，或 UDP 的查询没有被拒收）。返回链路状态是否因此改变。"""
        before, alive_before, self._alive_at = self.connection, self._alive_at, self.clock()
        if before == state or (before == "online" and state == "sent"):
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
        self.controller.link_lost()
        self._event("ERR", ok=False, detail=reason, quiet=not changed)

    # ------------------------------------------------------------------ 记录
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
