"""按协议解释 AT 指令的模拟车辆，用于联调：记录车辆状态，并检查指令是否违反协议。

这是协议层的替身，不是车辆动力学仿真：车速只是按油门、刹车数值粗略积分出来的示意值；
AT+STA 的回传格式是本模拟器自定的（协议文档没有给出实车回传格式），急刹后按挂回空挡处理。
"""
from __future__ import annotations

import math

from . import protocol

STEER_ADVISED_MAX = 15
DRAG_PER_S = .3          # 示意车速用的阻力系数，不对应任何实车参数


class SimulatedVehicle:
    def __init__(self):
        self.gear = "N"
        self.throttle = protocol.VALUE_MAX      # 松开油门
        self.brake = protocol.VALUE_MAX         # 初始为刹住
        self.steer = 0
        self.speed_mps = 0.
        self.estopped = False
        self.received: list[tuple[float, str]] = []
        self.violations: list[str] = []
        self.warnings: list[str] = []
        self._t_gear: float | None = None
        self._t: float | None = None

    def status(self) -> str:
        steer = "M" if self.steer == 0 else f"{'L' if self.steer > 0 else 'R'}{abs(self.steer)}"
        return f"STA G={self.gear} Y={self.throttle} X={self.brake} T={steer} V={self.speed_mps:.1f}"

    def advance(self, now: float) -> None:
        if self._t is not None and now > self._t:
            if (self.gear in "DR" and self.brake == 0
                    and 0 <= self.throttle <= protocol.THROTTLE_ACTIVE_MAX):
                level = max(0, protocol.THROTTLE_ACTIVE_MAX - self.throttle)
                drive = .08 + 2. * level / (protocol.THROTTLE_ACTIVE_MAX - protocol.THROTTLE_ACTIVE_MIN)
            else:
                drive = 0.
            decel = 8. if self.estopped else 6. * self.brake / protocol.VALUE_MAX
            # v' = a − k·v 的解析解；指令之间可能相隔很久，不能用一步欧拉积分。
            limit = (drive - decel) / DRAG_PER_S
            self.speed_mps = max(0., limit + (self.speed_mps - limit) * math.exp(-DRAG_PER_S * (now - self._t)))
        self._t = now

    def handle(self, line: str | bytes, now: float) -> str | None:
        """处理一行指令，返回要回传的文本（只有 AT+STA 有回传；无法识别的指令回传 ERR）。"""
        if isinstance(line, bytes):
            line = line.decode("ascii", "replace")
        text = line.strip()
        if not text:
            return None
        self.advance(now)
        self.received.append((now, text))
        command = protocol.parse(text)
        if command is None:
            self.violations.append(f"无法识别或取值越界的指令：{text}")
            return f"ERR {text}"
        if command.kind == "status":
            return self.status()
        if command.kind == "gear":
            if self._t_gear is not None and now - self._t_gear < protocol.GEAR_INTERVAL_S:
                self.violations.append(f"{text}：与上一条换挡指令只隔 {now - self._t_gear:.3f} s（要求 ≥0.5 s）")
            self._t_gear = now
            gear = {"AT+D249": "D", "AT+B249": "N", "AT+R249": "R"}[text]
            if gear != "N" and self.gear not in ("N", gear):
                self.violations.append(f"{text}：从 {self.gear} 挡直接换挡，没有先回空挡")
            self.gear = gear
        elif command.kind == "start":
            if self.gear == "N":
                self.warnings.append("AT+C200：空挡下起步，车辆不会前进")
            self.brake, self.throttle, self.estopped = 0, protocol.THROTTLE_START, False
        elif command.kind == "throttle":
            self.throttle = command.value
        elif command.kind == "brake":
            if command is protocol.TAP_BRAKE:
                self.speed_mps *= .7
            else:
                self.brake = command.value
        elif command.kind == "estop":
            self.estopped, self.throttle, self.brake, self.gear = True, protocol.VALUE_MAX, protocol.VALUE_MAX, "N"
        elif command.kind == "steer":
            if abs(command.value) > STEER_ADVISED_MAX:
                self.warnings.append(f"{text}：转向数值超过 15，属于急转弯")
            self.steer = command.value
        return None
