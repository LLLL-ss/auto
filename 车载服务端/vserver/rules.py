"""AT 指令解析与取值检查，依据《自动驾驶实验车控制协议》：

  挂前进挡 AT+D249 / 空挡 AT+B249 / 倒挡 AT+R249（换挡间隔 ≥ 500 ms，换挡前先回空挡）
  起步 AT+C200（松刹车、油门初值 200；油门值须大于 140）
  油门 AT+Yn（数值越小驱动力越大，254 松油门） / 刹车 AT+Xb
  点刹 AT+B250 / 急刹停车 AT+B1
  回正 AT+TM / 左 AT+TLt / 右 AT+TRt（t 0–30，通常不超过 15）
  读取状态 AT+STA

这里只做与车辆状态无关的检查（格式、取值）；换挡顺序、间隔等与状态有关的规则在 core.VehicleServer 里。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

PREFIX = "AT+"
VALUE_MAX = 254
STEER_MAX = 30
START_FLOOR = 140            # 协议要求起步油门值大于它
THROTTLE_ACTIVE_MIN = 170    # 软件保护下限，不代表实车起步阈值
LIVE_THROTTLE_MIN = 120      # 仅上位机前进起步后的 AT+Y 行驶指令
CARLA_THROTTLE_ACTIVE_MIN = START_FLOOR + 1   # 仅本机 CARLA 仿真适配器使用
THROTTLE_ACTIVE_MAX = VALUE_MAX - 1
GEAR_INTERVAL_S = 0.5
GEARS = {"AT+D249": "D", "AT+B249": "N", "AT+R249": "R"}
GEAR_TEXT = {"D": "前进挡", "N": "空挡", "R": "倒挡", "?": "未知"}


@dataclass(frozen=True)
class Cmd:
    text: str                 # 不含结束符，如 "AT+TL5"
    kind: str                 # gear | start | throttle | brake | tap | estop | steer | status
    value: int | None = None  # gear：None；steer：左正右负
    label: str = ""

    @property
    def gear(self) -> str | None:
        return GEARS.get(self.text)


GEAR_DRIVE = Cmd("AT+D249", "gear", label="挂前进挡")
GEAR_NEUTRAL = Cmd("AT+B249", "gear", label="挂空挡")
GEAR_REVERSE = Cmd("AT+R249", "gear", label="挂倒挡")
TAP = Cmd("AT+B250", "tap", label="减速点刹")
ESTOP = Cmd("AT+B1", "estop", label="急刹并停车")
CENTER = Cmd("AT+TM", "steer", 0, "方向回正")
STATUS = Cmd("AT+STA", "status", label="读取状态")
_FIXED = {c.text: c for c in (GEAR_DRIVE, GEAR_NEUTRAL, GEAR_REVERSE, TAP, ESTOP, CENTER, STATUS)}


def start(value: int = 200) -> Cmd:
    return Cmd(f"AT+C{value}", "start", value, f"起步：松刹车，油门 {value}")


def throttle(value: int) -> Cmd:
    return Cmd(f"AT+Y{value}", "throttle", value, "松开油门" if value == VALUE_MAX else f"油门 {value}")


def brake(value: int) -> Cmd:
    return Cmd(f"AT+X{value}", "brake", value, "松开刹车" if value == 0 else f"刹车 {value}")


def steer(units: int) -> Cmd:
    if units == 0:
        return CENTER
    side, name = ("L", "左") if units > 0 else ("R", "右")
    return Cmd(f"AT+T{side}{abs(units)}", "steer", units, f"向{name}打方向 {abs(units)}")


def parse(line: str, lenient: bool = False) -> Cmd:
    """一行文本 → 指令。格式或取值不对时抛出 ValueError（中文原因）。

    lenient：允许省略 "AT+"、允许小写（网页手工输入用）；网络来的指令也接受小写，但必须带 "AT+"。"""
    text = str(line).strip().upper()
    if not text:
        raise ValueError("空指令")
    if lenient and not text.startswith(PREFIX):
        text = PREFIX + text
    if not text.startswith(PREFIX):
        raise ValueError(f"不是 AT 指令（应以 AT+ 开头）：{line.strip()[:40]!r}")
    if text in _FIXED:
        return _FIXED[text]
    m = re.fullmatch(r"AT\+([CYX])(\d{1,3})", text)
    if m:
        letter, value = m.group(1), int(m.group(2))
        if value > VALUE_MAX:
            raise ValueError(f"{text} 的数值超出 0–{VALUE_MAX}")
        if letter == "C":
            if value <= START_FLOOR:
                raise ValueError(f"{text}：起步油门值须大于 {START_FLOOR}（协议下限）")
            return start(value)
        return throttle(value) if letter == "Y" else brake(value)
    m = re.fullmatch(r"AT\+T([LR])(\d{1,3})", text)
    if m:
        value = int(m.group(2))
        if value > STEER_MAX:
            raise ValueError(f"{text} 的转向数值超出 0–{STEER_MAX}")
        return steer(value if m.group(1) == "L" else -value)
    if re.fullmatch(r"AT\+B\d{1,3}", text):
        raise ValueError(f"{text}：协议里 B 指令只有 B249（空挡）、B250（点刹）、B1（急刹）")
    raise ValueError(f"不是协议中的指令：{text[:40]}")


def split_lines(buffer: bytes) -> tuple[list[str], bytes]:
    """按 CR / LF / CRLF 切分；返回完整的行和剩下的半行。"""
    parts = re.split(rb"\r\n|\r|\n", buffer)
    rest = parts.pop()
    lines = []
    for raw in parts:
        text = raw.decode("utf-8", "replace").strip()
        if text:
            lines.append(text)
    return lines, rest
