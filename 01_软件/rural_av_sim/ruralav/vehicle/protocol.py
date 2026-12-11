"""实验车 AT 指令的编码与解析（依据《自动驾驶实验车控制协议》）。

指令以 "AT+" 开头、回车符 0x0D 结束。取值范围在这里强制检查：越界直接报错，不做静默截断，
限幅由上层控制器按配置完成。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

PREFIX = "AT+"
VALUE_MAX = 254          # 油门 / 刹车数值上限
STEER_MAX = 30           # 转向数值上限；协议建议通常不超过 15
THROTTLE_START = 200     # 起步指令 AT+C200 设定的油门初始值
THROTTLE_START_FLOOR = 140   # 起步油门值必须大于该值（数值越小油门越大）
GEAR_INTERVAL_S = 0.5    # 两条换挡指令之间的最小间隔


@dataclass(frozen=True)
class Command:
    text: str            # 不含结束符，例如 "AT+D249"
    kind: str            # gear | start | throttle | brake | estop | steer | status | raw
    label: str = ""      # 日志和界面用的说明
    value: int | None = None

    def encode(self, line_ending: str = "cr") -> bytes:
        return self.text.encode("ascii") + (b"\r\n" if line_ending == "crlf" else b"\r")

    @property
    def wire(self) -> bytes:
        return self.encode()

    @property
    def suffix(self) -> str:
        """yunweb 中继地址里 /at 之后的部分；中继转发时补回 "AT+"。"""
        return self.text[len(PREFIX):]


GEAR_DRIVE = Command("AT+D249", "gear", "挂前进挡")
GEAR_NEUTRAL = Command("AT+B249", "gear", "挂空挡")
GEAR_REVERSE = Command("AT+R249", "gear", "挂倒挡")
START = Command("AT+C200", "start", "起步：松刹车，油门 200", THROTTLE_START)
TAP_BRAKE = Command("AT+B250", "brake", "减速点刹")
EMERGENCY_STOP = Command("AT+B1", "estop", "急刹并停车")
STEER_CENTER = Command("AT+TM", "steer", "方向回正", 0)
STATUS = Command("AT+STA", "status", "读取状态")
# 同一条 AT+STA，由状态机按 status_interval_s 定时发出，用来发现链路中断；记录里据此与人工查询区分。
STATUS_POLL = Command("AT+STA", "status", "定时查询状态")
_FIXED = {c.text: c for c in (GEAR_DRIVE, GEAR_NEUTRAL, GEAR_REVERSE, START, TAP_BRAKE, EMERGENCY_STOP,
                              STEER_CENTER, STATUS)}


def _integer(value, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}必须是整数：{value!r}")
    if not low <= value <= high:
        raise ValueError(f"{name}必须在 {low}–{high} 之间：{value}")
    return value


def throttle(value: int) -> Command:
    """AT+Yn，n 为 0–254；数值越小油门越大，254 为松开油门。"""
    value = _integer(value, 0, VALUE_MAX, "油门数值")
    return Command(f"AT+Y{value}", "throttle", f"油门 {value}", value)


def brake(value: int) -> Command:
    """AT+Xb，b 为 0–254；数值越大刹车推杆伸出越长。"""
    value = _integer(value, 0, VALUE_MAX, "刹车数值")
    return Command(f"AT+X{value}", "brake", f"刹车 {value}", value)


def steer(units: int) -> Command:
    """左正右负，与软件的角度约定一致：+t → AT+TLt，−t → AT+TRt，0 → AT+TM。"""
    units = _integer(units, -STEER_MAX, STEER_MAX, "转向数值")
    if units == 0:
        return STEER_CENTER
    side, name = ("L", "左") if units > 0 else ("R", "右")
    return Command(f"AT+T{side}{abs(units)}", "steer", f"向{name}打方向 {abs(units)}", units)


def raw(text: str) -> Command:
    """人工输入的指令：可省略 "AT+"，字母转为大写；协议内的指令按取值范围检查，其余原样发送。

    油门、刹车、转向指令的数值越界时报错，不当作“其余”原样发出去：AT+TL45、AT+Y300 这样的输入
    多半是手误，而车辆会怎样处理越界的数值协议没有说明。确实要发（对端用的是另一套刻度）时在前面
    加 "!"，例如 "!Y300"：按输入原样发送，不做检查。

    油门数值不大于 140 的（数值越小油门越大）同样要加 "!" 才发：协议写明起步时油门值须大于 140，
    自动输出也不会低于它，而 Y15 与 Y150 只差一个键。加 "!" 后按协议里的油门指令发送。"""
    text = text.strip().upper()
    forced = text.startswith("!")
    if forced:
        text = text[1:].strip()
    if not text.startswith(PREFIX):
        text = PREFIX + text
    if not re.fullmatch(r"AT\+[A-Z0-9:,./=_-]{1,32}", text):
        raise ValueError(f"指令格式无效：{text!r}")
    known = parse(text)
    if known is not None:
        if not forced and known.kind == "throttle" and known.value <= THROTTLE_START_FLOOR:
            raise ValueError(f"{text} 的油门数值不大于 {THROTTLE_START_FLOOR}（数值越小油门越大，协议要求起步时大于 "
                             f"{THROTTLE_START_FLOOR}），没有发送。确实要发送时在前面加 !（如 !{text[len(PREFIX):]}）")
        return known
    if not forced and re.fullmatch(r"AT\+(Y|X|TL|TR)\d+", text):
        limit = f"0–{STEER_MAX}" if text[3] == "T" else f"0–{VALUE_MAX}"
        raise ValueError(f"{text} 的数值超出协议范围（{limit}），没有发送。"
                         f"确实要原样发送时在前面加 !（如 !{text[len(PREFIX):]}）")
    return Command(text, "raw", "人工指令")


def parse(line: str | bytes) -> Command | None:
    """把一行文本还原为协议指令；不是协议中的指令或数值越界时返回 None。"""
    if isinstance(line, bytes):
        line = line.decode("ascii", "replace")
    text = line.strip()
    if text in _FIXED:
        return _FIXED[text]
    match = re.fullmatch(r"AT\+(Y|X|TL|TR)(\d{1,3})", text)
    if not match:
        return None
    letter, value = match.group(1), int(match.group(2))
    try:
        if letter == "Y":
            return throttle(value)
        if letter == "X":
            return brake(value)
        return steer(value if letter == "TL" else -value)
    except ValueError:
        return None
