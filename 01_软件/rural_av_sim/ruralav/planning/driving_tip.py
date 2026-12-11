"""行驶建议的一句话提示（v0.33.0）：把状态机的“正常 / 减速 / 停车……”和转向分级合成驾驶员能直接照做的话。

只改界面和标注视频上的文字；不改 AdvisoryFSM 的状态、计时和原因，也不改车辆接口按状态映射的行驶方式
（vehicle.advisory_map），导出里的 advice 仍是状态名。

- 停车 / 停车等待 / 可绕行 / 道路依据不足 / 减速：标题是动作，说明取状态机原因的第一句。
- 正常：按转向分级说路况——保持直行 / 保持车道（小幅修正）/ 缓弯 / 弯道 / 急弯。
- 弯道偏快：按显示的方向盘建议角和车速估算横向加速度 a = v²·tan(δ/i)/L（i 转向比，L 轴距，均为档案参考值），
  a 持续 enter_s（默认 0.4 秒）不低于 enter_mps2（默认 2.5 m/s²）时提示“弯道偏快，请减速”，低于 release_mps2
  （默认 2.0）并持续 release_s（默认 1 秒）后解除。四段录像行驶中 a≥2.5 的帧约占 0.6%（07_整理记录 v0.33.0
  bend_speed_stats）。这是由同一视频的车速读数和建议角推算的估计，没有实车横向加速度真值。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

LEVEL_BY_STATE = {"CRUISE": "ok", "SLOW": "caution", "LOST": "warn", "PASS": "caution", "WAIT": "stop",
                  "STOP": "stop"}
HEADLINE_BY_STATE = {"SLOW": "减速慢行", "LOST": "道路看不清，减速并人工确认", "PASS": "可绕行，注意来车",
                     "WAIT": "停车等待", "STOP": "停车"}
CRUISE_BY_GRADE = {
    "straight": ("保持直行", "道路平直，正常行驶"),
    "slight": ("保持车道", "车道内小幅修正方向"),
    "gentle": ("{side}侧缓弯", "轻打方向，保持车速"),
    "turn": ("{side}弯，控制车速", "适当打方向，弯中不急加速"),
    "sharp": ("{side}急弯，低速通过", "大幅打方向，提前减速"),
}


@dataclass(frozen=True)
class Tip:
    headline: str = ""
    detail: str = ""
    level: str = "ok"          # ok | caution | warn | stop


def first_clause(reason: str, limit: int = 40) -> str:
    """The first sentence of a state-machine reason, without the trailing release counter."""
    text = (reason or "").split("（等待解除")[0].strip()
    for mark in ("；", "。"):
        text = text.split(mark)[0]
    return text if len(text) <= limit else text[:limit - 1] + "…"


def validate(options: dict | None) -> dict:
    o = dict(options or {})
    if not isinstance(o.get("enabled", True), bool):
        raise ValueError("advisory.tip.enabled 必须为布尔值")
    out = dict(enabled=bool(o.get("enabled", True)))
    for key, default, low, high in (("enter_mps2", 2.5, .5, 10.), ("release_mps2", 2.0, .3, 10.),
                                    ("enter_s", .4, 0., 3.), ("release_s", 1., 0., 5.),
                                    ("min_speed_mps", 3., 0., 30.)):
        value = float(o.get(key, default))
        if not low <= value <= high:
            raise ValueError(f"advisory.tip.{key} 必须在 [{low:g}, {high:g}] 内")
        out[key] = value
    if out["release_mps2"] > out["enter_mps2"]:
        raise ValueError("advisory.tip.release_mps2 不得大于 enter_mps2")
    return out


class DrivingTip:
    """One per video. update() is called once per frame after the steering suggestion is known."""

    def __init__(self, options: dict | None = None):
        o = validate(options)
        self.enabled = o["enabled"]
        self.enter, self.release = o["enter_mps2"], o["release_mps2"]
        self.enter_s, self.release_s = o["enter_s"], o["release_s"]
        self.min_speed = o["min_speed_mps"]
        self.reset()

    def reset(self) -> None:
        self.fast, self.since, self.last_t = False, None, None
        self.lateral = math.nan

    @staticmethod
    def lateral_mps2(turn) -> float:
        """v^2 * tan(angle / ratio) / wheelbase from the shown suggestion; NaN when anything is missing."""
        if turn is None or not turn.valid:
            return math.nan
        v = getattr(turn, "speed_mps", math.nan)
        ratio, base = getattr(turn, "steering_ratio", math.nan), getattr(turn, "wheelbase_m", math.nan)
        a = turn.angle_deg
        if not all(math.isfinite(x) for x in (v, ratio, base, a)) or ratio <= 0. or base <= 0.:
            return math.nan
        return abs(v * v * math.tan(math.radians(a / ratio)) / base)

    def _bend_fast(self, turn, t_s: float) -> bool:
        if self.last_t is not None and not 0. < t_s - self.last_t <= .5:
            self.fast, self.since = False, None          # a seek or a gap
        self.last_t = t_s
        a = self.lateral_mps2(turn)
        v = getattr(turn, "speed_mps", math.nan) if turn is not None else math.nan
        self.lateral = a
        if not math.isfinite(a) or not (math.isfinite(v) and v >= self.min_speed):
            self.fast, self.since = False, None
            return False
        crossing = a < self.release if self.fast else a >= self.enter
        if not crossing:
            self.since = None
            return self.fast
        if self.since is None:
            self.since = t_s
        if t_s - self.since + 1e-9 >= (self.release_s if self.fast else self.enter_s):
            self.fast, self.since = not self.fast, None
        return self.fast

    def update(self, advisory, turn, t_s: float) -> Tip:
        if not self.enabled or advisory is None:
            return Tip()
        state = getattr(advisory, "state", "CRUISE")
        fast = self._bend_fast(turn, t_s) if math.isfinite(t_s) else False
        if state != "CRUISE":
            detail = first_clause(getattr(advisory, "reason", ""))
            if state == "SLOW" and fast:
                detail = f"{detail}；弯道偏快" if detail else "弯道偏快"
            return Tip(HEADLINE_BY_STATE.get(state, state), detail, LEVEL_BY_STATE.get(state, "caution"))
        if fast:
            side = "左" if turn.angle_deg > 0 else "右"
            return Tip(f"{side}弯偏快，请减速",
                       f"按建议转角与车速估算横向加速度约 {self.lateral:.1f} m/s²（估计值，未经实车验证）", "caution")
        grade = getattr(turn, "grade", "") if turn is not None and turn.valid else ""
        if grade in CRUISE_BY_GRADE:
            side = "左" if turn.angle_deg > 0 else "右"
            headline, detail = CRUISE_BY_GRADE[grade]
            return Tip(headline.format(side=side), detail, "ok")
        return Tip("正常行驶", "", "ok")
