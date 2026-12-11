"""转向提示分级（v0.33.0）：按方向盘建议角的大小说“保持直行 / 向左微调 / 向左缓转 / 向左转弯 / 向左急转”。

v0.32.6 及以前，只要显示角不为零就写“左转 / 右转”（轻弯写“轻微左转”）。方向盘打 3–10° 是车道内的小修正，
叫“左转”既别扭，也让人以为直路上报了转弯：四段录像里原车没转（不到 5°）的 28 段显示里，24 段峰值不到 10°。

分级只改文字和颜色，不改显示角、不改车辆跟的角度，也不改导出里的 direction（left/straight/right）。
- 门限（方向盘角，度，默认 5 / 15 / 45 / 120）：不到 5° 保持直行，5–15° 微调，15–45° 缓转，45–120° 转弯，
  120° 以上急转。转向比 15:1 时分别约合前轮 0.3 / 1 / 3 / 8°。门限是按常见说法取的，没有用录像调过。
- 迟滞：角度超过门限的 up_margin 倍（默认 1.3）立即升级；刚过门限要持续 up_hold_s（默认 0.3 秒）才升级。
  降级要角度低于门限的 release_ratio（默认 0.8）并持续 hold_s（默认 0.5 秒）。四段录像上 1 秒内跳回原文字
  的次数从 15 次（只有降级迟滞）降到 3 次（v0.32.6 旧文字 5 次），见 07_整理记录 v0.33.0 wording_eval。
- 左右：取显示角的符号。换向要先经过“保持直行”（显示角是连续的，过零时必然低于 5°）。
"""
from __future__ import annotations

import math

GRADES = ("straight", "slight", "gentle", "turn", "sharp")
GRADE_TEXT = {"straight": "保持直行", "slight": "向{side}微调", "gentle": "向{side}缓转",
              "turn": "向{side}转弯", "sharp": "向{side}急转"}
# 驾驶员能看懂的一句话说明，界面在转向文字下方显示。
GRADE_HINT = {"straight": "方向盘基本回正", "slight": "车道内小幅修正", "gentle": "缓弯，轻打方向",
              "turn": "弯道，适当打方向", "sharp": "急弯或路口转向，大幅打方向"}
DEFAULT_THRESHOLDS = (5., 15., 45., 120.)


def grade_text(grade: str, angle_deg: float) -> str:
    """Wording of a grade; the side comes from the sign of the angle (left positive)."""
    if grade not in GRADE_TEXT:
        return ""
    side = "左" if math.isfinite(angle_deg) and angle_deg > 0 else "右"
    return GRADE_TEXT[grade].format(side=side)


def validate(options: dict | None) -> dict:
    """Checked copy of steering_wheel.wording; raises ValueError with a readable message."""
    o = dict(options or {})
    if not isinstance(o.get("enabled", True), bool):
        raise ValueError("steering_wheel.wording.enabled 必须为布尔值")
    thresholds = o.get("thresholds_deg", list(DEFAULT_THRESHOLDS))
    try:
        thresholds = [float(x) for x in thresholds]
    except (TypeError, ValueError):
        raise ValueError("steering_wheel.wording.thresholds_deg 必须是 4 个数") from None
    if (len(thresholds) != 4 or not all(math.isfinite(x) and x > 0 for x in thresholds)
            or any(b <= a for a, b in zip(thresholds, thresholds[1:]))):
        raise ValueError("steering_wheel.wording.thresholds_deg 必须是 4 个递增的正数（微调/缓转/转弯/急转的起点，度）")
    ratio, hold = float(o.get("release_ratio", .8)), float(o.get("hold_s", .5))
    up_hold, up_margin = float(o.get("up_hold_s", .3)), float(o.get("up_margin", 1.3))
    if not 0. < ratio <= 1.:
        raise ValueError("steering_wheel.wording.release_ratio 必须在 (0, 1] 内")
    if not 0. <= hold <= 3.:
        raise ValueError("steering_wheel.wording.hold_s 必须在 [0, 3] 秒内")
    if not 0. <= up_hold <= 1.:
        raise ValueError("steering_wheel.wording.up_hold_s 必须在 [0, 1] 秒内")
    if not 1. <= up_margin <= 3.:
        raise ValueError("steering_wheel.wording.up_margin 必须在 [1, 3] 内")
    return dict(enabled=bool(o.get("enabled", True)), thresholds_deg=thresholds, release_ratio=ratio, hold_s=hold,
                up_hold_s=up_hold, up_margin=up_margin)


class TurnWording:
    """Grade of the displayed steering-wheel angle with hysteresis; one instance per video."""

    def __init__(self, options: dict | None = None):
        o = validate(options)
        self.enabled = o["enabled"]
        self.thresholds = o["thresholds_deg"]
        self.release_ratio = o["release_ratio"]
        self.hold = o["hold_s"]
        self.up_hold = o["up_hold_s"]
        self.up_margin = o["up_margin"]
        self.max_gap = .35
        self.reset()

    def reset(self) -> None:
        self.level, self.lower_since, self.last_t = None, None, None
        self.higher_since = None

    def _level(self, size: float, scale: float = 1.) -> int:
        return sum(size >= threshold*scale for threshold in self.thresholds)

    def update(self, angle_deg: float, t_s: float, valid: bool = True) -> str:
        """Grade name for this frame, or '' when there is no angle (the caller keeps its own text then)."""
        if not self.enabled:
            return ""
        if not valid or not math.isfinite(angle_deg) or not math.isfinite(t_s):
            self.reset()
            return ""
        if self.last_t is not None and not 0. < t_s-self.last_t <= self.max_gap:
            if t_s != self.last_t:
                self.reset()                # a seek or a gap: start from this frame
        size = abs(angle_deg)
        wanted = self._level(size)
        if self.level is None or wanted == self.level:
            self.level, self.lower_since, self.higher_since = wanted, None, None
        elif wanted > self.level:
            self.lower_since = None
            # Up at once when clearly past the threshold; a borderline crossing must last up_hold_s.
            clear = self._level(size, self.up_margin)
            if self.higher_since is None:
                self.higher_since = t_s
            if self.up_hold <= 0. or t_s - self.higher_since + 1e-9 >= self.up_hold:
                self.level, self.higher_since = wanted, None
            elif clear > self.level:
                self.level = min(clear, wanted)
                self.higher_since = None if self.level == wanted else self.higher_since
        else:
            self.higher_since = None
            # Down only once the angle is clearly below the current grade and has stayed there.
            released = self._level(size, self.release_ratio)
            if released < self.level:
                if self.lower_since is None:
                    self.lower_since = t_s
                if t_s-self.lower_since+1e-9 >= self.hold:
                    self.level, self.lower_since = max(wanted, released), None
            else:
                self.lower_since = None
        self.last_t = t_s
        return GRADES[self.level]
