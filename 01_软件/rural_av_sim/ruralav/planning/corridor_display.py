"""行驶走廊的显示标签保持（v0.33.0）：只改界面与标注视频上的来源文字和“路面未确认”琥珀色，不改走廊几何、转角和导出。

v0.32.6 走廊来源在可见道路引导 / 路面约束运动预览 / 实测运动趋势之间逐帧切换：四段录像行驶中约 72 次/分钟，
其中 1–3 帧（≤0.19 秒）的短暂插入约 1500 次；“路面未确认”标志为真的连续段中位只有 1 帧，走廊就单帧闪成琥珀色。
几何本身很稳（直道 8–12 m 处中线逐帧横向变化中位 <0.3 cm），观感上的“走廊不稳”主要来自这些文字和颜色的闪动。

规则：显示的来源/琥珀色只在新状态连续保持 confirm_s（默认 0.25 秒，16 fps 下 4 帧）后才切换；走廊无效、
时间倒退或间隔超过 max_gap_s 时重置。每帧真实来源仍在 RoadGuidanceOutput.source / pavement_unverified，
CSV 与导出不变；display_source / display_unverified 只供界面和标注视频使用。

显示分组（v0.33.0 第二步）：只保持 0.25 秒后，可见道路引导与路面约束运动预览仍每段 0.3–0.5 秒地交替，四段录像上
标签约 25 次/分钟；单纯拉长保持（0.5 / 1 秒）会让“变弱”的消息晚到同样久（见 07_整理记录 v0.33.0 display_hold）。
界面文字因此按分组写：两者都由本帧路面支撑（前者按看见的道路，后者按本帧路面复核过的实测运动），合称
“路面确认走廊”；雨刷短时道路推算（本帧路面未确认）与实测运动趋势指引各自成组。分组同样保持 confirm_s。
逐帧细分来源仍在导出和 display_source 里，琥珀色“路面未确认”照旧单独判断。
"""
from __future__ import annotations

import math
from dataclasses import replace

DISPLAY_GROUP = {"visible_road_guidance": "pavement", "pavement_supported_motion_preview": "pavement",
                 "wiper_road_guidance": "wiper", "motion_trend_guidance": "motion", "carla_local_lane": "lane",
                 "painted_lane": "lane", "visual_fork": "pavement"}
GROUP_TEXT = {"pavement": "路面确认走廊", "wiper": "雨刷短时道路推算", "motion": "实测运动趋势指引",
              "lane": "本车道相机跟线"}


def display_group(source) -> str:
    """Group named on screen for a road-guidance source; '' for other sources."""
    return DISPLAY_GROUP.get(source, "")


def group_text(group) -> str:
    return GROUP_TEXT.get(group, "")


def validate(options: dict | None) -> dict:
    o = dict(options or {})
    enabled = o.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("road_guidance.display_filter.enabled 必须为布尔值")
    confirm = float(o.get("confirm_s", .25))
    if not 0. <= confirm <= 2.:
        raise ValueError("road_guidance.display_filter.confirm_s 必须在 [0, 2] 秒内")
    gap = float(o.get("max_gap_s", .35))
    if not 0. < gap <= 2.:
        raise ValueError("road_guidance.display_filter.max_gap_s 必须在 (0, 2] 秒内")
    return dict(enabled=enabled, confirm_s=confirm, max_gap_s=gap)


class _Hold:
    """A shown value that follows the raw value only once it has lasted confirm_s."""

    def __init__(self, confirm_s: float):
        self.confirm = confirm_s
        self.reset()

    def reset(self):
        self.shown, self.pending, self.since = None, None, None

    def update(self, value, t_s):
        if self.shown is None or self.confirm <= 0.:
            self.shown, self.pending, self.since = value, None, None
        elif value == self.shown:
            self.pending, self.since = None, None
        else:
            if value != self.pending:
                self.pending, self.since = value, t_s
            if t_s - self.since + 1e-9 >= self.confirm:
                self.shown, self.pending, self.since = value, None, None
        return self.shown


class CorridorDisplayFilter:
    """One per video; update() returns the guidance with display_source / display_unverified set."""

    def __init__(self, options: dict | None = None):
        o = validate(options)
        self.enabled = o["enabled"]
        self.max_gap = o["max_gap_s"]
        self.source = _Hold(o["confirm_s"])
        self.group = _Hold(o["confirm_s"])
        self.unverified = _Hold(o["confirm_s"])
        self.last_t = None

    def reset(self) -> None:
        self.source.reset()
        self.group.reset()
        self.unverified.reset()
        self.last_t = None

    def update(self, guidance, t_s: float, speed_mps: float = math.nan):
        if not self.enabled or guidance is None or not getattr(guidance, "enabled", False):
            return guidance
        if not guidance.valid or not math.isfinite(t_s):
            self.reset()
            return guidance
        if self.last_t is not None and not 0. <= t_s - self.last_t <= self.max_gap:
            self.reset()
        self.last_t = t_s
        shown = self.source.update(guidance.source, t_s)
        group = self.group.update(display_group(guidance.source), t_s)
        amber = self.unverified.update(bool(guidance.pavement_unverified), t_s)
        return replace(guidance, display_source=shown, display_group=group, display_unverified=bool(amber))
