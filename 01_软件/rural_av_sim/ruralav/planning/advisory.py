"""行为建议状态机：CRUISE（正常）/ SLOW（减速）/ LOST（道路依据不足）/ PASS（可绕行）/ WAIT（停车等待）/ STOP（停车）。

只是提示，不发送任何控制指令。升级（更危险）立即生效，降级需连续保持若干帧。
未标定时只用图像区域和尺度变化法 TTC，不使用米制距离。

信号灯（按直行判断；灯色含义见《道路交通安全法实施条例》第三十八条，停车位置见第五十一条）
- 红灯：依次停在停止线以外；没有停止线的，停在路口以外。程序没有识别到停止线时取人行横道近端
  （人行横道在路口范围之前，这是对“路口以外”的保守取法）；两者都没有识别到时只提示“路口以外”。
  正前方有车时停在前车后方。
- 黄灯：已越过停止线的可以继续通行，本程序不知道是否已越线，一律按“未越线应停车”提示。
- 绿灯：准许通行，不改变其他建议。
- 红灯右转（第三十八条第三款）：红灯亮时，右转弯的车辆在不妨碍被放行的车辆、行人通行的情况下可以通行。
  红色箭头灯禁止其所指方向通行（第四十条、第四十一条），所以右转箭头灯为红色时右转同样禁止；
  圆形红灯、或只有直行 / 左转箭头红灯时，右转不受红灯限制。向右转弯遇同车道前车正在等候放行信号时
  依次停车等候（第五十一条第六项）。
  程序不知道本车打算往哪走：红灯的“停车等待”按直行、左转给出，同时写明右转是否受限；
  右转信号不清或前车排队时继续停车。明确允许且已经右转时提示减速让行。
  “红灯亮时禁止右转”的标志牌不识别。

前车静止、旁边有路（perception.passing）
- 没有可用走廊且正前方近处有目标时原来一律“停车等待，前方让出后再起步”。目标一直不动、其左侧有
  经多帧确认的足够宽的空闲路面时，改为“可绕行”：不必等它让出。后方来车在画面外，须由驾驶人确认。
- 前方车辆停车排队等候或缓慢行驶时不得从两侧穿插、超越（实施条例第五十三条）；驶入空闲的相邻车道
  后依次排队不在此列。程序分不清停放与排队，文字里写明。

落石、石土堆、路面异物（perception.passing.HazardAssessor 给出大小和两侧空闲路面）
- 低矮（井盖、减速带、压扁的杂物）：减速通过。
- 小障碍物：减速，稍作避让通过；量得到一侧有整车宽的空闲路面时写明往哪边让。
- 大障碍物、旁边有路：减速绕行（“可绕行”）。
- 大障碍物且两侧空闲路面都不够一辆车通过：才建议停车。大小量不出来（没有相机地面投影）时按阻断处理。

道路依据（advisory.road_evidence）
- 一帧“有道路依据”：本帧实测的道路几何质量不低于 road.confidence.low，或者行驶走廊经本帧路面核对过。
  “近处边界出画”“近车段按可见路面延伸”等只说明路径是怎么补全的，不说明路看不清，不单独触发提示。
- 减速（道路几何置信度低）：最近 window_s 内没有道路依据的帧占到 weak_share 才提示，个别帧不提示。
- 道路依据不足：道路识别失败且没有经路面核对的走廊，连续超过 lost_stop_s。
- 车辆静止时两者都不计时（与紧急停车的计时规则一致）；车速未知时按行驶中处理。

紧急情况
- 走廊内近处有落石等静止障碍且无法从旁边通过：建议停车。
- 没有可用走廊且正前方近处有目标：停车等待；正在接近（TTC 小）时建议停车。
- 行驶中道路识别持续失败且没有可用走廊：建议停车（静止时不计时）。
"""
from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

from ..perception.occlusion import box_iou
from ..types import Advisory, Obstacle, RoadGeometry
from .braking import MAX_CAMERA_AGE_S, braking_speed
from .visual_stop import APPROACH_LIMIT_MPS, VisualStop

# PASS ranks above LOST: standing behind a vehicle hides the road, which is expected and not the thing to report.
SEVERITY = {"CRUISE": 0, "SLOW": 1, "LOST": 2, "PASS": 3, "WAIT": 4, "STOP": 5}
STATE_TEXT = {"CRUISE": "正常", "SLOW": "减速", "STOP": "停车", "LOST": "道路依据不足", "WAIT": "停车等待",
              "PASS": "可绕行"}
SIDE_TEXT = {"left": "左", "right": "右"}
CLS_TEXT = {"person": "行人", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托/电动车", "bus": "客车",
            "truck": "货车", "dog": "狗", "horse": "马", "sheep": "羊", "cow": "牛"}
ZONE_TEXT = {"far": "远区", "mid": "中区", "near": "近区", "truncated": "贴近车头"}
CLS_TEXT["roadside_object"] = "路侧设施"
CLS_TEXT.update(rock="落石", debris="石土堆", object="路面异物")
HAZARD_CLASSES = ("rock", "debris", "object")
SIGNAL_TEXT = {"red": "红灯", "yellow": "黄灯", "green": "绿灯", "unknown": "信号灯状态未知"}
STOP_SIGNAL_STATES = ("red", "yellow", "unknown")
STOP_PLACE = {"stop_line": "停止线前", "crosswalk": "人行横道前（未见停止线）", "lead_vehicle": "前车后方",
              "none": "路口以外（未识别到停止线和人行横道）"}


def stop_place_text(stop) -> str:
    """Where to stop, with the estimated distance when one is available."""
    if stop is None:
        return STOP_PLACE["none"]
    if isinstance(stop, VisualStop) and stop.kind != 'lead_vehicle':
        if stop.kind == "none":
            return stop.note
        if stop.kind == "crosswalk":
            return f"车头距人行横道近端约 {stop.distance_m:.1f} m，继续确认停止线"
        return f"车头距停止线约 {stop.distance_m:.1f} m"
    # Optional presentation for archived reports. Current camera stops
    # carry only measured image geometry and require no adapter imports.
    if stop.kind == 'stop_line' and getattr(stop, 'display_place', None):
        return stop.display_place
    text = STOP_PLACE.get(stop.kind, STOP_PLACE["none"])
    if stop.kind == "lead_vehicle":
        return f"{text}（{stop.note}）" if stop.note else text
    if getattr(stop, "reached", False):
        # The marking starts at the nearest ground the camera sees: no distance can be given any more.
        return {"stop_line": "已到停止线", "crosswalk": "已到人行横道近端（未见停止线）"}.get(stop.kind, text)+"，不再前行"
    if math.isfinite(stop.distance_m):
        text += f"，约 {stop.distance_m:.1f} m"
    return text


class StopApproach(NamedTuple):
    remaining_m: float
    throttle_limit_mps: float
    coast_only: bool


def stop_approach(signal, speed_mps, *, verified_path, moving, reaction, decel, signal_near):
    """Resolve one bumper-relative stop bound for the planner and every speed sample.

    A return value permits an existing rolling approach only. The independent
    visibility limit, path, restart interlock and other blockers still apply.
    """
    if not (0. <= reaction < math.inf and 0. < decel < math.inf
            and 0. <= moving < math.inf and 0. <= signal_near < math.inf):
        return None
    stop = getattr(signal, 'stop', None)
    tracked = isinstance(stop, VisualStop)
    # A queue target is the safe gap behind a visible vehicle. It needs a
    # rolling approach based on the braking margin, rather than the generic
    # signal-near window. The same low-speed allowance keeps an unlocated
    # visual approach from turning into an early stationary hold.
    # A distant pair can alternate between a zebra, the first resolved
    # bar and an unlocated target while coasting. Crossing the ordinary
    # rolling threshold must not latch a stop just because the label changed.
    # Keep the stricter dead band at closer ranges or during a missed vote.
    # A calibrated ground-grid measurement can take over from the
    # transverse tracker. Both require current pixels for a distant bar.
    # A held range, a single edge or an estimated crossing is insufficient.
    painted_approach = ((stop.approach and not math.isfinite(stop.coast_range_m)) if tracked
                        else (stop is not None and stop.kind == "stop_line" and signal.stop_measured))
    distant_paint = (painted_approach and math.isfinite(stop.distance_m) and math.isfinite(stop.row_v)
                     and ((stop.kind == "crosswalk" and stop.distance_m > 11.)
                          or (stop.kind == "stop_line" and stop.segment_px is not None
                              and stop.distance_m > 8.)))
    rolling_approach = bool(
        stop is not None and (stop.kind == 'lead_vehicle' or distant_paint
                              or (tracked and stop.kind == 'none' and stop.approach)))
    # Coasting down to the regulated speed can cross the ordinary 0.8 m/s
    # motion threshold. A confirmed approach gets a lower rolling threshold
    # while the actuator still requires rolling state and live speed feedback.
    # Leave a dead band above sensor noise and never re-start a stopped car.
    rolling_floor = (max(.2, .25 * moving) if rolling_approach
                     else max(.3, .5 * moving))
    if (not verified_path or not rolling_floor < speed_mps < APPROACH_LIMIT_MPS
            or stop is None or stop.reached or not signal.enabled or signal.turning
            or signal.state not in ('red', 'yellow')):
        return None
    # The braking boundary is a hard veto. Taper power earlier so rolling
    # down to a line does not alternate between full demand and a hard stop.
    brake = speed_mps*reaction + speed_mps*speed_mps/(2.*decel)
    coast = tracked and math.isfinite(stop.coast_range_m)

    def queue_distance(queue):
        fresh = signal.raw_state == signal.state and signal.observation_age_s == 0.
        missed = signal.raw_state == 'none' and 0. <= signal.observation_age_s <= .4
        age = getattr(queue, 'observation_age_s', math.inf)
        if (queue.kind != 'lead_vehicle' or queue.reached or not (fresh or missed)
                or not 0. <= age <= 1.5 or not math.isfinite(queue.distance_m)):
            return -math.inf
        return queue.distance_m - speed_mps*max(age, signal.observation_age_s)

    def bound(distance, *, bar=math.inf, floor=0.):
        guard = getattr(signal, 'queue_guard', None)
        if guard is not None:
            # Apply the sighting age on every chassis update. The floor is
            # specific to the primary cue (e.g. distant lamps), not the car.
            if not math.isfinite(distance) or distance <= floor or not guard.stop_bar_m > 0.:
                return None
            distance = min(distance, queue_distance(guard))
            bar = min(bar, guard.stop_bar_m)
            floor = 0.
        if not (math.isfinite(distance) and distance > max(floor, brake+1.5)
                and bar > max(2.65, brake+1.5)):
            return None
        # Budget another camera interval for propulsion only. The original
        # stop margin above always applies, including to new chassis data.
        span = min(distance, bar)-1.5
        cap = min(5.5/3.6, braking_speed(span, reaction+MAX_CAMERA_AGE_S, decel))
        return StopApproach(min(distance, bar), cap, coast)

    if stop.kind == 'lead_vehicle':
        # The queue gap already excludes the requested vehicle stand-off.
        return bound(queue_distance(stop), bar=getattr(stop, 'stop_bar_m', math.inf))
    if coast:
        if not stop.approach:
            return None
        yellow = (signal.state == 'yellow' and signal.raw_state in ('yellow', 'red')
                  and 0. <= signal.observation_age_s <= 1.)
        current_red = signal.state == signal.raw_state == 'red' and signal.observation_age_s == 0.
        if stop.kind == 'stop_line':
            if yellow and stop.segment_px is not None and stop.distance_m == stop.coast_range_m:
                return bound(stop.coast_range_m, floor=8.)
        elif stop.kind == 'crosswalk':
            red = current_red and math.isfinite(stop.row_v) and stop.coast_range_m <= stop.distance_m-3.6
            if (yellow or red) and max(15., stop.coast_range_m) < stop.distance_m < math.inf:
                return bound(stop.coast_range_m, floor=11.)
        elif stop.kind == 'none' and signal.state == 'red' and brake+1.5 < 8.:
            if ((current_red and stop.coast_range_m <= signal.light_distance_m < math.inf)
                    or (signal.raw_state == 'none' and 0. <= signal.observation_age_s <= .4)
                    or (stop.side_arrow_only and signal.raw_state == 'yellow'
                        and 0. < signal.observation_age_s <= .4)):
                return bound(stop.coast_range_m, floor=signal_near)
        return None
    if signal.raw_state != signal.state or signal.observation_age_s != 0.:
        return None
    if stop.kind == 'stop_line':
        if (stop.approach if tracked else signal.stop_measured):
            return bound(stop.distance_m, floor=2.65)
    elif stop.kind == 'crosswalk':
        if tracked:
            if stop.approach and stop.distance_m > 11.:
                return bound(stop.distance_m-3.6)
        elif signal.stop_measured and stop.segment_px is not None and math.isfinite(stop.row_v):
            return bound(stop.distance_m, floor=2.65)
    elif tracked and stop.approach and stop.kind == 'none':
        # The lamp pair can bound a distant approach, never locate the bar.
        return bound(signal.light_distance_m, floor=signal_near)
    return None


def can_approach_stop(signal, speed_mps, **limits):
    return stop_approach(signal, speed_mps, **limits) is not None


def weak_unconfirmed_yellow(signal) -> bool:
    """Identify a single low-score amber-shaped box without a stop target.

    The detector can briefly classify a warm roadside reflection as a yellow
    light.  It is not enough evidence to create a start veto while stopped.
    Confirmed phases, multiple candidates, a measured stop target and the
    recognizer's explicit amber-recheck flag remain conservative.
    """
    if (not getattr(signal, "enabled", False) or getattr(signal, "turning", False)
            or getattr(signal, "state", None) != "none"
            or getattr(signal, "raw_state", None) != "yellow"
            or getattr(signal, "stop", None) is not None
            or getattr(signal, "unresolved_amber", False)):
        return False
    lamps = [lamp for lamp in getattr(signal, "lamps", ())
             if getattr(lamp, "relevant", False) and getattr(lamp, "color", "off") != "off"]
    if len(lamps) != 1:
        return False
    lamp = lamps[0]
    if getattr(lamp, "color", None) != "yellow" or getattr(lamp, "shape", "unknown") != "unknown":
        return False
    try:
        x1, y1, x2, y2 = (float(value) for value in lamp.box)
        width, height = x2 - x1, y2 - y1
        score, size = float(lamp.score), float(lamp.size_px)
    except (AttributeError, TypeError, ValueError):
        return False
    return (score < .35 and 4. <= width <= 10. and 1.5*width <= height <= 2.4*width
            and 0. < size <= 1.6*width)


def _turn_only_yellow(signal) -> bool:
    """A lone turn arrow does not regulate a straight-ahead restart."""
    lamps = [lamp for lamp in getattr(signal, "lamps", ())
             if getattr(lamp, "relevant", False) and getattr(lamp, "color", None) == "yellow"]
    return bool(lamps) and all(getattr(lamp, "shape", "") in ("arrow_left", "arrow_right", "digits")
                               for lamp in lamps)


def pending_start_signal(signal, pending, *, stopped, can_release=True,
                         after_non_signal_stop=False):
    """Only a current, confirmed green can cancel a pending start veto."""
    if (not getattr(signal, "enabled", False) or getattr(signal, "turning", False)):
        return pending
    if (not pending and stopped and after_non_signal_stop
            and weak_unconfirmed_yellow(signal)):
        return False
    raw = getattr(signal, "raw_state", None)
    state = getattr(signal, "state", None)
    if stopped and raw == "yellow" and _turn_only_yellow(signal):
        return pending
    if (state == 'none' and raw == 'red' and getattr(signal, 'distant_stop_candidate', False)
            and signal.observation_age_s == 0. and signal.stop is None):
        # The recognizer retained the pixel for confirmation. A first,
        # unresolved distant pixel cannot create or cancel a start veto.
        return pending
    fresh_green = state == "green" and getattr(signal, "observation_age_s", None) == 0.
    # A conflict or an unresolved movement is a controlled stop. Missing
    # the lamp on the next exposure does not make the road uncontrolled.
    if stopped and (state in STOP_SIGNAL_STATES or raw == "red" or (raw == "yellow" and not fresh_green)):
        return True
    if can_release and state == raw == "green" and getattr(signal, "observation_age_s", None) == 0.:
        return False
    return pending


class AmberRecheck:
    """One unconfirmed yellow observation, independent of the brake phase.

    The planner and sender see different clocks and may have different vetoes.
    Both require the same independent visual evidence to dismiss a candidate.
    A missing review means only a fresh green can release the signal stop.
    """

    def __init__(self, release_frames):
        self.required = max(8, release_frames)
        self.reset()

    def reset(self):
        self.last = None
        self.count = 0
        self.region = None
        self.auxiliary = None
        self.panel_at = None

    def _separate(self, box):
        """Exclude overlap, including the padded colour crop of each detection."""
        if self.region is None:
            return False
        x, y, r, b = self.region
        left, top, right, bottom = box
        return max(left-r, x-right, top-b, y-bottom) > 4.

    def _same_auxiliary(self, box):
        return (self.auxiliary is not None and len(box) == 4
                and all(abs(a-b) <= 2. for a, b in zip(self.auxiliary, box)))

    def _surface(self, lamp):
        return (getattr(lamp, 'surface_verified', False) and lamp.color == 'off'
                and self._separate(lamp.box) and self._same_auxiliary(lamp.box))

    def _near(self, box):
        if self.region is None:
            return True
        x, y, r, b = self.region
        left, top, right, bottom = box
        pad = max(8., r-x, b-y)
        return left < r+pad and right > x-pad and top < b+pad and bottom > y-pad

    def observe(self, signal, stamp, *, first, fresh, stationary, clear, allowed):
        """Register on the candidate frame, count only later verified frames."""
        if first:
            self.reset()
        elif self.last is None:
            return False
        observed = (signal is not None and signal.enabled and not signal.turning
                    and signal.observation_age_s == 0.)
        if signal is not None and (signal.state != 'none' or signal.stop is not None or signal.stop_measured):
            self.reset()
            return False
        panel_at = getattr(signal, 'amber_panel_at', None)
        if self.panel_at is not None:
            # Only a positive remeasurement of the original pattern counts.
            # A second stop vote, a different reference or a conflict ends
            # this exception. Neither consumer inherits the other's count.
            if (not observed or not fresh or panel_at != self.panel_at or not stamp > self.last
                    or signal.raw_state not in ('none', 'unknown')
                    or (signal.raw_state == 'none' and any(l.color != 'off' for l in signal.lamps))
                    or (signal.raw_state == 'unknown' and not (len(signal.lamps) == 1
                        and signal.lamps[0].shape == 'digits' and signal.lamps[0].color == 'yellow'))):
                self.reset()
                return False
            continuous = stamp-self.last <= .4
            self.last = stamp
            if not (clear and stationary and signal.amber_panel_verified):
                self.count = 0
                return False
            self.count = self.count+1 if continuous else 1
            return allowed and self.count >= self.required
        if (first and observed and fresh and panel_at is not None and math.isfinite(panel_at)
                and signal.raw_state == 'yellow' and len(signal.lamps) == 1
                and signal.lamps[0].shape == 'arrow' and signal.lamps[0].color == 'yellow'
                and signal.lamps[0].relevant and 0. < signal.lamps[0].score < .35
                and signal.lamps[0].size_px > signal.lamps[0].box[3]-signal.lamps[0].box[1] > 0.):
            self.panel_at, self.last = panel_at, stamp
            return False
        if (first and observed and fresh and stationary and panel_at is not None and math.isfinite(panel_at)
                and signal.raw_state == 'yellow' and len(signal.lamps) == 2):
            candidate, anchor = sorted(signal.lamps, key=lambda item: item.color != 'yellow')
            if (anchor.color == 'off' and anchor.surface_verified and anchor.relevant
                    and candidate.color == 'yellow' and candidate.shape == 'unknown' and candidate.relevant
                    and .1 <= candidate.score < .35 and 0. < candidate.size_px <= candidate.box[3]-candidate.box[1]):
                self.panel_at, self.last = panel_at, stamp
                return False
        if signal is not None and signal.raw_state not in ('none', 'yellow'):
            # A countdown alone has no straight signal vote. Pause an
            # unresolved single-colour review only for a separate, weak,
            # oversized countdown. Never count it or a missing box as
            # clearance. The same footprint must be positively identified
            # as an unlit surface on every subsequent clear exposure.
            visible = [lamp for lamp in signal.lamps if lamp.relevant]
            other = visible[0] if len(visible) == 1 else None
            if (not first and observed and fresh and stamp > self.last and signal.raw_state == 'unknown'
                    and other is not None and other.color == 'yellow' and other.shape == 'digits'
                    and 0. < other.score < .35 and other.size_px >= other.box[3]-other.box[1] > 0.
                    and self._separate(other.box) and (self.auxiliary is None or self._same_auxiliary(other.box))):
                self.auxiliary = other.box
                self.last, self.count = stamp, 0
            else:
                self.reset()
            return False
        if signal is not None and signal.raw_state == 'yellow':
            lit = [l for l in signal.lamps if l.relevant and l.color != 'off']
            lamp = lit[0] if len(lit) == 1 else None
            isolated = lamp is not None and lamp.color == 'yellow' and lamp.shape == 'unknown'
            unresolved = isolated and lamp.size_px == 0.
            # A repeated, consecutive vote or a second housing can be a real
            # signal. A lone flicker in the same region after clean exposures
            # restarts the count, never shortens it.
            repeat = (self.count > 0 and unresolved and self.region is not None and self.auxiliary is None
                      and self._near(lamp.box))
            eligible = unresolved or (stationary and (not lit or (isolated and signal.unresolved_amber)))
            if fresh and observed and eligible and (first or repeat):
                self.last, self.count = stamp, 0
                self.region = lamp.box if lamp is not None else None
            else:
                self.reset()
            return False
        if (self.last is None or not fresh or not observed or not clear or stamp <= self.last
                or (self.auxiliary is not None and not any(l.relevant and self._surface(l) for l in signal.lamps))
                or any(l.relevant and (l.color != 'off' or (self._near(l.box) and not self._surface(l)))
                       for l in signal.lamps)):
            self.count = 0
            return False
        self.count = self.count + 1 if stamp - self.last <= .6 else 1
        self.last = stamp
        return allowed and self.count >= self.required


class SignalRestart:
    """One transition rule for planning and for the last check before sending.

    Each consumer advances on its own exposure clock. The sender may miss
    frames, or have an intervening brake, so it must never copy a clearance
    counter or a release from the planner.
    """

    def __init__(self, release_frames):
        self.pending = False
        self.amber = AmberRecheck(release_frames)
        self._surface = None

    def _observe_surface(self, signal, stamp, current):
        """Match a single unresolved colour to the preceding unlit footprint.

        The reference expires on the very next exposure, including a miss.
        It can identify a candidate for review but cannot count as clearance.
        """
        prior, self._surface = self._surface, None
        if (not current or self.pending or not getattr(signal, 'enabled', False) or signal.turning
                or signal.observation_age_s != 0. or signal.state != 'none' or signal.stop is not None
                or signal.stop_measured or len(signal.lamps) != 1 or not signal.lamps[0].relevant):
            return False
        lamp = signal.lamps[0]
        if signal.raw_state == 'none' and lamp.color == 'off' and lamp.surface_verified:
            self._surface = (stamp, tuple(lamp.box))
            return False
        if (prior is None or not 0. < stamp-prior[0] <= .4 or signal.raw_state != 'yellow'
                or not signal.unresolved_amber or lamp.shape != 'unknown' or lamp.color != 'yellow'
                or not 0. < lamp.score < .35):
            return False
        x, y, r, b = lamp.box
        return (r > x and lamp.size_px >= b-y > 0.
                and all(abs(a-b) <= 2. for a, b in zip(lamp.box, prior[1])))

    def require_green(self):
        self._surface = None
        self.pending = True
        self.amber.reset()

    def update(self, signal, stamp, *, stopped, fresh, can_release, stationary,
               clear, allow_amber, after_non_signal_stop=False, review=True, review_fresh=True,
               measured_stop=False):
        on_surface = self._observe_surface(signal, stamp, fresh and review and review_fresh)
        prior = self.pending
        self.pending = pending_start_signal(
            signal, prior, stopped=stopped, can_release=fresh and can_release,
            after_non_signal_stop=after_non_signal_stop)
        green_release = prior and not self.pending
        if not self.pending or not review:
            self.amber.reset()
        elif self.amber.observe(signal, stamp, first=not prior, fresh=fresh and review_fresh,
                                 stationary=stationary or (measured_stop and on_surface),
                                 clear=clear, allowed=allow_amber):
            self.pending = False
            self.amber.reset()
        return green_release


class _QueueLead(NamedTuple):
    track_id: int
    seen_at: float
    box: tuple
    lateral_m: float


class _VehicleObservation(NamedTuple):
    t: float
    lateral: float
    forward: float
    left: float
    right: float
    reliable: bool


class AdvisoryFSM:
    def __init__(self, cfg: dict):
        a = cfg["advisory"]
        self.slow_ttc, self.stop_ttc = float(a["slow_ttc_s"]), float(a["stop_ttc_s"])
        self.slow_d, self.stop_d = float(a["slow_dist_m"]), float(a["stop_dist_m"])
        self.lost_s, self.release = float(a["lost_stop_s"]), int(a["release_frames"])
        v = a.get("road_evidence") or {}
        self.evidence_enabled = bool(v.get("enabled", True))
        self.road_low = float(((cfg.get("road") or {}).get("confidence") or {}).get("low", .45))
        self.weak_window, self.weak_share = float(v.get("window_s", 1.)), float(v.get("weak_share", .75))
        s = a.get("signal") or {}
        self.signal_enabled = bool(s.get("enabled", True))
        # The visual stop/lane rules are shared by the real camera and the
        # simulator camera.  CARLA-only actor/texture handling stays outside
        # this advisory state machine.
        self.moving = float(s.get("moving_speed_mps", .8))
        self.signal_near = float(s.get("stop_within_m", 25.))
        self.signal_light_near = float(s.get("light_within_m", 60.))
        self.reaction, self.decel = float(s.get("reaction_s", 1.)), float(s.get("comfort_decel_mps2", 2.5))
        e = a.get("emergency") or {}
        self.emergency_enabled = bool(e.get("enabled", True))
        self.emergency_lost = float(e.get("lost_stop_s", 3.))
        self.ahead_d = float(e.get("ahead_stop_m", 6.))
        self.ahead_half = float(e.get("ahead_half_width_m", 1.3))
        self.vehicle_half = .5 * float((cfg.get("road_guidance") or {}).get("width_m", 1.8))
        self.block_d = float(e.get("blocked_within_m", 10.))
        self.ahead_steady = float(e.get("ahead_steady_s", .5))
        self.ahead_drift = float(e.get("ahead_max_drift_m", .6))
        self.ahead_still = float(e.get("ahead_still_s", 1.5))
        r = s.get("right_turn") or {}
        self.right_enabled = bool(r.get("enabled", True))
        self.right_rate = float(r.get("yaw_rate_deg_s", 3.))
        self.right_heading = float(r.get("heading_deg", 5.))
        self.right_heading_far = float(r.get("heading_unlocated_deg", 8.))
        self.right_window = float(r.get("window_s", 2.))
        self.right_near = float(r.get("near_stop_m", 10.))
        self.right_light = float(r.get("unlocated_light_m", 40.))
        b = a.get("bypass") or {}
        self.bypass_enabled = bool(b.get("enabled", True))
        self.bypass_still = float(b.get("blocker_still_s", 1.))
        self.reset()

    def reset(self) -> None:
        self.state, self.base_reason, self.calm, self.fail_since = "CRUISE", "", 0, None
        self.blind_since = None
        self.weak = deque()
        self.ahead_seen = {}
        self.approaching_tracks = {}
        self.still_since = None
        self.yaw = deque()
        self.release_now = False
        self.right_active = False
        self.light_memory = None
        self.restart = SignalRestart(self.release)
        self.waiting_for_green = False
        self.queue_lead = None
        self.blocker_clear_frames = self.release
        self.hazard_in_path = False
        self.last_update = None
        self.restart_candidate = None

    @property
    def start_signal_pending(self):
        return self.restart.pending

    @start_signal_pending.setter
    def start_signal_pending(self, value):
        self.restart.pending = value
        self.restart.amber.reset()

    def _right_heading(self, t: float, yaw_rate_deg_s: float) -> float:
        """Heading change to the right over the last moments, in degrees (positive = turned right)."""
        if not math.isfinite(yaw_rate_deg_s) or (self.yaw and not 0 < t-self.yaw[-1][0] <= .5):
            self.yaw.clear()
        if math.isfinite(yaw_rate_deg_s):
            self.yaw.append((t, yaw_rate_deg_s*(t-self.yaw[-1][0]) if self.yaw else 0.))
        while self.yaw and t-self.yaw[0][0] > self.right_window:
            self.yaw.popleft()
        return -sum(step for _, step in self.yaw)

    def update(self, road: RoadGeometry, obs: list[Obstacle], t: float, calibrated: bool, signal=None,
               speed_mps: float = math.nan, corridor_available: bool = True,
               yaw_rate_deg_s: float = math.nan, corridor_verified: bool = False, opening: str = "") -> Advisory:
        self.release_now = False
        light_wait = self.waiting_for_green or self.start_signal_pending
        # LiveSource timestamps start at zero. Require its next independent
        # exposure before accepting a new sequence, so a late packet cannot
        # rewind the clearance counter or release a newer signal stop.
        if self.restart_candidate is not None and not light_wait and 0. < t <= .5:
            self.last_update, self.queue_lead = self.restart_candidate
            self.calm = self.blocker_clear_frames = 0
            self.fail_since = self.blind_since = self.still_since = None
            self.ahead_seen.clear()
            self.approaching_tracks.clear()
        self.restart_candidate = None
        fresh_frame = math.isfinite(t) and (self.last_update is None or t > self.last_update)
        if fresh_frame:
            self.last_update = t
        prior_queue = self.queue_lead
        # Only a fresh approach can use the tracker's first-frame grace.
        first_exposure = fresh_frame and not self.hazard_in_path
        want, why, index, kind = self._evaluate(
            road, obs, t, calibrated, signal, speed_mps, corridor_available,
            yaw_rate_deg_s, corridor_verified, first_exposure=first_exposure)
        if fresh_frame:
            self.hazard_in_path = any(ob.in_corridor and ob.cls in HAZARD_CLASSES for ob in obs)
            crossing = self._entering_vehicle(obs, t, calibrated, speed_mps, yaw_rate_deg_s)
            if crossing is not None and SEVERITY[want] < SEVERITY['WAIT']:
                ob = obs[crossing]
                want, index, kind = 'WAIT', crossing, 'ahead'
                why = f'{CLS_TEXT[ob.cls]}#{ob.track_id} 正在横向进入车前，停车让行'
        if not fresh_frame:
            # Stale observations can raise an alarm but must not erase a
            # continuously observed queue on the active camera timeline.
            if t == 0. and self.last_update > .5:
                self.restart_candidate = (t, self.queue_lead)
            self.queue_lead = prior_queue
        if index is not None or opening or want == 'STOP':
            self.blocker_clear_frames = 0
        elif fresh_frame:
            self.blocker_clear_frames = min(self.release, self.blocker_clear_frames + 1)
        if opening and SEVERITY[want] < SEVERITY["WAIT"]:
            want, why = "WAIT", f"疑似{opening}侧路口，前方路线未确认，请人工接管"
        if self.signal_enabled:
            # A pedestrian or a side opening can interrupt a valid SLOW
            # approach. Remember the light on the actual stop decision,
            # before the lamp leaves the camera's view under braking.
            if (want in ('WAIT', 'STOP') and getattr(signal, 'enabled', False)
                    and signal.state in STOP_SIGNAL_STATES and not signal.turning):
                self.waiting_for_green = True
            if self.waiting_for_green:
                self.waiting_for_green = not (fresh_frame and self.release_now) and pending_start_signal(
                    signal, True, stopped=False, can_release=fresh_frame)
                if self.waiting_for_green and SEVERITY[want] < SEVERITY['WAIT']:
                    want, why = 'WAIT', '已按信号灯停车，等待当前画面确认绿灯'
                    index, kind = None, ''
            # A slow approach is not a new start. Never request braking on
            # the strength of a single lamp candidate while rolling.
            stopped = abs(speed_mps) <= .03
            self.restart.update(
                signal, t, stopped=stopped, fresh=fresh_frame, can_release=True, stationary=stopped,
                clear=not opening and corridor_available and (corridor_verified or road.status == 'ok'),
                allow_amber=want in ('CRUISE', 'SLOW', 'PASS') and not self.waiting_for_green)
            if stopped and self.start_signal_pending and want in ("CRUISE", "SLOW", "PASS"):
                want, why = "WAIT", "起步时检测到红黄灯，等待当前画面确认绿灯"
                index, kind = None, ""
        # Green can end a signal wait immediately. It cannot shorten the
        # clearance interval for a pedestrian, a lead or a side opening.
        released = (light_wait and not self.waiting_for_green and not self.start_signal_pending
                    and self.blocker_clear_frames >= self.release)
        if SEVERITY[want] >= SEVERITY[self.state] or (self.state == "WAIT" and released):
            self.calm = 0
        else:
            if fresh_frame:
                self.calm += 1
            # A blocker can ease from STOP to WAIT while still in the way.
            # Downgrade the emergency on time, counting only clear frames
            # toward permission to move. Keep independent road-loss advice.
            if (self.state == "STOP" and self.calm >= self.release and want in ("CRUISE", "SLOW")
                    and self.blocker_clear_frames < self.release):
                self.state, self.base_reason = "WAIT", "等待连续确认前方畅通"
                self.calm = self.blocker_clear_frames
            if self.calm < self.release:
                return Advisory(self.state, f"{self.base_reason}（等待解除 {self.calm}/{self.release}）")
        self.state, self.base_reason, self.calm = want, why, 0
        return Advisory(want, why, blocker_index=index, blocker_kind=kind)

    def _entering_vehicle(self, obs, t, calibrated, speed, yaw_rate):
        """Anticipate an inward crossing on a straight approach before corridor overlap.

        Use the same ByteTrack ID for three consecutive detector observations.
        Range drift alone can be caused by the ground fit. Require the box to
        translate inward too, including its trailing edge. No extrapolated box
        is ever published or used to clear a stop.
        """
        previous, self.approaching_tracks = self.approaching_tracks, {}
        if not (self.emergency_enabled and calibrated and self.moving < speed < math.inf
                and abs(yaw_rate) < 2.):
            return None
        nearest = None
        for i, ob in enumerate(obs):
            if (ob.cls not in ('car', 'truck', 'bus') or ob.track_id is None
                    or ob.detection_source != 'detector' or ob.observation_age_s != 0.
                    or ob.detector_box is None or ob.wiper_contact_occluded
                    or ob.distance_source != 'ground_depth_fused' or not ob.distance_valid
                    or ob.distance_borrowed or ob.distance_conflict
                    or ob.distance_status not in ('measured', 'estimated', 'low')
                    or not 0. < ob.distance_forward_m <= self.slow_d
                    or not math.isfinite(ob.distance_lateral_m)):
                continue
            left, top, right, bottom = ob.detector_box
            if not (left < right and top < bottom and all(map(math.isfinite, ob.detector_box))):
                continue
            c = _VehicleObservation(t, ob.distance_lateral_m, ob.distance_forward_m,
                                    left, right, ob.distance_status != 'low')
            history = previous.get(ob.track_id, ())
            if history and not 0. < t - history[-1].t <= .5:
                history = ()
            self.approaching_tracks[ob.track_id] = history[-1:] + (c,)
            # edge_flank describes separation now. A crossing starts outside
            # the path. It must still satisfy both metric and image motion.
            if len(history) < 2 or ob.in_corridor:
                continue
            a, b = history
            # A poor third range can corroborate two good ones but cannot
            # establish a trajectory by itself. Both sides use the same test.
            side = 1 if a.lateral > 0 else -1
            if not (a.reliable and b.reliable and a.lateral*side > b.lateral*side > c.lateral*side > 0.
                    and abs(a.lateral) > self.vehicle_half
                    and c.forward <= a.forward):
                continue
            # A crossing car can close longitudinally faster than the ego
            # vehicle. Extend the reaction distance only on three independent
            # ranges with monotonic closure and inward motion on both edges.
            closing = speed
            if c.reliable and a.forward > b.forward > c.forward and t-a.t >= .2:
                closing = max(speed, (a.forward-c.forward)/(t-a.t))
            if c.forward > self.stop_d + closing*self.reaction:
                continue
            shift = (a.lateral-c.lateral)*side
            if (shift <= self.ahead_drift or (abs(c.lateral)-self.vehicle_half)*(t-a.t) > shift*self.reaction
                    or (b.left+b.right-a.left-a.right)*side <= 0.
                    or (c.left+c.right-b.left-b.right)*side <= 0.
                    or min((c.left-a.left)*side, (c.right-a.right)*side) < .25*(a.right-a.left)):
                continue
            if nearest is None or c.forward < obs[nearest].distance_forward_m:
                nearest = i
        return nearest

    def _evaluate(self, road: RoadGeometry, obs: list[Obstacle], t: float, calibrated: bool, signal=None,
                  speed_mps: float = math.nan, corridor_available: bool = True,
                  yaw_rate_deg_s: float = math.nan, corridor_verified: bool = False, *,
                  first_exposure: bool = False) -> tuple[str, str, int | None, str]:
        known = math.isfinite(speed_mps)
        moving = known and speed_mps > self.moving
        state, reason = self._road(road, t, known and not moving, corridor_verified)
        index, kind = None, ""
        for i, ob in enumerate(obs):
            if not ob.in_corridor:
                continue
            name = f"{CLS_TEXT.get(ob.cls, ob.cls)}#{ob.track_id if ob.track_id is not None else '-'}"
            ttc = f"，TTC≈{ob.ttc_s:.1f} s" if math.isfinite(ob.ttc_s) else ""
            dist = f"，距离 {ob.x_m:.1f} m" if calibrated and math.isfinite(ob.x_m) else ""
            if calibrated and ob.cls in HAZARD_CLASSES:
                # x_m is a camera projection. It may be finite even when
                # the small contact patch cannot support a metric range.
                dist = f"，{ob.distance_text}"
            desc = f"{name} 在走廊内（{ZONE_TEXT[ob.zone]}{dist}{ttc}）"
            stop = ob.zone == "truncated" or ob.ttc_s < self.stop_ttc or (calibrated and ob.x_m < self.stop_d)
            slow = ob.zone in ("near", "mid") or ob.ttc_s < self.slow_ttc or (calibrated and ob.x_m < self.slow_d)
            cand = "STOP" if stop else "SLOW" if slow else None
            if self.emergency_enabled and ob.cls in HAZARD_CLASSES:
                if ob.zone in ("near", "truncated") or (ob.distance_valid and ob.distance_m <= self.block_d):
                    cand, desc = self._hazard(
                        ob, name, first_exposure=(first_exposure and moving and not stop
                                                 and self.state not in ("WAIT", "STOP")))
                elif stop:
                    # Further away a rock is a reason to slow down; the scale-change TTC of a small box is not
                    # a reason to stop.
                    cand = "SLOW"
                if cand == state == "SLOW" and reason.startswith("道路几何"):
                    state, reason = cand, desc      # what is lying on the road says more than a low road confidence
            if cand and SEVERITY[cand] > SEVERITY[state]:
                state, reason = cand, desc
                if state in ("STOP", "WAIT"):
                    index, kind = i, "corridor"
        if known and not moving:
            self.still_since = t if self.still_since is None else self.still_since
        else:
            self.still_since = None
        # Standing still for a while: nothing ahead is being closed on by this vehicle.
        standing = self.still_since is not None and t-self.still_since >= self.ahead_still
        ahead = (self._ahead(obs, t, standing, known and not moving, at_rest=abs(speed_mps) <= .03)
                 if self.emergency_enabled and not corridor_available else None)
        if self.emergency_enabled and corridor_available:
            ahead = self._close_blocker(obs, t)
        else:
            self.queue_lead = None
        heading = self._right_heading(t, yaw_rate_deg_s)
        turning_right = (self.right_enabled and moving and math.isfinite(yaw_rate_deg_s)
                         and -yaw_rate_deg_s >= self.right_rate, heading)
        bypass = ahead[2] if ahead is not None else ""
        cand = (self._signal(signal, speed_mps, known, moving, turning_right, bypass, t,
                             verified_path=calibrated and corridor_available and corridor_verified)
                if self.signal_enabled else None)
        if cand and (SEVERITY[cand[0]] > SEVERITY[state] or (cand[0] == state == "SLOW" and reason.startswith("道路几何"))):
            # At equal severity the red light is the more useful thing to tell the driver than a low road confidence.
            state, reason = cand
            index, kind = None, ""
        if self.emergency_enabled:
            if ahead and ahead[0] == state == 'WAIT':
                # Both stops apply even if the displayed reason is a lamp.
                index, kind = ahead[3], 'ahead'
            if ahead and SEVERITY[ahead[0]] > SEVERITY[state]:
                state, reason = ahead[:2]
                if state in ("STOP", "WAIT"):
                    index, kind = ahead[3], "ahead"
            # Time driven blind: failed road recognition with no corridor, counted only while moving
            # (standing behind a vehicle that hides the road is not an emergency).
            if moving and not corridor_available and road.status == "fail":
                self.blind_since = t if self.blind_since is None else self.blind_since
                if t-self.blind_since >= self.emergency_lost and SEVERITY["STOP"] > SEVERITY[state]:
                    state, index, kind = "STOP", None, ""
                    reason = (f"行驶中道路识别已连续失败 {t-self.blind_since:.1f} s 且没有可用行驶走廊，"
                              f"建议停车：{road.reason}")
            else:
                self.blind_since = None
        return state, reason, index, kind

    def _road(self, road: RoadGeometry, t: float, stopped: bool, corridor_verified: bool) -> tuple[str, str]:
        """Advice from the road evidence alone."""
        if not self.evidence_enabled:
            if road.status == "fail":
                self.fail_since = t if self.fail_since is None else self.fail_since
                if t - self.fail_since >= self.lost_s:
                    return "LOST", f"已持续 {t - self.fail_since:.1f} s：{road.reason}"
                return "CRUISE", ""
            self.fail_since = None
            if road.status in ("low", "hold"):
                return "SLOW", f"道路几何置信度低（{road.confidence:.2f}）"
            return "CRUISE", ""
        # The status ``low`` also marks a path completed where the verges are outside the image. What
        # counts here is what this frame measured, or a corridor that was checked on this frame's pavement.
        measured = road.status == "ok" or (road.status == "low" and road.measured_confidence >= self.road_low)
        weak = not (measured or corridor_verified or stopped)
        if weak and road.status == "fail":
            self.fail_since = t if self.fail_since is None else self.fail_since
        else:
            self.fail_since = None
        if self.weak and not 0. < t-self.weak[-1][0] <= .5:
            self.weak.clear()               # frames further apart are not one sequence of observations
        self.weak.append((t, weak))
        while t-self.weak[0][0] > self.weak_window:
            self.weak.popleft()
        if self.fail_since is not None and t-self.fail_since >= self.lost_s:
            return "LOST", f"已持续 {t-self.fail_since:.1f} s：{road.reason}"
        if (t-self.weak[0][0] >= .75*self.weak_window
                and sum(flag for _, flag in self.weak) >= self.weak_share*len(self.weak)):
            return "SLOW", f"道路几何置信度低（{road.confidence:.2f}）"
        return "CRUISE", ""

    def _hazard(self, ob, name: str, *, first_exposure: bool = False) -> tuple[str, str]:
        """Advice for a rock, debris or object close ahead: drive over, pass beside, or (only then) stop."""
        kind = getattr(ob, "clear_kind", "")
        where = f"{ZONE_TEXT[ob.zone]}，{ob.distance_text}"
        wide = f"占路约 {ob.size_width_m:.1f} m" if math.isfinite(ob.size_width_m) else ""
        if kind == "low":
            if ob.clear_note:
                return "SLOW", f"{name}（{where}）：{ob.clear_note}，减速通过"
            return "SLOW", (f"{name}低矮（{where}；高不超过约 {ob.size_height_m:.2f} m，{wide}）："
                            "减速通过，不必停车")
        if kind == "small" and not ob.pass_side:
            return "SLOW", (f"{name}较小（{where}；{wide}，高不超过约 {ob.size_height_m:.1f} m）："
                            "减速，稍作避让通过，不必停车")
        if kind in ("small", "bypass"):
            s = SIDE_TEXT[ob.pass_side]
            free = f"{s}侧约 {ob.pass_width_m:.1f} m 宽的路面空闲"
            care = "，注意对向来车" if ob.pass_side == "left" else "，注意路边"
            if kind == "small":
                return "SLOW", f"{name}较小（{where}；{wide}），{free}：减速，稍向{s}避让通过{care}"
            return "PASS", f"{name}挡在前方（{where}；{wide}），{free}：减速，从{s}侧绕行{care}"
        if kind == "pending":
            return "SLOW", f"{name}在前方（{where}）：减速接近，正在判断能否通过"
        # An ID-less detection isn't necessarily new. Never renew this grace
        # on every frame, on a truncated box, or when restarting from rest.
        if (first_exposure and not kind and ob.track_id is None
                and ob.observation_age_s == 0. and ob.detection_source == "detector"
                and ob.zone in ("near", "mid") and not ob.distance_conflict
                and not ob.distance_borrowed and not ob.wiper_contact_occluded
                and not (ob.distance_valid and ob.distance_forward_m <= self.stop_d)):
            return "SLOW", f"{name}在前方（{where}）：减速接近，正在确认障碍物"
        if kind == "blocked":
            note = f"（{ob.clear_note}）" if ob.clear_note else ""
            return "STOP", f"道路被{name}阻挡（{where}；{wide}），两侧空闲路面都不够一辆车通过{note}：建议停车"
        # Size and side space could not be measured at all: the old, cautious rule.
        return "STOP", f"道路被{name}阻挡，无法直接通行（{where}）"

    def _light_distance(self, signal, speed_mps: float, t: float) -> tuple[float, bool]:
        """(distance to the lights in metres, whether it is carried over from an earlier estimate).

        The lamp-size estimate ends a moment before the held light state does. The lights are then still
        where they were, less the distance driven since; only lights whose distance was never estimated
        are unknown.
        """
        measured = signal.light_distance_m
        if math.isfinite(measured):
            self.light_memory = (t, measured)
            return measured, False
        if self.light_memory is None:
            return math.nan, False
        seen, distance = self.light_memory
        if not 0. <= t-seen <= .5:
            self.light_memory = None            # frames further apart are not one approach
            return math.nan, False
        if math.isfinite(speed_mps):
            distance = max(distance-max(speed_mps, 0.)*(t-seen), 0.)
        self.light_memory = (t, distance)
        return distance, True

    def _signal(self, signal, speed_mps, known, moving, turning_right=(False, 0.), bypass="", t=math.nan,
                *, verified_path=False):
        if signal is None or not getattr(signal, "enabled", False) or signal.state not in STOP_SIGNAL_STATES:
            self.right_active = False
            self.light_memory = None
            return None
        light, carried = self._light_distance(signal, speed_mps, t)
        stop = signal.stop
        place = stop_place_text(stop)
        if getattr(signal, 'queue_guard', None) is not None:
            place += '，侧前方车辆车道待确认，保留制动距离'
        name = SIGNAL_TEXT.get(signal.state, "信号灯状态未知")
        if signal.state == "unknown":
            self.right_active = False
            return 'WAIT', f'信号灯状态未知，停车等待确认（{place}）'
        if can_approach_stop(signal, speed_mps, verified_path=verified_path, moving=self.moving,
                             reaction=self.reaction, decel=self.decel, signal_near=self.signal_near):
            self.right_active = False
            if isinstance(stop, VisualStop) or stop.kind == 'none':
                return 'SLOW', f'前方{name}，低速接近，{place}'
            return 'SLOW', f'前方{name}，低速接近，准备在{place}停车'
        if isinstance(stop, VisualStop) or getattr(signal, 'queue_guard', None) is not None:
            self.right_active = False
            return 'WAIT', f'{name}，停车等待，{place}'
        braking = speed_mps*self.reaction+speed_mps*speed_mps/(2.*self.decel) if moving else math.inf
        rule = "" if signal.state == "red" else "（未越过停止线应停车）"
        right = getattr(signal, "right_turn", "") if signal.state == "red" and self.right_enabled else ""
        located = stop is not None and stop.kind in ("stop_line", "crosswalk") and (
            getattr(stop, "reached", False) or stop.distance_m <= self.right_near)
        # A lane change also swings the heading to the right: near a located stop position a smaller
        # swing is taken as the turn; once taken, it holds until the heading swings back.
        need = self.right_heading if located else self.right_heading_far
        # Far from the lights the road itself may bend to the right: that is not the turn at the junction.
        close = located or (math.isfinite(light) and light <= self.right_light)
        self.right_active = bool(right and moving and close and (
            (turning_right[0] and turning_right[1] >= need) or (self.right_active and turning_right[1] >= .5*need)))
        if self.right_active:
            # The vehicle is already turning right at the junction: the red light is not what stops it.
            if right == "prohibited":
                return "WAIT", "右转箭头红灯：禁止右转，停车等待"
            if right != "allowed" or (stop is not None and stop.kind == "lead_vehicle"):
                return "WAIT", f"红灯右转待确认，依次停车等待，{place}"
            self.release_now = True
            return "SLOW", "红灯右转（未见右转红色箭头灯）：减速，让行被放行的车辆和行人后通行"
        turn = {"allowed": "；右转不受此红灯限制，不妨碍被放行的车辆、行人时可通行",
                "prohibited": "；右转箭头红灯，右转同样禁止",
                "unknown": "；右转须先确认没有右转箭头红灯，再让行通行"}.get(right, "")
        if right in ("allowed", "unknown") and stop is not None and stop.kind == "lead_vehicle":
            turn += "（同车道前车在等候放行信号时依次等候）"
        if bypass and stop is not None and stop.kind == "lead_vehicle":
            turn += f"；{bypass}"
        if not moving:
            tail = "绿灯亮起后通行" if known else "按直行判断"
            return "WAIT", f"{name}{rule}：停车等待，{tail}；停车位置：{place}{turn}"
        distance = stop.distance_m if stop is not None and stop.kind != "none" else math.nan
        if math.isfinite(distance):
            near = distance <= max(self.signal_near, braking)
        elif math.isfinite(light):
            near = light <= max(self.signal_light_near, braking)
        else:
            near = True                         # no distance was ever estimated for these lights
        if near:
            if stop is not None and getattr(stop, "reached", False):
                return "WAIT", f"{name}{rule}：{place}，停车等待{turn}"
            return "WAIT", f"{name}{rule}：在{place}停车等待{turn}"
        basis = "按此前的灯径估算和已行驶距离推算" if carried else "按灯径估算"
        far = f"，信号灯约 {light:.0f} m（{basis}）" if math.isfinite(light) else ""
        return "SLOW", f"前方{name}{rule}{far}：减速，准备在{place}停车{turn}"

    def _close_blocker(self, obs, t):
        """A visible corridor may end just short of a vehicle or crossing pedestrian."""
        previous, self.queue_lead = self.queue_lead, None
        nearest = None
        for i, ob in enumerate(obs):
            if ob.cls not in ("car", "truck", "bus", "person", "bicycle", "motorcycle"):
                continue
            if not ob.in_corridor and (ob.lane_outside or ob.edge_flank):
                continue
            if (ob.detection_source != "detector" or ob.observation_age_s != 0.
                    or not ob.distance_valid or ob.distance_borrowed or ob.wiper_contact_occluded):
                continue
            # Only agreeing depth and ground observations can start a queue.
            # A weak range can sustain it while both the current detection and
            # the tracked box still cover the same close, central vehicle.
            vehicle = ob.cls in ("car", "truck", "bus")
            fused = ob.distance_source == "ground_depth_fused" and not ob.distance_conflict
            if not (fused and ob.distance_status in ("estimated", "measured")):
                conflict = (ob.distance_conflict and ob.distance_status == "conflict"
                            and ob.distance_target == "ground_contact" and ob.distance_source in (
                                "ground_calibrated", "height_prior", "metric3d", "ground_depth_fused"))
                if not (conflict or (fused and ob.distance_status == "low")):
                    continue
                if not (vehicle and previous is not None and ob.track_id == previous.track_id
                        and 0. < t - previous.seen_at <= .5
                        and abs(ob.distance_lateral_m) <= self.vehicle_half
                        and abs(ob.distance_lateral_m - previous.lateral_m) <= self.ahead_drift
                        and ob.detector_box is not None and box_iou(ob.detector_box, ob.box) >= .6
                        and box_iou(ob.detector_box, previous.box) >= .6 and box_iou(ob.box, previous.box) >= .6):
                    continue
            # Use the broader crossing band for people. A parked two-wheeler
            # can project close in depth while the contact is well outside.
            half = self.ahead_half
            if ob.cls != "person" and not ob.in_corridor:
                if vehicle or abs(ob.y_m) > self.ahead_half:
                    half = min(half, self.vehicle_half)
            if (0. < ob.distance_forward_m <= self.stop_d and abs(ob.distance_lateral_m) <= half
                    and (nearest is None or ob.distance_forward_m < nearest.distance_forward_m)):
                nearest, index = ob, i
        if nearest is None:
            return None
        if nearest.cls in ('car', 'truck', 'bus') and nearest.track_id is not None:
            # A conflict confirms visibility only. Keep comparing with the
            # last fused position so a series of overlapping boxes cannot drift
            # sideways and pass the stop on to an adjacent vehicle.
            if nearest.distance_conflict:
                self.queue_lead = previous._replace(seen_at=t)
            else:
                self.queue_lead = _QueueLead(nearest.track_id, t, tuple(nearest.box), nearest.distance_lateral_m)
        name = f"{CLS_TEXT[nearest.cls]}#{nearest.track_id if nearest.track_id is not None else '-'}"
        return "WAIT", f"正前方{name}{nearest.distance_text}，停车等待，前方让出后再起步", "", index

    def _ahead(self, obs, t: float = 0., standing: bool = False, stopped: bool = False, *, at_rest=False):
        """(state, reason, red-light note, index) for the nearest object straight ahead, or None."""
        best = None
        present = {}
        for i, ob in enumerate(obs):
            # Current corridor overlap always outranks a flank label.
            if not ob.in_corridor and (getattr(ob, "lane_outside", False) or getattr(ob, "edge_flank", False)):
                continue
            if ob.cls in HAZARD_CLASSES and (not ob.distance_valid or getattr(ob, "clear_kind", "") == "low"):
                continue                    # nothing to wait for behind something that can be driven over
            # While reacquiring at rest, an adjacent car outside the body
            # need not prevent starting. In motion (or at unknown speed),
            # without a corridor keep the full crossing buffer for vehicles.
            half = self.ahead_half
            if ob.cls != "person" and not ob.in_corridor:
                vehicle = ob.cls in ("car", "truck", "bus")
                if (vehicle and at_rest) or (not vehicle and abs(ob.y_m) > self.ahead_half):
                    half = min(half, self.vehicle_half)
            if (ob.distance_valid and math.isfinite(ob.distance_lateral_m) and math.isfinite(ob.distance_forward_m)
                    and abs(ob.distance_lateral_m) <= half and 0 < ob.distance_forward_m <= self.ahead_d):
                if ob.track_id is not None:
                    present[ob.track_id] = self.ahead_seen.get(ob.track_id, (t, float(ob.distance_lateral_m)))
                if best is None or ob.distance_forward_m < best.distance_forward_m:
                    best, best_index = ob, i
        self.ahead_seen = present
        if best is None:
            return None
        name = f"{CLS_TEXT.get(best.cls, best.cls)}#{best.track_id if best.track_id is not None else '-'}"
        if best.cls in HAZARD_CLASSES:
            return (*self._hazard(best, name), "", best_index)      # it will not move away: pass it or stop, never "wait"
        # A vehicle crossing in front grows in the image without being closed on: the scale-change TTC
        # counts only for a target that has stayed straight ahead without moving sideways.
        since, lateral = self.ahead_seen.get(best.track_id, (t, math.nan))
        steady = t-since >= self.ahead_steady and abs(best.distance_lateral_m-lateral) <= self.ahead_drift
        if best.ttc_s < self.slow_ttc and steady and not standing:
            # Closing on it: the scale-change TTC does not depend on the lagging OSD speed.
            return "STOP", (f"正前方{name}{best.distance_text}且正在接近（TTC≈{best.ttc_s:.1f} s），"
                            "当前没有可用行驶走廊：建议停车"), "", best_index
        side = getattr(best, "pass_side", "")
        if self.bypass_enabled and stopped and side and t-since >= self.bypass_still \
                and abs(best.distance_lateral_m-lateral) <= self.ahead_drift:
            # The object has not moved and the road beside it is free: there is nothing to wait for.
            s, width = SIDE_TEXT[side], best.pass_width_m
            free = f"其{s}侧约 {width:.1f} m 宽的路面空闲"
            return "PASS", (f"正前方{name}{best.distance_text}未动，{free}：不必等它让出，"
                            f"确认{s}后方无来车后可向{s}绕行起步（前车若在排队等候，驶入相邻车道后依次排队）"), \
                f"前车{free}，可变道前行后在路口前依次停车", best_index
        return "WAIT", f"正前方{name}{best.distance_text}：停车等待，前方让出后再起步", "", best_index
