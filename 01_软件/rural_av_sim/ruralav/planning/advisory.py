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
  本车在停车位置附近已经向右转起来、且没有右转箭头红灯时，立即改为“减速，让行后通行”。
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

from ..types import Advisory, Obstacle, RoadGeometry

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
SIGNAL_TEXT = {"red": "红灯", "yellow": "黄灯", "green": "绿灯"}
STOP_PLACE = {"stop_line": "停止线前", "crosswalk": "人行横道前（未见停止线）", "lead_vehicle": "前车后方",
              "none": "路口以外（未识别到停止线和人行横道）"}


def stop_place_text(stop) -> str:
    """Where to stop, with the estimated distance when one is available."""
    if stop is None:
        return STOP_PLACE["none"]
    text = STOP_PLACE.get(stop.kind, STOP_PLACE["none"])
    if stop.kind == "lead_vehicle":
        return f"{text}（{stop.note}）" if stop.note else text
    if getattr(stop, "reached", False):
        # The marking starts at the nearest ground the camera sees: no distance can be given any more.
        return {"stop_line": "已到停止线", "crosswalk": "已到人行横道近端（未见停止线）"}.get(stop.kind, text)+"，不再前行"
    if math.isfinite(stop.distance_m):
        text += f"，约 {stop.distance_m:.1f} m"
    return text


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
        self.moving = float(s.get("moving_speed_mps", .8))
        self.signal_near = float(s.get("stop_within_m", 25.))
        self.signal_light_near = float(s.get("light_within_m", 60.))
        self.reaction, self.decel = float(s.get("reaction_s", 1.)), float(s.get("comfort_decel_mps2", 2.5))
        e = a.get("emergency") or {}
        self.emergency_enabled = bool(e.get("enabled", True))
        self.emergency_lost = float(e.get("lost_stop_s", 3.))
        self.ahead_d = float(e.get("ahead_stop_m", 6.))
        self.ahead_half = float(e.get("ahead_half_width_m", 1.3))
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
        self.still_since = None
        self.yaw = deque()
        self.release_now = False
        self.right_active = False
        self.light_memory = None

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
               yaw_rate_deg_s: float = math.nan, corridor_verified: bool = False) -> Advisory:
        self.release_now = False
        want, why = self._evaluate(road, obs, t, calibrated, signal, speed_mps, corridor_available, yaw_rate_deg_s,
                                   corridor_verified)
        green = signal is not None and getattr(signal, "state", "none") == "green"
        if SEVERITY[want] >= SEVERITY[self.state] or (self.state == "WAIT" and (green or self.release_now)):
            # A confirmed green, or a right turn the red light does not forbid, ends the wait at once;
            # everything else is released after a quiet period.
            self.state, self.base_reason, self.calm = want, why, 0
            return Advisory(self.state, self.base_reason)
        self.calm += 1
        if self.calm >= self.release:
            self.state, self.base_reason, self.calm = want, why, 0
            return Advisory(self.state, self.base_reason)
        return Advisory(self.state, f"{self.base_reason}（等待解除 {self.calm}/{self.release}）")

    def _evaluate(self, road: RoadGeometry, obs: list[Obstacle], t: float, calibrated: bool, signal=None,
                  speed_mps: float = math.nan, corridor_available: bool = True,
                  yaw_rate_deg_s: float = math.nan, corridor_verified: bool = False) -> tuple[str, str]:
        known = math.isfinite(speed_mps)
        moving = known and speed_mps > self.moving
        state, reason = self._road(road, t, known and not moving, corridor_verified)
        for ob in obs:
            if not ob.in_corridor:
                continue
            name = f"{CLS_TEXT.get(ob.cls, ob.cls)}#{ob.track_id if ob.track_id is not None else '-'}"
            ttc = f"，TTC≈{ob.ttc_s:.1f} s" if math.isfinite(ob.ttc_s) else ""
            dist = f"，距离 {ob.x_m:.1f} m" if calibrated and math.isfinite(ob.x_m) else ""
            desc = f"{name} 在走廊内（{ZONE_TEXT[ob.zone]}{dist}{ttc}）"
            stop = ob.zone == "truncated" or ob.ttc_s < self.stop_ttc or (calibrated and ob.x_m < self.stop_d)
            slow = ob.zone in ("near", "mid") or ob.ttc_s < self.slow_ttc or (calibrated and ob.x_m < self.slow_d)
            cand = "STOP" if stop else "SLOW" if slow else None
            if self.emergency_enabled and ob.cls in HAZARD_CLASSES:
                if ob.zone in ("near", "truncated") or (ob.distance_valid and ob.distance_m <= self.block_d):
                    cand, desc = self._hazard(ob, name)
                elif stop:
                    # Further away a rock is a reason to slow down; the scale-change TTC of a small box is not
                    # a reason to stop.
                    cand = "SLOW"
                if cand == state == "SLOW" and reason.startswith("道路几何"):
                    state, reason = cand, desc      # what is lying on the road says more than a low road confidence
            if cand and SEVERITY[cand] > SEVERITY[state]:
                state, reason = cand, desc
        if known and not moving:
            self.still_since = t if self.still_since is None else self.still_since
        else:
            self.still_since = None
        # Standing still for a while: nothing ahead is being closed on by this vehicle.
        standing = self.still_since is not None and t-self.still_since >= self.ahead_still
        ahead = (self._ahead(obs, t, standing, known and not moving)
                 if self.emergency_enabled and not corridor_available else None)
        heading = self._right_heading(t, yaw_rate_deg_s)
        turning_right = (self.right_enabled and moving and math.isfinite(yaw_rate_deg_s)
                         and -yaw_rate_deg_s >= self.right_rate, heading)
        bypass = ahead[2] if ahead is not None else ""
        cand = (self._signal(signal, speed_mps, known, moving, turning_right, bypass, t)
                if self.signal_enabled else None)
        if cand and (SEVERITY[cand[0]] > SEVERITY[state] or (cand[0] == state == "SLOW" and reason.startswith("道路几何"))):
            # At equal severity the red light is the more useful thing to tell the driver than a low road confidence.
            state, reason = cand
        if self.emergency_enabled:
            if ahead and SEVERITY[ahead[0]] > SEVERITY[state]:
                state, reason = ahead[:2]
            # Time driven blind: failed road recognition with no corridor, counted only while moving
            # (standing behind a vehicle that hides the road is not an emergency).
            if moving and not corridor_available and road.status == "fail":
                self.blind_since = t if self.blind_since is None else self.blind_since
                if t-self.blind_since >= self.emergency_lost and SEVERITY["STOP"] > SEVERITY[state]:
                    state = "STOP"
                    reason = (f"行驶中道路识别已连续失败 {t-self.blind_since:.1f} s 且没有可用行驶走廊，"
                              f"建议停车：{road.reason}")
            else:
                self.blind_since = None
        return state, reason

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

    def _hazard(self, ob, name: str) -> tuple[str, str]:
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

    def _signal(self, signal, speed_mps, known, moving, turning_right=(False, 0.), bypass="", t=math.nan):
        if signal is None or not getattr(signal, "enabled", False) or signal.state not in ("red", "yellow"):
            self.right_active = False
            self.light_memory = None
            return None
        light, carried = self._light_distance(signal, speed_mps, t)
        stop = signal.stop
        place = stop_place_text(stop)
        name = SIGNAL_TEXT[signal.state]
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
            self.release_now = True
            basis = "未见右转红色箭头灯" if right == "allowed" else "灯形未看清，请确认没有右转箭头红灯"
            return "SLOW", f"红灯右转（{basis}）：减速，让行被放行的车辆和行人后通行"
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
        braking = speed_mps*self.reaction+speed_mps*speed_mps/(2.*self.decel)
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

    def _ahead(self, obs, t: float = 0., standing: bool = False, stopped: bool = False):
        """(state, reason, note for a red-light wait) for the nearest object straight ahead, or None."""
        best = None
        present = {}
        for ob in obs:
            if ob.cls in HAZARD_CLASSES and (not ob.distance_valid or getattr(ob, "clear_kind", "") == "low"):
                continue                    # nothing to wait for behind something that can be driven over
            if (ob.distance_valid and math.isfinite(ob.distance_lateral_m) and math.isfinite(ob.distance_forward_m)
                    and abs(ob.distance_lateral_m) <= self.ahead_half and 0 < ob.distance_forward_m <= self.ahead_d):
                if ob.track_id is not None:
                    present[ob.track_id] = self.ahead_seen.get(ob.track_id, (t, float(ob.distance_lateral_m)))
                if best is None or ob.distance_forward_m < best.distance_forward_m:
                    best = ob
        self.ahead_seen = present
        if best is None:
            return None
        name = f"{CLS_TEXT.get(best.cls, best.cls)}#{best.track_id if best.track_id is not None else '-'}"
        if best.cls in HAZARD_CLASSES:
            return (*self._hazard(best, name), "")      # it will not move away: pass it or stop, never "wait"
        # A vehicle crossing in front grows in the image without being closed on: the scale-change TTC
        # counts only for a target that has stayed straight ahead without moving sideways.
        since, lateral = self.ahead_seen.get(best.track_id, (t, math.nan))
        steady = t-since >= self.ahead_steady and abs(best.distance_lateral_m-lateral) <= self.ahead_drift
        if best.ttc_s < self.slow_ttc and steady and not standing:
            # Closing on it: the scale-change TTC does not depend on the lagging OSD speed.
            return "STOP", (f"正前方{name}{best.distance_text}且正在接近（TTC≈{best.ttc_s:.1f} s），"
                            "当前没有可用行驶走廊：建议停车"), ""
        side = getattr(best, "pass_side", "")
        if self.bypass_enabled and stopped and side and t-since >= self.bypass_still \
                and abs(best.distance_lateral_m-lateral) <= self.ahead_drift:
            # The object has not moved and the road beside it is free: there is nothing to wait for.
            s, width = SIDE_TEXT[side], best.pass_width_m
            free = f"其{s}侧约 {width:.1f} m 宽的路面空闲"
            return "PASS", (f"正前方{name}{best.distance_text}未动，{free}：不必等它让出，"
                            f"确认{s}后方无来车后可向{s}绕行起步（前车若在排队等候，驶入相邻车道后依次排队）"), \
                f"前车{free}，可变道前行后在路口前依次停车"
        return "WAIT", f"正前方{name}{best.distance_text}：停车等待，前方让出后再起步", ""
