"""信号灯识别与停车位置。

来源
- 灯箱位置：通用检测器（COCO 的 traffic light 类）本帧的检测框，不另跑网络。
- 灯色：框内发光像素的色相（红 / 黄 / 绿）。
- 灯形：发光区域的填充率与质心偏移，区分圆灯、左 / 右 / 直行箭头、倒计时数字。
- 停车位置：本车正前方车道带内的横向白线（停止线）或斑马线近端，经地面投影换算距离；
  正前方有车时取前车后方。

按直行判断：圆灯和直行箭头决定状态；只有转向箭头时不给出直行结论。

右转（《道路交通安全法实施条例》第三十八条第三款、第四十条、第四十一条）：红灯亮时右转弯的车辆在
不妨碍被放行的车辆、行人通行的情况下可以通行；红色箭头灯亮时禁止其所指方向通行。所以
- 右转箭头灯为红色：右转同样禁止（prohibited）；
- 红灯是圆灯（或直行 / 左转箭头灯），其右侧没有别的红灯：右转不受红灯限制（allowed）；
- 灯太小看不清形状，或圆灯右侧还有形状不明的红灯（可能是右转箭头灯）：不下结论（unknown）。
小箭头的方向在录像里读不准，所以按 GB 14886-2016 表 5、表 6 的排列判断：左转方向指示信号灯在左，
机动车信号灯（圆灯）居中，右转方向指示信号灯在右。逐个红灯跟踪，用最近约 2 秒各帧读到的灯形投票；
倒计时牌不算信号灯。
“红灯亮时禁止右转”的辅助标志牌本程序不识别。

本模块只输出观测结果，建议文字由 planning.advisory 生成。距离均为估算值。
"""
from __future__ import annotations

import math
import warnings
from collections import deque

import cv2
import numpy as np

from ..types import Obstacle, StopTarget, TrafficLamp, TrafficSignal

LIGHT_CLASS = "traffic light"
COLOR_TEXT = {"red": "红灯", "yellow": "黄灯", "green": "绿灯", "off": "未亮", "unknown": "未判定", "none": "无"}
SHAPE_TEXT = {"round": "圆灯", "arrow_left": "左转箭头", "arrow_right": "右转箭头", "arrow_up": "直行箭头",
              "arrow": "箭头（方向未判定）", "digits": "倒计时", "unknown": "灯形未判定"}
STOP_TEXT = {"stop_line": "停止线前", "crosswalk": "人行横道前", "lead_vehicle": "前车后方", "none": "路口前（未识别到停止线）"}
STRAIGHT_SHAPES = ("round", "arrow_up")
TURN_SHAPES = ("arrow", "arrow_left", "arrow_right")
RIGHT_TURN_TEXT = {"allowed": "右转让行后可通行", "prohibited": "右转箭头红灯，禁止右转", "unknown": "", "": ""}


def lamp_label(votes, min_votes: int = 6) -> str:
    """What one lamp is, from the shapes read on it over the last moments.

    Single frames are not reliable: a round lamp far away reads as an arrow now and then, and a countdown
    display reads as digits, an arrow or a right arrow depending on the number shown.
    """
    n = len(votes)
    if n < min_votes:
        return "few"
    share = lambda *names: sum(v in names for v in votes)/n
    if share("digits") >= .25 and share("arrow_right") < .4:
        return "digits"
    if share("arrow_right") >= .6:
        return "arrow_right"
    if share("round") >= .6:
        return "round"
    if share("round", "arrow_up", "arrow_left") >= .6 and share("arrow_right") <= .2:
        return "other"
    return "vague"


def right_turn_state(lamps, min_votes: int = 6) -> str:
    """Whether a red light also stops right-turning vehicles.

    `lamps`: per red lamp followed over time, (image u, image v, lit size in px, its recent shape readings).
    The direction of a small arrow cannot be read reliably (on the recordings a 12-16 px left arrow
    never reads as "left"), so the position decides, as GB 14886-2016 lays the groups out (tables 5 and 6):
    left-turn arrows on the left, the round vehicle signal in the middle, right-turn arrows on the right.
    - a lamp that reads as a right arrow: right turn prohibited;
    - a round (or straight / left arrow) lamp, and every red lamp of unclear shape stands to its left on
      the same bar (similar height in the image, similar size): right turn not restricted;
    - a red lamp of unclear shape to the right of the round one, or somewhere else, may be the right-turn
      arrow: no conclusion.
    Countdown displays and lamps read too few times are left out.
    """
    labelled = [(u, v, size, lamp_label(votes, min_votes), votes) for u, v, size, votes in lamps]
    labelled = [item for item in labelled if item[3] not in ("few", "digits")]
    if any(item[3] == "arrow_right" for item in labelled):
        return "prohibited"
    anchors = [item for item in labelled if item[3] in ("round", "other")]
    if not anchors:
        return "unknown"
    # A left arrow says nothing about what stands beside it; only the round lamp places the others.
    middle = [a for a in anchors if list(a[4]).count("arrow_left") < .5*len(a[4])]
    for u, v, size, label, _ in labelled:
        if label != "vague":
            continue
        same_bar = [a for a in middle if abs(a[1]-v) <= 2.*max(a[2], size) and max(a[2], size) <= 1.6*min(a[2], size)]
        if not same_bar or u > max(a[0] for a in same_bar):
            return "unknown"
    return "allowed"


def split_lights(obstacles):
    """Separate the light boxes the detector appended from real obstacles."""
    lights = [ob for ob in obstacles if ob.cls == LIGHT_CLASS]
    return ([ob for ob in obstacles if ob.cls != LIGHT_CLASS], lights) if lights else (obstacles, [])


def classify_lamp(img: np.ndarray, box, options: dict | None = None) -> tuple[str, str, float]:
    """(colour, shape, lit size in px) of the lamp inside one detected housing."""
    o = options or {}
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pad = 2
    x1, y1, x2, y2 = max(0, x1-pad), max(0, y1-pad), min(W, x2+pad), min(H, y2+pad)
    if x2-x1 < 5 or y2-y1 < 5:
        return "off", "unknown", 0.
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    lit = (val >= int(o.get("min_value", 120))) & (sat >= int(o.get("min_saturation", 60)))
    masks = {"red": lit & ((hue <= 12) | (hue >= 160)), "yellow": lit & (hue >= 14) & (hue <= 34),
             "green": lit & (hue >= 40) & (hue <= 100)}
    counts = {k: int(m.sum()) for k, m in masks.items()}
    total = sum(counts.values())
    color = max(counts, key=counts.get)
    area = (x2-x1)*(y2-y1)
    if counts[color] < max(int(o.get("min_pixels", 6)), float(o.get("min_fraction", .006))*area) \
            or counts[color] < float(o.get("dominance", .65))*total:
        return "off", "unknown", 0.
    # The saturated core of a lamp loses its colour; attach it to the coloured rim.
    mask = masks[color].astype(np.uint8)
    core = ((val >= 215) & (sat < int(o.get("min_saturation", 60)))).astype(np.uint8)
    if core.any():
        near = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        mask |= core & near
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return color, "unknown", 0.
    k = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, blob_area = (int(v) for v in stats[k])
    size = float(max(bw, bh))
    # In an elongated (multi-lamp) housing one lamp covers about a third of the long side. A coloured
    # area running along most of it is a board (a yellow warning sign taken for a light), not a lamp.
    box_w, box_h = x2-x1-2*pad, y2-y1-2*pad
    long_side, short_side = max(box_w, box_h), min(box_w, box_h)
    along = bw if box_w >= box_h else bh
    if long_side >= int(o.get("board_min_px", 24)) and long_side >= 1.6*short_side \
            and along >= float(o.get("board_span", .6))*long_side:
        return "off", "unknown", 0.
    if min(bw, bh) < int(o.get("shape_min_px", 9)):
        return color, "unknown", size
    blob = labels[by:by+bh, bx:bx+bw] == k
    fill = blob_area/float(bw*bh)
    # A digit display fills most of its own (upright) housing; a lamp is one of three positions.
    housing_w, housing_h = x2-x1-2*pad, y2-y1-2*pad
    if housing_w < 1.25*housing_h and housing_h < 1.25*housing_w*2 and bh >= .55*housing_h and bw >= .45*housing_w \
            and fill < .62:
        return color, "digits", size
    contours, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    solidity = cv2.contourArea(outline)/max(cv2.contourArea(cv2.convexHull(outline)), 1e-6)
    # On these recordings a disc fills 0.73-0.83 of its box with solidity >= 0.92;
    # an arrow (often a diamond-like blur) fills 0.48-0.64 with solidity <= 0.89.
    if fill >= float(o.get("round_fill", .70)) and solidity >= float(o.get("round_solidity", .90)):
        return color, "round", size
    ys, xs = np.nonzero(blob)
    ax = ((bw-1)/2-float(xs.mean()))/bw        # > 0: mass towards the left (arrow head on the left)
    ay = ((bh-1)/2-float(ys.mean()))/bh        # > 0: mass towards the top
    lean = float(o.get("arrow_lean", .04))
    if abs(ax) >= lean and abs(ax) >= abs(ay):
        return color, ("arrow_left" if ax > 0 else "arrow_right"), size
    if ay >= lean:
        return color, "arrow_up", size
    return color, "arrow", size


def _inside_fraction(a, b) -> float:
    w, h = min(a[2], b[2])-max(a[0], b[0]), min(a[3], b[3])-max(a[1], b[1])
    return 0. if w <= 0 or h <= 0 else w*h/max((a[2]-a[0])*(a[3]-a[1]), 1e-6)


def _printed_yellow_panel(image, box):
    """Distinguish Town10HD's pole banners from a compact illuminated amber lens."""
    x, y, right, bottom = (int(round(v)) for v in box)
    width, height = right - x, bottom - y
    if (width < 6 or height < 16 or height < 1.6 * width or x < 0 or y < 0
            or right > image.shape[1] or bottom > image.shape[0]):
        return False
    hue, saturation, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
    amber = (hue >= 14) & (hue <= 34) & (saturation >= 60) & (value >= 120)
    ink = (hue >= 12) & (hue <= 37) & (saturation >= 52) & (value >= 65)
    bright = (value >= 220) & (amber | (saturation < 60))
    if not bright.any() and not np.any(amber & (value >= 200)):
        return bool(np.mean(ink.any(axis=1)) >= .55)
    margin = (width + 3) // 4
    center_rows = np.mean(ink[:, margin:width-margin].any(axis=1))
    if center_rows < .50 or bright[height//4:height-height//4, width//4:width-width//4].any():
        return False
    orange_print = ink & (hue <= 19)
    if center_rows >= .90 and ink.mean() >= .65 and orange_print.mean() >= .30:
        return True
    blue = (hue >= 100) & (hue <= 150) & (saturation >= 30) & (value >= 35)
    return bool(blue[:height//3].mean() >= .20 and ink.mean() >= .18
                and ink[height//3:2*height//3].mean() >= .30)


def frame_state(lamps: list[TrafficLamp], arrows_separate: bool = False) -> tuple[str, str]:
    """State for going straight from the lamps of one frame, and the reason.

    `arrows_separate`: this junction has recently shown an arrow lamp in a different colour from
    the straight-ahead lamp, so its arrow lamps are turn signals and say nothing about going straight.
    """
    lit = [l for l in lamps if l.relevant and l.color in ("red", "yellow", "green")]
    if not lit:
        return "none", ""
    signals = [l for l in lit if l.shape != "digits"]
    if not signals:
        return "unknown", "只识别到倒计时"
    if arrows_separate:
        signals = [l for l in signals if l.shape not in TURN_SHAPES]
        if not signals:
            return "unknown", "只看到转向箭头灯，直行信号灯暂未检出"
    colors = {l.color for l in signals}
    straight = [l for l in signals if l.shape in STRAIGHT_SHAPES]
    if len(colors) == 1:
        # Every lit lamp shows the same colour, so it holds for going straight whatever the shapes are.
        shapes = sorted({SHAPE_TEXT[l.shape] for l in signals})
        return colors.pop(), "、".join(shapes)
    if straight and len({l.color for l in straight}) == 1:
        other = sorted({f"{SHAPE_TEXT[l.shape]}{COLOR_TEXT[l.color]}" for l in signals if l not in straight})
        return straight[0].color, SHAPE_TEXT[straight[0].shape]+("；另有"+"、".join(other) if other else "")
    return "unknown", "各灯颜色不一致，未能确定直行信号"


class TrafficLightRecognizer:
    def __init__(self, cfg: dict, width: int, height: int):
        o = (cfg.get("obstacles") or {}).get("traffic_lights") or {}
        self.options = o
        self.local_camera = (cfg.get('vehicle', {}).get('carla_local_lane') is True
                             and cfg.get('live', {}).get('active') is True and (width, height) == (640, 480))
        self.enabled = bool(o.get("enabled", True))
        self.W, self.H = width, height
        self.min_conf = float(o.get("min_conf", .20))
        self.lateral = float(o.get("lateral_ratio", .30))
        self.max_bottom = float(o.get("max_bottom_ratio", .60))
        self.window = float(o.get("window_s", .75))
        self.confirm = int(o.get("confirm_frames", 4))
        self.share = float(o.get("confirm_share", .60))
        self.hold = float(o.get("hold_s", 1.5))
        self.turn_rate = float(o.get("turning_yaw_rate_deg_s", 10.))
        self.turn_heading = float(o.get("turning_heading_deg", 12.))
        self.turn_window = float(o.get("turning_window_s", 2.5))
        self.arrow_memory = float(o.get("arrow_memory_s", 6.))
        self.lamp_m = float(o.get("lamp_diameter_m", .30))
        self.stop_options = o.get("stop_position") or {}
        self.reset()

    def reset(self) -> None:
        self.history: deque = deque()
        self.state, self.detail, self.seen_t, self.last_t = "none", "", None, None
        self.stop_memory = None
        self.stop_candidate = None
        self.reached_memory = None
        self.distance_memory = None
        self.lead_memory = None
        self.arrows_separate_t = None
        self.yaw_history: deque = deque()
        self.red_lamps: list = []          # red lamps followed over time: {"u", "v", "size", "t", "votes": deque[(t, shape)]}
        self.right_last = None

    def update(self, img, lights: list[Obstacle], t: float, yaw_rate_deg_s: float = math.nan,
               fx: float = math.nan) -> TrafficSignal:
        if not self.enabled:
            return TrafficSignal(enabled=False)
        if self.last_t is not None and not 0 < t-self.last_t <= .5:
            self.reset()
        self.last_t = t
        lamps: list[TrafficLamp] = []
        for ob in sorted(lights, key=lambda item: -item.score):
            if ob.score < self.min_conf:
                continue
            if any(_inside_fraction(ob.box, kept.box) >= .6 or _inside_fraction(kept.box, ob.box) >= .6
                   for kept in lamps):
                continue
            color, shape, size = classify_lamp(img, ob.box, self.options)
            if self.local_camera and color == 'yellow' and _printed_yellow_panel(img, ob.box):
                color, shape, size = 'off', 'unknown', 0.
            u, bottom = (ob.box[0]+ob.box[2])/2, ob.box[3]
            # A housing cut by the image border shows part of its lamps: neither colour set nor shape is reliable.
            cut = ob.box[1] <= 1 or ob.box[0] <= 1 or ob.box[2] >= self.W-2
            relevant = (not cut and abs(u-self.W/2) <= self.lateral*self.W and bottom <= self.max_bottom*self.H)
            lamps.append(TrafficLamp(tuple(ob.box), float(ob.score), color, shape, relevant, size))
        # Turning: a high yaw rate now, or a heading change built up over the last seconds (a junction
        # turn starts gently; a lane bend of a few degrees stays below the heading threshold).
        if math.isfinite(yaw_rate_deg_s) and self.yaw_history:
            self.yaw_history.append((t, yaw_rate_deg_s*(t-self.yaw_history[-1][0])))
        else:
            self.yaw_history.append((t, 0.))
        while t-self.yaw_history[0][0] > self.turn_window:
            self.yaw_history.popleft()
        heading = abs(sum(step for _, step in self.yaw_history))
        turning = (math.isfinite(yaw_rate_deg_s) and abs(yaw_rate_deg_s) > self.turn_rate) or heading > self.turn_heading
        lit = [l for l in lamps if l.relevant and l.color in ("red", "yellow", "green")]
        straight_colors = {l.color for l in lit if l.shape in STRAIGHT_SHAPES}
        if len(straight_colors) == 1 and any(l.shape in TURN_SHAPES and l.color not in straight_colors for l in lit):
            self.arrows_separate_t = t
        separate = self.arrows_separate_t is not None and t-self.arrows_separate_t <= self.arrow_memory
        raw, detail = frame_state(lamps, separate)
        if turning:
            # Mid-turn the lights in view mostly belong to other approaches.
            raw_used = "none"
        else:
            raw_used = raw
        self.history.append((t, raw_used, detail))
        while self.history and t-self.history[0][0] > self.window:
            self.history.popleft()
        colored = [(s, d) for _, s, d in self.history if s in ("red", "yellow", "green")]
        confirmed = None
        if colored:
            for color in ("red", "yellow", "green"):
                n = sum(s == color for s, _ in colored)
                if n >= self.confirm and n >= self.share*len(colored):
                    confirmed = color
                    break
        if confirmed is not None:
            self.state, self.seen_t = confirmed, t
            self.detail = next(d for s, d in reversed(colored) if s == confirmed)
        elif self.seen_t is None or t-self.seen_t > self.hold:
            self.state, self.detail = "none", ""
        distance = math.nan
        # Any lit lamp serves (arrows are drawn inside the same disc); glare makes lamps look larger, so
        # this is a rough figure used only to tell "still far away" from "at the junction".
        sizes = [l.size_px for l in lit if l.shape != "digits" and l.size_px > 0]
        # Single frames often catch only part of a small lamp: take the largest size of the last moments.
        if self.distance_memory is None:
            self.distance_memory = deque()
        if sizes:
            self.distance_memory.append((t, max(sizes)))
        while self.distance_memory and t-self.distance_memory[0][0] > self.hold:
            self.distance_memory.popleft()
        if self.distance_memory and math.isfinite(fx) and fx > 0:
            distance = fx*self.lamp_m/max(size for _, size in self.distance_memory)
        # Right turn on red: follow each red lamp over time and read its shape from many frames.
        if not turning:
            self._follow_red_lamps(lamps, t)
        self.red_lamps = [lamp for lamp in self.red_lamps if t-lamp["t"] <= self.hold]
        right = right_turn_state([(lamp["u"], lamp["v"], lamp["size"], [shape for _, shape in lamp["votes"]])
                                  for lamp in self.red_lamps], int(self.options.get("right_turn_min_votes", 6)))
        # One unclear moment does not take back a conclusion reached from many frames.
        if right in ("allowed", "prohibited"):
            self.right_last = (t, right)
        elif self.right_last is not None and t-self.right_last[0] <= float(self.options.get("right_turn_keep_s", .75)):
            right = self.right_last[1]
        if self.state != "red" and not (self.state == "green" and right == "prohibited"):
            right = ""          # no red light for going straight: only a confirmed red right arrow is worth reporting
        note = ""
        if self.state in ("red", "yellow", "green"):
            note = f"{COLOR_TEXT[self.state]}（{self.detail}）" if self.detail else COLOR_TEXT[self.state]
            if confirmed is None:
                note += f"，保持 {t-self.seen_t:.1f} s 前的观测"
            if RIGHT_TURN_TEXT[right]:
                note += f"；{RIGHT_TURN_TEXT[right]}"
        elif turning and raw in ("red", "yellow", "green", "unknown"):
            note = "转弯中，画面内信号灯不作为本车信号"
        elif raw == "unknown":
            note = detail
        return TrafficSignal(enabled=True, state=self.state, raw_state=raw, lamps=lamps, note=note,
                             observation_age_s=0. if confirmed is not None or self.seen_t is None else t-self.seen_t,
                             turning=turning, light_distance_m=distance, right_turn=right)

    def _follow_red_lamps(self, lamps: list[TrafficLamp], t: float) -> None:
        """Associate this frame's red lamps with the ones followed so far (nearest, within about two lamp sizes)."""
        window = float(self.options.get("right_turn_vote_window_s", 2.))
        seen = []
        for lamp in lamps:
            if lamp.color != "red" or lamp.shape == "unknown":
                continue                    # too small to read a shape: no vote
            x1, y1, x2, y2 = lamp.box
            seen.append(((x1+x2)/2, (y1+y2)/2, max(40., 2.*max(x2-x1, y2-y1)), lamp))
        # Closest pairs first, so that two lamps next to each other do not swap.
        pairs = sorted((max(abs(u-known["u"]), abs(v-known["v"])), i, k)
                       for i, (u, v, gate, _) in enumerate(seen) for k, known in enumerate(self.red_lamps)
                       if max(abs(u-known["u"]), abs(v-known["v"])) <= gate)
        match, taken = {}, set()
        for _, i, k in pairs:
            if i not in match and k not in taken:
                match[i] = k
                taken.add(k)
        for i, (u, v, _, lamp) in enumerate(seen):
            if i not in match:
                if not lamp.relevant:
                    continue                # a lamp first seen off to the side belongs to another approach
                self.red_lamps.append({"u": u, "v": v, "t": t, "size": lamp.size_px, "votes": deque()})
                match[i] = len(self.red_lamps)-1
            known = self.red_lamps[match[i]]
            known.update(u=u, v=v, t=t, size=.7*known["size"]+.3*lamp.size_px)
            known["votes"].append((t, lamp.shape))
        for known in self.red_lamps:
            while known["votes"] and t-known["votes"][0][0] > window:
                known["votes"].popleft()

    # ------------------------------------------------------------------ stop position
    def locate_stop(self, signal: TrafficSignal, img, cam, obstacles: list[Obstacle], t: float,
                    vehicle_classes=(), offset_m: float = 0., scale: float = 1., road_mask=None) -> None:
        """Fill signal.stop when the light requires stopping (red or yellow).

        `cam` projects the ground in metres from the camera's ground point (None = no metric
        camera: only a lead vehicle can be used). Reported distances use the same origin and
        manual scale as obstacle distances: (x - offset_m) * scale.
        """
        if not signal.enabled or signal.state not in ("red", "yellow"):
            self.stop_memory = self.lead_memory = self.stop_candidate = self.reached_memory = None
            return
        o = self.stop_options
        half = float(o.get("ahead_half_width_m", 1.3))
        lead = None
        for ob in obstacles:
            if vehicle_classes and ob.cls not in vehicle_classes:
                continue
            if ob.distance_valid and math.isfinite(ob.distance_lateral_m) and math.isfinite(ob.distance_forward_m):
                if abs(ob.distance_lateral_m) <= half and ob.distance_forward_m > 0 \
                        and (lead is None or ob.distance_forward_m < lead[0]):
                    lead = (float(ob.distance_forward_m), ob)
            elif ob.zone == "truncated" and ob.box[0] <= self.W/2 <= ob.box[2] and lead is None:
                lead = (0., ob)
        hold = float(o.get("hold_s", .6))
        if lead is not None:
            self.lead_memory = (t, lead)
        elif self.lead_memory is not None and t-self.lead_memory[0] <= hold:
            lead = self.lead_memory[1]          # one missed association must not move the stop position to the far crossing
        marking = None
        if cam is not None and o.get("markings", True):
            found = find_stop_marking(img, cam, [ob.box for ob in obstacles], o, road_mask=road_mask)
            if found is not None:
                raw = found.distance_m
                found.distance_m = max(0., (raw-offset_m)*scale)
                found.band_px = _band(cam, raw, o, self.W, self.H)
                # A marking is used once two successive frames agree on where it is.
                previous, self.stop_candidate = self.stop_candidate, (t, found)
                if previous is not None and t-previous[0] <= .3 \
                        and abs(previous[1].distance_m-found.distance_m) <= float(o.get("agree_m", 3.)):
                    self.stop_memory = (t, found)
                    marking = found
            if marking is None and self.stop_memory is not None and t-self.stop_memory[0] <= hold:
                marking = self.stop_memory[1]
            # Once the marking has reached the bonnet, anything found further on (the crossing on the far
            # side of the junction) is beyond the stop position: keep "reached" for a while.
            if marking is not None and marking.reached:
                self.reached_memory = (t, marking)
            elif self.reached_memory is not None and t-self.reached_memory[0] <= float(o.get("reached_hold_s", 4.)):
                marking = self.reached_memory[1]
        gap = float(o.get("lead_gap_m", 2.0))
        if lead is not None and marking is None and lead[0] > float(o.get("lead_max_m", 25.)):
            lead = None         # a vehicle far ahead may be beyond the junction: it does not mark where to stop
        if lead is not None and (marking is None or lead[0] <= marking.distance_m+float(o.get("lead_margin_m", 1.))):
            distance = max(0., lead[0]-gap) if lead[0] > 0 else 0.
            name = f"#{lead[1].track_id}" if lead[1].track_id is not None else ""
            band = _band(cam, distance/max(scale, 1e-6)+offset_m, o, self.W, self.H) if cam is not None else None
            signal.stop = StopTarget("lead_vehicle", distance, note=(
                f"前车{name}约 {lead[0]:.1f} m，留 {gap:g} m 间距" if lead[0] > 0 else f"前车{name}贴近车头"),
                band_px=band)
        elif marking is not None:
            signal.stop = marking
        else:
            signal.stop = StopTarget("none", math.nan, note="未识别到停止线或人行横道")


def _band(cam, distance_m: float, options: dict, width: int, height: int):
    """Vehicle-width band straight ahead from the nearest visible ground to the stop position (pixels)."""
    if not math.isfinite(distance_m) or distance_m <= 0:
        return None
    half = float(options.get("band_half_width_m", .95))
    near, _ = cam.image_to_ground([cam.cx], [height-1.])
    start = float(near[0]) if np.isfinite(near[0]) else 0.
    if distance_m <= start+.2:
        return None
    xs = np.linspace(start, distance_m, 12)
    lu, lv = cam.ground_to_image(xs, np.full_like(xs, half))
    ru, rv = cam.ground_to_image(xs, np.full_like(xs, -half))
    polygon = np.vstack([np.stack([lu, lv], 1), np.stack([ru, rv], 1)[::-1]])
    return polygon if np.isfinite(polygon).all() else None


def find_stop_marking(img: np.ndarray, cam, boxes, options: dict | None = None, debug: dict | None = None,
                      road_mask: np.ndarray | None = None) -> StopTarget | None:
    """Nearest stop line, else the near edge of a zebra crossing, in the lane band straight ahead.

    Works on stations along the ground: each station is a cross-section of the band, sampled in the
    image. A stop line is a short run of stations that are white almost all the way across with
    plain road in front of it; a crossing is a longer run whose cross-sections alternate.
    """
    o = options or {}
    H, W = img.shape[:2]
    half = float(o.get("lane_half_width_m", 1.75))
    step = float(o.get("station_m", .10))
    near, _ = cam.image_to_ground([cam.cx], [H-1.])
    if not np.isfinite(near[0]):
        return None
    xs = np.arange(max(float(near[0]), .5)+step, float(o.get("max_distance_m", 45.)), step)
    if len(xs) < 20:
        return None
    lu, lv = cam.ground_to_image(xs, np.full_like(xs, half))
    ru, rv = cam.ground_to_image(xs, np.full_like(xs, -half))
    n = 64
    w = np.linspace(0., 1., n)[None, :]
    us = lu[:, None]*(1-w)+ru[:, None]*w
    vs = lv[:, None]*(1-w)+rv[:, None]*w
    inside = np.isfinite(us) & np.isfinite(vs) & (us >= 0) & (us <= W-1) & (vs >= 0) & (vs <= H-1)
    ui = np.clip(np.nan_to_num(us), 0, W-1).astype(np.int32)
    vi = np.clip(np.nan_to_num(vs), 0, H-1).astype(np.int32)
    for x1, y1, x2, y2 in boxes:
        inside &= ~((ui >= x1-4) & (ui <= x2+4) & (vi >= y1-4) & (vi <= y2+4))
    pixels = img[vi, ui]
    gray = pixels.astype(np.float32).mean(-1)
    spread = pixels.max(-1).astype(np.int16)-pixels.min(-1).astype(np.int16)      # low for white/grey paint
    valid = inside.sum(1) >= .6*n
    if road_mask is not None:
        # Only the road counts: where the band straight ahead leaves the road (a bend, the far kerb of
        # a T-junction) the search ends, so bright kerbs, walls and verges are not read as paint.
        mh, mw = road_mask.shape[:2]
        on_road = road_mask[np.clip(vi*mh//H, 0, mh-1), np.clip(ui*mw//W, 0, mw-1)] > 0
        share = (on_road & inside).sum(1)/np.maximum(inside.sum(1), 1)
        off = valid & (share < float(o.get("road_share", .7)))
        gap = max(1, int(round(float(o.get("off_road_end_m", 1.5))/step)))
        run = 0
        for i, flag in enumerate(off):
            run = run+1 if flag else 0
            if run >= gap:
                valid[i-gap+1:] = False
                break
        valid &= ~off
        inside &= on_road            # fractions are taken over the road part of each cross-section
    # Far away a metre of road is only a few image rows: a pattern can no longer be told from noise.
    with np.errstate(invalid="ignore"):
        rows_per_m = np.abs(np.gradient((lv+rv)/2, xs))
    valid &= np.nan_to_num(rows_per_m) >= float(o.get("min_rows_per_m", 3.))
    if valid.sum() < 20:
        return None
    # Road brightness is taken locally (sunlit and shaded road differ by more than paint does from
    # asphalt): per station the darker part of the cross-section, then the median over +-1.5 m so
    # that a line painted right across does not count as its own background.
    masked = np.where(inside, gray, np.nan)
    k = int(round(1.5/step))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # stations with no usable sample
        dark = np.nanpercentile(masked, 30., axis=1)
        padded = np.pad(dark, k, mode="edge")
        local = np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, 2*k+1), axis=1)
    road = float(np.nanmedian(masked))
    local = np.where(np.isfinite(local), local, road)
    white = inside & (gray >= np.maximum(float(o.get("white_min", 150.)), local+float(o.get("white_contrast", 40.)))[:, None]) \
        & (spread <= int(o.get("white_max_spread", 60)))
    count = np.maximum(inside.sum(1), 1)
    frac = white.sum(1)/count
    switches = (np.diff(white.astype(np.int8), axis=1) != 0).sum(1)
    frac[~valid] = np.nan
    if debug is not None:
        debug.update(xs=xs, frac=frac.copy(), switches=switches, white=white, inside=inside, gray=gray, road=road)

    def runs(flags):
        flags = np.r_[False, flags, False]
        edges = np.flatnonzero(flags[1:] != flags[:-1])
        return list(zip(edges[::2], edges[1::2]))

    def target(kind, i, note):
        # The marking starts at the nearest visible ground: its near edge is under the bonnet or already passed.
        reached = i <= int(round(.3/step))
        return StopTarget(kind, float(xs[i]), row_v=float((lv[i]+rv[i])/2),
                          segment_px=(float(lu[i]), float(lv[i]), float(ru[i]), float(rv[i])), note=note,
                          reached=reached)

    line = None
    full = float(o.get("line_fraction", .72))
    full_runs = runs(np.nan_to_num(frac) >= full)
    repeat = float(o.get("repeat_within_m", 2.5))
    for index, (a, b) in enumerate(full_runs):
        length = (b-a)*step
        # Far away one image row spans many stations: allow the run to be as long as that row.
        rows = abs(float(lv[a]-lv[b-1]))
        if length < float(o.get("line_min_m", .10)) or (length > float(o.get("line_max_m", 1.0)) and rows > 6):
            continue
        before = frac[max(0, a-int(1.5/step)):a]
        before = before[np.isfinite(before)]
        if len(before) < int(.5/step) or float(np.mean(before)) > float(o.get("clear_fraction", .30)):
            continue
        # A line has road again behind it; a white edge with white behind it is glare or a bright surface.
        after = frac[b:b+int(1./step)]
        after = after[np.isfinite(after)]
        if len(after) and float(np.mean(after)) > float(o.get("after_fraction", .5)):
            continue
        # Several transverse lines one after another are speed-reduction markings, not a stop line.
        if any(j != index and min(abs(xs[a]-xs[c-1]), abs(xs[c]-xs[b-1])) <= repeat for j, (c, d) in enumerate(full_runs)):
            continue
        line = (a, length)
        break
    # A zebra crossing: stripes along the driving direction, so over a stretch of road the same
    # columns of the band stay white and the same stay dark, alternating across the band.
    crossing = None
    span = max(2, int(round(float(o.get("crossing_min_m", 1.5))/step)))
    need = int(o.get("stripe_switches", 4))
    sample_m = 2.*half/(n-1)
    stripe_min, stripe_max = float(o.get("stripe_min_m", .25)), float(o.get("stripe_max_m", .9))
    striped = (np.nan_to_num(frac) >= .15) & (np.nan_to_num(frac) <= .85)
    for a, b in runs(striped):
        if b-a < span:
            continue
        for s in range(a, b-span+1, max(1, span//5)):
            rows_in = inside[s:s+span]
            seen = rows_in.sum(0)
            profile = np.where(seen >= .5*span, (white[s:s+span] & rows_in).sum(0)/np.maximum(seen, 1), np.nan)
            levels = [1 if p >= .65 else 0 for p in profile if np.isfinite(p) and (p >= .65 or p <= .35)]
            # Stripes of a crossing are 0.4-0.45 m wide; lane lines and arrow shafts (0.15 m) are not counted.
            widths = [b2-a2 for a2, b2 in runs(np.array(levels, bool))] if levels else []
            wide = sum(stripe_min <= width*sample_m <= stripe_max for width in widths)
            if sum(x != y for x, y in zip(levels, levels[1:])) >= need and wide >= int(o.get("stripe_count", 3)):
                crossing = s
                break
        if crossing is not None:
            while crossing > a and switches[crossing-1] >= 2:
                crossing -= 1
            break
    if line is not None and (crossing is None or xs[line[0]] <= xs[crossing]+1.):
        return target("stop_line", line[0], f"横向白线，宽约 {line[1]:.1f} m")
    if crossing is not None:
        return target("crosswalk", crossing, "未见停止线，取人行横道近端")
    return None
