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
from dataclasses import replace

import cv2
import numpy as np


from ..types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from .autoware_color import AutowareHSVClassifier
from .signal_reference import SignalPairReference, compact_socket_change, reobserve_red_pair
from .lamp_surface import (AmberPanel, FixedPrint, PairedPrintReview, PrintReference, _distinct_amber_lens, _small_amber_print, _yellow_housing,
                           GraphicTrack, stable_graphic, paired_printed_amber,
                           is_amber_surface, paired_red_stack_pixel, red_trim_above_box, red_vertical_print,
                           adjacent_ink_strips, bordered_amber_graphic, extended_amber_print, margin_amber_strip,
                           narrow_cool_print, pale_overhead_reflector, repeated_red_trim, repeating_facade,
                           split_print, striped_pair,
                           check_amber_aperture, diffuse_amber_edge, diffuse_side_print, duplicate_lower_box,
                           red_facade_end, repeated_margin_print, side_amber_reflection, side_housing_strip,
                           separated_yellow_rims, side_casing, side_paint_without_red, unlit_side_candidate,
                           unresolved_amber_border, weak_facade_neighbour, unlit_capped_print, repeated_amber_strokes,
                           adjacent_prints, paired_caption, paired_surface_vote, possible_lens)

LIGHT_CLASS = "traffic light"
_LAMP_PAD = 2
COLOR_TEXT = {"red": "红灯", "yellow": "黄灯", "green": "绿灯", "off": "未亮", "unknown": "未判定", "none": "无"}
SHAPE_TEXT = {"round": "圆灯", "arrow_left": "左转箭头", "arrow_right": "右转箭头", "arrow_up": "直行箭头",
              "arrow": "箭头（方向未判定）", "digits": "倒计时", "unknown": "灯形未判定"}
STOP_TEXT = {"stop_line": "停止线前", "crosswalk": "人行横道前", "lead_vehicle": "前车后方", "none": "路口前（未识别到停止线）"}
STRAIGHT_SHAPES = ("round", "arrow_up")
TURN_SHAPES = ("arrow", "arrow_left", "arrow_right")
RIGHT_TURN_TEXT = {"allowed": "右转让行后可通行", "prohibited": "右转箭头红灯，禁止右转", "unknown": "", "": ""}


def consecutive_signal_frames(t, previous, max_gap=.4):
    # At 2.5 Hz, 1.2 - .8 and 1.6 - 1.2 round differently. Compare
    # timestamps at the precision of the clock, including epoch seconds.
    return previous < t <= math.nextafter(previous + max_gap, math.inf) and math.isfinite(t)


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


def _current_detection(ob):
    return (ob.detection_source == "detector" and ob.observation_age_s == 0.
            and not ob.wiper_overlap and not ob.wiper_contact_occluded)


def classify_lamp(img: np.ndarray, box, options: dict | None = None,
                  detector_score: float | None = None) -> tuple[str, str, float]:
    """(colour, shape, lit size in px) of the lamp inside one detected housing."""
    o = options or {}
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pad = _LAMP_PAD
    x1, y1, x2, y2 = max(0, x1-pad), max(0, y1-pad), min(W, x2+pad), min(H, y2+pad)
    if x2-x1 < 5 or y2-y1 < 5:
        return "off", "unknown", 0.
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    lit = (val >= int(o.get("min_value", 120))) & (sat >= int(o.get("min_saturation", 60)))
    masks = {"red": lit & ((hue <= 12) | (hue >= 160)), "yellow": lit & (hue >= 14) & (hue <= 34),
             "green": lit & (hue >= 40) & (hue <= 100)}
    counts = {k: int(m.sum()) for k, m in masks.items()}
    # Dull ochre edges around a bright red lens can outnumber its pixels
    # in a small vertical box. Do not discard a competing lit aperture.
    h, w = val.shape
    if h > 1.4*w and counts["red"] >= 6 and counts["yellow"] and not counts["green"]:
        bright_red = masks["red"] & (val >= 205) & (sat >= 125)
        margin = pad + (h-2*pad)//4
        center = np.s_[margin:h-margin, w//4:w-w//4]
        if (np.count_nonzero(bright_red[center]) >= 6 and not masks["yellow"][center].any()
                and not np.any(masks["yellow"] & (val >= 200))):
            counts["yellow"] = 0
    total = sum(counts.values())
    color = max(counts, key=counts.get)
    warm_red_core = False
    if color == "yellow" and h > 1.4*w and h <= 14 and w <= 8:
        blue, green, red = cv2.split(img[y1:y2, x1:x2].astype(np.int16))
        center = np.s_[h//3:h-h//3, w//4:w-w//4]
        # At long range the red LED can blend with its amber casing and land
        # just beyond the HSV red boundary. A bright, red-dominant pixel in
        # the aperture is stronger evidence than the surrounding rim.
        hot_red = ((val >= 235) & (sat >= 120) & (red-green >= 50) & (red-blue >= 100))
        warm_red_core = bool(hot_red[center].any())
        if warm_red_core:
            color = "red"
    area = (x2-x1)*(y2-y1)
    if not warm_red_core and (counts[color] < max(int(o.get("min_pixels", 6)), float(o.get("min_fraction", .006))*area) \
            or counts[color] < float(o.get("dominance", .65))*total):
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
        # Keep explicit geometry rejection separate from missing colour.
        # A dark housing with a compact lens still needs the colour fallback.
        if color == "yellow" and box_h > box_w:
            face = val[pad:-pad, pad:-pad]
            third = box_h//3
            centre = face[third:-third]
            flank = np.vstack((face[:third], face[-third:]))
            if (np.mean(face >= 100) >= .70 and np.median(face) >= 145
                    and centre.max() < 250
                    and centre.max() < np.percentile(flank, 90)+45):
                return "off", "board", 0.
        return "off", "unknown", 0.
    # A low-score, tall yellow region spanning half of a detector box is
    # usually a printed facade panel. A real weak arrow still has a compact
    # aperture inside a dark housing. Reject the broad panel before shape
    # classification so it cannot latch a start veto while stopped.
    if (color == "yellow" and (detector_score is not None and detector_score < .3)
            and box_h >= 1.9*box_w and long_side >= 32
            and along >= .5*long_side):
        return "off", "board", 0.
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


def _warm_print_without_lens(image, box, score, color, shape='unknown'):
    """Reject low-confidence vertical prints with warm pigment across the face."""
    x, y, right, bottom = map(round, box)
    h, w = bottom-y, right-x
    if (score >= .6 or w < 3 or h < 5 or x < 0 or y < 0
            or right > image.shape[1] or bottom > image.shape[0]):
        return False
    hue, sat, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
    # The padded crop is useful for finding colour, but its border must
    # not turn an unlit vertical panel into a stop signal. Check the actual
    # aperture before counting a weak box. Keep tiny lights and bright,
    # saturated and clipped cores, even if only one pixel survives.
    # An elongated, low-confidence print can be assigned an arrow shape
    # by the colour extending beyond the detector box. Require a light
    # background over the entire face and ink from top to bottom. A single
    # saturated sample, luminous centre or dark lens slot vetoes rejection.
    if (color == 'red' and shape in ('unknown', 'arrow_left', 'arrow_right', 'arrow')
            and score < .28 and 5 <= w <= 9 and 2.5*w <= h <= 4*w
            and value.min() >= 130 and value.max() < 235 and sat.max() < 200
            and sat[:, 1:-1].max() < 175 and np.median(value) >= 170):
        red_ink = ((hue <= 12) | (hue >= 160)) & (sat >= 45)
        if (red_ink.mean() >= .55 and red_ink.any(axis=1).mean() >= .95
                and value[red_ink].max() <= np.median(value)+25
                and not ((value >= 210) & (sat >= 120)).any()):
            return True
    if shape == 'unknown' and color == 'red' and h >= 2*w and w >= 9 and score < .5:
        face = np.s_[1:-1, 1:-1]
        warm = ((hue <= 38) | (hue >= 160)) & (sat >= 52) & (value >= 95)
        vivid = warm & ((sat >= 100) | (value >= 185))
        if np.median(value) < 85:
            red = ((hue <= 12) | (hue >= 160)) & (sat >= 55) & (value >= 95)
            if (not red[face].any() and not vivid.any()
                    and value[:h//2, 1:-1].max() < 150 and red.sum() <= 2):
                return True
    # The two-pixel classifier margin may pick up a continuous bright rim
    # on each side of an otherwise dark sign. Preserve even a single dim,
    # saturated aperture and any bright core, including at the margins.
    if (shape == 'unknown' and color in ('red', 'yellow') and score < .45
            and 6 <= w <= 10 and 10 <= h <= 16 and 1.35*w <= h <= 2*w
            and x >= 2 and right+2 <= image.shape[1] and value[:, 1:-1].max() < 90):
        band = image[y:bottom, x-2:right+2]
        _, saturation, brightness = cv2.split(cv2.cvtColor(band, cv2.COLOR_BGR2HSV))
        bright_rows = (brightness > 95).mean(axis=0)
        if (bright_rows[:3].max() >= .8 and bright_rows[-3:].max() >= .8
                and brightness.max() < 170 and not ((saturation >= 155) & (brightness >= 75)).any()):
            return True
    if color == 'yellow' and w >= 8 and h >= max(16, 1.8*w):
        # A reflective edge can raise the whole-box maximum. Inspect the
        # face itself, requiring pigment from top to bottom. A saturated
        # or white middle aperture must still veto even on a bright print.
        paint = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 65)
        face = np.s_[2:-2, 2:-2]
        mid = np.s_[h//3:h-h//3, 1:-1]
        # A highlight on a continuous print may exceed the brightness
        # of its dark end caps. Compare it with the actual pigmented
        # columns above it, retaining saturated and clipped apertures.
        if (shape in ('unknown', 'arrow') and paint.mean() >= .55
                and (paint[1:-2].mean(axis=0) >= .90).sum() >= w//3
                and np.median(value[face]) >= 155 and value[mid].max() < 235
                and not ((value[mid] >= 115) & (sat[mid] >= 210)).any()
                and not ((value[mid] >= 210) & (sat[mid] < 60)).any()
                and value[:h//3, 1:-1][paint[:h//3, 1:-1]].max(initial=0) >= value[mid].max()):
            return True
        if (paint.mean() >= .45 and paint[1:-1].any(axis=1).mean() >= .95
                and (value[face] < 75).mean() < .16
                and not ((value[mid] >= 120) & (sat[mid] >= 210)).any()):
            if value[face].max() < 145 and np.median(value[face]) >= 95:
                return True
            # Repeated broad highlights over continuous columns, with no
            # stronger middle lens, cannot supply a full-height arrow.
            if (paint.mean() >= .60 and (paint[1:-1].mean(axis=0) >= .90).sum() >= 2
                    and np.median(value[face]) >= 145 and value[mid].max() < 220
                    and value[:h//3, 1:-1].max() >= value[mid].max()):
                return True
    if score >= .4 or shape == 'arrow_up':
        return False
    # At small scales the classifier padding can contain more pixels than
    # the box itself, even forming a spurious arrow. A pale panel with
    # only faint colour on its border has no independent amber aperture.
    if color == 'yellow' and score < .35 and w <= 6 and w < h <= 14:
        amber = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 105)
        pale = (value >= 150) & (sat < 60)
        if (not amber[1:-1, 1:-1].any() and (value < 80).mean() < .1 and pale.mean() >= .25
                and pale[h//3:h-h//3, 1:-1].any() and value[1:-1, 1:-1].max() < 210
                and not (amber & (sat >= 80)).any() and not ((value >= 175) & (sat >= 100)).any()):
            return True
    if w < 5 or h < max(12, 1.5*w):
        return False
    ink = ((hue <= 38) | (hue >= 160)) & (sat >= 45) & (value >= 60)
    coverage, rows, dark = ink.mean(), ink.any(axis=1).mean(), (value < 65).mean()
    if coverage < .42 or rows < .8 or dark > .18:
        return False
    # Check the unpadded face. A dim but saturated aperture has priority
    # over a rust-coloured surface even when both are equally bright.
    margin = w//5
    face = np.s_[1:-1, margin:-margin]
    v, s, warm = value[face], sat[face], ink[face]
    if (warm & (s >= 205) & (v >= 120)).any():
        return False
    if coverage >= .55 and rows >= .9 and v.max() < 150:
        return True
    if dark > .1:
        return False
    if v.max() < 215 and not (warm & (s >= 100) & (v >= 120)).any():
        return True
    # Pale margins can run the height of the print. A local white core
    # or a bright coloured aperture on the face must remain a stop vote.
    white = (v >= 215) & (s < 60)
    if (white.any(axis=0) & (white.mean(axis=0) < .45)).any():
        return False
    background = np.median(value)
    peak = v[warm & (s >= 60)].max(initial=0)
    return background >= 150 and peak < min(205, background+35)


def _sim_red_texture(image, box, shape, score):
    """Distinguish weak boxes on printed panels and dark facades from emitting lenses."""
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    # A side-on sunlit cabinet has two uninterrupted ochre columns
    # and no red core. Padding from a neighbouring object can be red.
    if (shape == "unknown" and score < .5 and 3 <= w <= 6 and 2*w <= h <= 16
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        b, g, r = cv2.split(image[y:bottom, x:right].astype(np.int16))
        ochre = (r > 190) & (g >= 160) & (r-g >= 12) & (g-b >= 60)
        if ((ochre.all(axis=0).sum() >= 2) and (r-g).max() < 55 and not (b >= 200).any()):
            return True
    # Weak, almost square white placard between the lights. All three
    # aperture positions must be pale, with no bright red on the rim.
    if (shape == "unknown" and score < .3 and 8 <= w <= 14 and w <= h <= 1.5*w
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        crop = image[y:bottom, x:right].astype(np.int16)
        _, g, r = cv2.split(crop)
        center = crop[1:-1, 1:-1]
        if (np.min(center) >= 160 and np.median(center) >= 220
                and np.mean(np.ptp(center, axis=2) <= 30) >= .80
                and not np.any((r >= 175) & (r-g >= 35))):
            return True
    if (shape == "unknown" and score < .3 and 4 <= w <= 7 and (9 <= h <= 14 or 4*w <= h <= 7*w)
            and x >= 2 and y >= 2 and right+2 <= image.shape[1] and bottom+2 <= image.shape[0]):
        # A tiny dark sign may borrow red from the surrounding padding.
        b, g, r = cv2.split(image[y:bottom, x:right].astype(np.int16))
        if (h <= 14 and (r-g).max() < 32 and (r-b).max() < 48 and np.median(r) < 95
                and np.max(r[:2*h//3, 1:-1]) < 115):
            return True
        # A tall, uncoloured facade can pick up all its red from the
        # lower padding. Preserve even one actual upper or middle lens.
        if (h >= 4*w and (r-g).max() < 25 and (r-b).max() < 30
                and r.max() < 240 and (r < 70).mean() >= .30):
            hue, sat, value = cv2.split(cv2.cvtColor(image[y-2:bottom+2, x-2:right+2], cv2.COLOR_BGR2HSV))
            red = ((hue <= 12) | (hue >= 160)) & (sat >= 60) & (value >= 120)
            if not red[:-2].any() and red[-2:].sum() >= 6:
                return True
    if (score >= .5 or not 7 <= w <= 20 or not 15 <= h <= 48 or h < 1.8*w
            or x < 2 or y < 2 or right+2 > image.shape[1] or bottom+2 > image.shape[0]):
        return False
    crop = image[y:bottom, x:right]
    blue, green, red = cv2.split(crop.astype(np.int16))
    # The HSV classifier includes a two-pixel border. A tall, dark panel
    # can borrow its entire colour vote from a neighbouring sign. Require
    # a dark upper aperture, no lit red interior and no bright rim.
    if (shape == 'unknown' and w >= 10 and h >= 2*w and np.median(red) < 70
            and red[:2*h//3, 1:-1].max() < 110 and (red-green).max() < 40):
        pad = _LAMP_PAD
        hue, sat, value = cv2.split(cv2.cvtColor(
            image[y-pad:bottom+pad, x-pad:right+pad], cv2.COLOR_BGR2HSV))
        warm = ((hue <= 12) | (hue >= 160)) & (sat >= 60) & (value >= 120)
        inside = warm[pad:-pad, pad:-pad]
        if (warm.sum() >= 6 and inside.sum() <= 1 and not inside[:, 1:-1].any()
                and value[warm].max() < 160):
            return True
    # Retain bright, saturated or compact red lenses, including arrows.
    if np.any((red >= 175) & (red-green >= 60)) or np.any((red >= 230) & (red-green >= 35)):
        return False
    value = crop.max(axis=2)
    rust = (red-green > 18) & (red-blue > 35)
    # A pale banner can pick up the red edge of an adjacent sign from
    # the classifier's padding. Require a light background throughout
    # the central columns and no red emission anywhere inside the box.
    if (score < .32 and 18 <= h <= 28 and (red-green).max() < 56
            and value[:, 1:-1].min() >= 138 and np.median(value) >= 185
            and (value >= 230).mean() < .025 and not np.any((red-green > 44) & (red > 195))):
        return True
    # Broad light-backed ink spans all three lamp positions.
    if (h <= 23 and 140 <= np.median(value) <= 190 and rust.mean() >= .70
            and rust.any(axis=1).mean() >= .9 and (value < 65).mean() < .08
            and not np.any(value[:, w//3:w-w//3] >= 245)):
        return True
    # The padded colour vote includes fragments of the building beyond
    # the box. Reject only an unshaped dark patch without a luminous core.
    return bool(shape == "unknown" and h >= 30 and 2.3*w <= h <= 3.5*w
                and .35 <= (value < 65).mean() <= .65 and rust.mean() < .05
                and (red-green).max() < 55 and np.mean((red >= 120) & (red-green > 20)) < .04
                and value[2:-2, w//3:w-w//3].max() < 230)


def _printed_red_panel(image, box):
    """Reject diffuse rust-coloured ink on tall, light-backed simulator banners."""
    x, y, right, bottom = (round(v) for v in box)
    w, h = right-x, bottom-y
    if (w < 7 or h < 14 or h < 1.4*w or x < 0 or y < 0
            or right > image.shape[1] or bottom > image.shape[0]):
        return False
    hue, sat, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
    ink = ((hue <= 12) | (hue >= 160)) & (sat >= 45) & (value >= 60)
    # The classifier pads by two pixels. An unlit vertical board next
    # to a red poster can pick up colour exclusively in that padding.
    if (value < 65).mean() > .65 and value[:, 1:-1].max() < 120 and not np.any(ink & (value >= 150)):
        return True
    if h < 18 or h < 1.8*w:
        return False
    # A compact lens, dark signal housing, bright red rim or a white
    # luminous centre must still reach the normal temporal classifier.
    if (ink.mean() < .30 or ink.any(axis=1).mean() < .55 or (value < 65).mean() > .22
            or np.any(ink & (value >= 180))):
        return False
    center = value[:, w//4:w-w//4]
    return not np.any(center >= 215)


def _boxed_lower_green(lamp, cx, cy, span, rim, green, r, g, b, x0, y0):
    """Verify both dark upper apertures and a two-pixel lower core in one detected head."""
    left, top, right, bottom = lamp.box
    if not (left < cx < right and top+.68*(bottom-top) <= cy < bottom):
        return False
    col, low = int(cx)-x0, int(cy)-y0
    row = low-round(.2*span)
    if row < 2 or low >= len(g) or low-row < 4 or not 1 <= col < g.shape[1]-1:
        return False
    if not green[low-1:low+1, col].all():
        return False
    # A vertical rim alone has no distinct apertures. The casing must
    # run alongside the lens column without lighting its upper two slots.
    stripe = slice(col-1, col+2)
    upper = np.s_[row-1:low-1, stripe]
    if ((r[upper] >= 225) & (r[upper] > g[upper]) & (r[upper]-b[upper] >= 55)).any():
        return False
    middle = (row+low)//2
    side = rim[row-1:low+1, stripe]
    return (side.sum(axis=0).max() >= .65*len(side)
            and g[row-1:row+1, col].min() < 70 and g[middle:low-1, col].min() < 70)


def _lit_lower_stack(cx, cy, span, rim, r, g, b, x0, y0):
    """Recheck a previously confirmed green as the image moves on departure."""
    x, low = int(cx)-x0, int(cy)-y0
    step = round(.20*span)
    top = low-step
    if not (4 <= step <= 8 and top >= 1 and low+1 < len(g) and 1 <= x < g.shape[1]-1):
        return False
    columns = slice(x-1, x+2)
    stack = np.s_[top-1:low, columns]
    # Any illuminated upper or middle aperture vetoes the pair.
    if ((r[stack] >= 230) & (r[stack] > g[stack]) & (r[stack]-b[stack] > 55)).any():
        return False
    dark = g[stack] < 65
    middle = step//2+1
    # The middle and upper apertures must be dark on separate scanlines.
    if not dark[:middle-1].any() or not dark[middle-1:middle+2].any():
        return False
    rim_rows = rim[top-1:low+2, columns].any(axis=1)
    core = np.s_[low, columns]
    green = ((g[core] >= 241) & (g[core]-r[core] >= 23) & (r[core] > 130)
             & (b[core] > 95) & (b[core] < 231))
    return bool(green.any() and rim_rows.sum() >= 2 and np.ptp(np.flatnonzero(rim_rows)) >= 2
                and rim_rows[-4:].any())


def _compact_upper_pair(cores, r, g, b, x0, y0):
    """Two horizontal red cores with separate cap, divider and base evidence."""
    if abs(cores[0][1] - cores[1][1]) > 1.:
        return False
    for cx, cy in cores:
        col, top = int(cx)-x0, int(cy)-y0
        if not (1 <= top < len(g)-6 and 1 <= col < g.shape[1]-1):
            return False
        # A two-pixel horizontal top lens sits above two dark apertures.
        # A missing cap, base or first divider invalidates the whole pair.
        if g[top+1:top+6, col].max() > 75 or g[top+1:top+6, col-1:col+2].max() >= 230:
            return False
        # The one-pixel cap blends with the background. Still require
        # a warm cap, and stronger colour on both the divider and base.
        cr, cg, cb = (int(channel[top-1, col]) for channel in (r, g, b))
        if not (105 <= cg < 165 and cg+8 <= cr < 205 and cg-cb >= 20):
            return False
        edges = ([top+1, top+6], [col-1, col])
        if not ((r[edges] >= 105) & (r[edges] < 205) & (g[edges] >= 80)
                & (g[edges] < 165) & (r[edges]-b[edges] >= 50) & (g[edges]-b[edges] >= 32)).all():
            return False
    return True


def _vertical_red_pair(cores, r, g, b, x0, y0):
    """Both heads must show a two-pixel top light, dark stack and warm end caps."""
    if abs(cores[0][1]-cores[1][1]) > 1.:
        return False
    for cx, cy in cores:
        col, y = int(cx)-x0, int(cy)-y0
        if not (2 <= y < len(g)-5 and 1 <= col < g.shape[1]-1):
            return False
        ends = ([y-2, y+5], col)
        if not ((r[ends] >= 105) & (r[ends] < 205) & (g[ends] >= 80)
                & (g[ends] < 165) & (r[ends]-b[ends] >= 50) & (g[ends]-b[ends] >= 32)).all():
            return False
        top = np.s_[y-1:y+1, col]
        lower = np.s_[y+1:y+5, col]
        if (not ((r[top] >= 245) & (r[top]-g[top] >= 60) & (b[top] < 135)).all()
                or max(r[lower].max(), g[lower].max(), b[lower].max()) > 85
                or g[y+1:y+5, col-1:col+2].max() >= 200):
            return False
    return True


def _compact_lower_pair(cores, previous, r, g, b, x0, y0):
    """Recheck two tracked vertical heads whose side rims are subpixel.

    Only the cap and foot remain visible around a one-column aperture.
    Require both, the dark upper stack and two saturated pixels per head.
    """
    for (cx, cy), (px, py) in zip(cores, previous):
        col, low = int(cx)-x0, int(cy)-y0
        if (abs(cx-px) > 1. or not 3.5 <= cy-py <= 5.5 or low < 6
                or low+1 >= len(g) or not 1 <= col < g.shape[1]-1):
            return False
        stack = np.s_[low-5:low-1, col-1:col+2]
        if ((r[stack] >= 225) & (r[stack] > g[stack]) & (r[stack]-b[stack] >= 50)).any():
            return False
        if g[stack][:, 1].max() > 85:
            # One painted divider can remain between two dark apertures.
            # Require it between the measured cap and foot, with the
            # previous red at the top slot and every other slot dark.
            divider = low-4, col
            dark = ([low-5, low-3, low-2], col)
            if not (abs(py-(low-5+y0+.5)) <= .5
                    and 130 <= r[divider] < 180 and 98 <= g[divider] < 140
                    and r[divider]-g[divider] >= 15 and g[divider]-b[divider] >= 70
                    and np.maximum.reduce((r[dark], g[dark], b[dark])).max() < 65):
                return False
        lens = np.s_[low-1:low+1, col]
        if not ((g[lens] >= 238) & (g[lens]-r[lens] >= 20) &
                (r[lens] > 130) & (b[lens] > 95) & (b[lens] < 231)).all():
            return False
        ends = ([low-6, low+1], col)
        if not ((r[ends] >= 105) & (r[ends] < 205) & (g[ends] >= 80) &
                (g[ends] < 165) & (r[ends]-b[ends] >= 50) & (g[ends]-b[ends] >= 32)).all():
            return False
    return True


def _distant_pair(cores, previous, color, r, g, b, x0, y0):
    """Six-pixel vertical heads. Require two aligned apertures with separate casings."""
    if color == "green" and not previous:
        return False
    old = sorted(previous) if previous else None
    if abs(cores[0][1]-cores[1][1]) > 1.:
        return False
    for i, (cx, cy) in enumerate(cores):
        col = int(cx)-x0
        top = int(cy)-y0 - (4 if color == "green" else 0)
        if top < 1 or top+4 >= len(g) or not 1 <= col < g.shape[1]-1:
            return False
        if old and (abs(cx-old[i][0]) > 1.5 or abs(top+y0+.5-old[i][1]) > 1.):
            return False
        region = np.s_[top:top+5, col-1:col+2]
        rr, gg, bb = r[region], g[region], b[region]
        casing = ((rr >= 115) & (rr < 200) & (gg >= 85) & (gg < 160) &
                  (rr-bb >= 55) & (gg-bb >= 35))
        # JPEG can preserve only the two side pixels next to the horizontal
        # dividers. Require them on the same edge and a strong upper divider.
        split_edge = (casing[1, 1] and gg[1, 1]-bb[1, 1] >= 70 and
                      (casing[1, ::2] & casing[3, ::2]).any())
        side_counts = casing[:, ::2].sum(axis=0)
        # A single surviving side pixel is insufficient evidence for a
        # housing. JPEG may remove one edge, but the two separated rim
        # samples still need to leave at least two warm side pixels.
        if (side_counts.sum() < 2 or
                (side_counts.max() < 3 and not split_edge)
                or gg[2, 1] > 85 or not casing[1].any()):
            return False
        if color == "red":
            if gg[4, 1] > 85:
                return False
        else:
            if (gg[0, 1] > 85 or ((rr[:4] >= 225) & (rr[:4] > gg[:4])).any()
                    or gg[4, 1] < 241 or gg[4, 1]-rr[4, 1] < 23 or bb[4, 1] < 95):
                return False
    return True


def _one_column_pair(image, upper):
    """Read two fixed, one-pixel apertures when only one housing has visible paint."""
    (left, y), (right, other) = sorted(upper)
    if (not 15 <= right-left < 20 or y != other or y % 1 != .5
            or left % 1 != .5 or right % 1 != .5 or left < 1 or right+1 >= image.shape[1]
            or y < 0 or y+4 >= len(image)):
        return None
    columns = np.array([int(left), int(right)])[:, None] + np.arange(-1, 2)
    face = image[int(y):int(y)+5, columns].astype(np.int16)
    b, g, r = face[:, :, 1].transpose(2, 0, 1)
    red = (r[0] >= 242) & (r[0]-g[0] >= 55) & (g[0] < 205) & (b[0] < 135)
    amber = (r[2] >= 240) & (g[2] >= 235) & (np.abs(r[2]-g[2]) < 18) & (g[2]-b[2] >= 55)
    green = (g[4] >= 241) & (g[4]-r[4] >= 20) & (r[4] > 130) & (b[4] > 95) & (b[4] < 220)
    # Both inactive slots must be dark in both housings. A neighbouring
    # lit pixel or partially occluded edge invalidates this narrow pattern.
    dark = face[::2, :, 1].max(axis=(1, 2)) < 75
    side = face[:, :, ::2]
    if side.max() >= 175:
        return None
    dividers = face[1::2, :, 1]
    shaded = (dividers.max(axis=(0, 2)) < 85) & (side[1:4].min(axis=(0, 2, 3)) >= 65)
    painted = ((r[1::2] >= 125) & (r[1::2] < 180) & (g[1::2] >= 90)
               & (r[1::2]-g[1::2] >= 15) & (g[1::2]-b[1::2] >= 65)).all(axis=0)
    sb, sg, sr = side.transpose(3, 0, 1, 2)
    edge = ((sr >= 115) & (sr-sb >= 30) & (sg-sb >= 15)).sum(axis=0).max(axis=1) >= 2
    if not (shaded.any() and (painted & edge).any()):
        return None
    if red.all() and r[0].max() >= 245 and dark[1] and dark[2]:
        return 'red'
    if amber.all() and dark[0] and dark[2]:
        return 'yellow'
    if green.all() and dark[0] and dark[1]:
        return 'green'
    return None


def _divided_heads(image, upper):
    """Two single-column housings with one exposed rim and a sunlit divider."""
    (left, y), (right, other) = sorted(upper)
    if (not 15 <= right-left < 20 or y != other or y % 1 != .5
            or left % 1 != .5 or right % 1 != .5 or left < 2 or right+2 >= image.shape[1]
            or y < 3 or y+8 >= len(image)):
        return None
    columns = np.array([int(left), int(right)])[:, None] + np.arange(-2, 3)
    patch = image[int(y)-3:int(y)+9, columns].astype(np.int16)
    face = patch[3:8]
    b, g, r = face[:, :, 2].transpose(2, 0, 1).copy()
    # The shaded head retains a painted edge next to all but its centre
    # aperture. The opposite head has one brighter upper divider.
    sb, sg, sr = face[[0, 1, 3, 4]][:, :, 1::2].transpose(3, 0, 1, 2)
    edge = ((sr >= 125) & (sr < 180) & (sg >= 95) & (sg-sb >= 45)).all(axis=0).any(axis=1)
    paint = ((r >= 120) & (r < 180) & (g >= 95) & (r-g >= 6) & (g-b >= 40))
    bright = (r[1] >= 195) & (r[1] < 235) & (g[1] >= 155) & (g[1] < 200) & (g[1]-b[1] >= 30)
    if not (paint[3].all() and (edge & paint[1]).any() and bright.any()):
        return None
    # Never dismiss another bright lens within the small detector box.
    patch[3:8, :, 2] = 0
    if patch.max() >= 213 or face[:, :, 1::2].max() >= 180:
        return None
    dark = (np.maximum.reduce((r, g, b)) < 100) & (np.abs(r-g) < 60)
    red = (r[0] >= 242) & (r[0]-g[0] >= 55) & (g[0] < 205) & (b[0] < 135)
    if (red & bright).any() and (dark[0] & edge).any() and dark[[2, 4]].all():
        return 'red'
    if not dark[0].all():
        return None
    if dark[4].all() and ((r[2] >= 235) & (g[2] >= 235) & (np.abs(r[2]-g[2]) < 18)
                          & (g[2]-b[2] >= 55)).all():
        return 'yellow'
    if dark[2].all() and ((g[4] >= 241) & (g[4]-r[4] >= 20) & (r[4] > 130)
                          & (b[4] > 95) & (b[4] < 220)).all():
        return 'green'
    return None


def _divided_anchor(lamp, upper):
    x, y, right, bottom = lamp.box
    return (lamp.shape == 'unknown' and lamp.color in ('off', 'yellow') and lamp.score < .4
            and 2. <= right-x <= 5. and 7. <= bottom-y <= 12.
            and any(abs(.5*(x+right)-cx) <= 1. and cy-3.5 <= y <= cy and cy+4. <= bottom <= cy+9.
                    for cx, cy in upper))


def _find_divided_red(image, lamps, lights, previous):
    """Seed only a stop, with one actual red aperture and two complete housings."""
    if previous:
        if _divided_heads(image, previous) == 'red':
            return previous
        return None
    h, w = image.shape[:2]
    for lamp in lamps:
        x, y, right, bottom = lamp.box
        if (not lamp.relevant or not .1*h < y < .49*h or abs(.5*(x+right-w)) > .12*w
                or not 2. <= right-x <= 5. or not 7. <= bottom-y <= 12.
                or not any(tuple(ob.box) == lamp.box and _current_detection(ob) for ob in lights)):
            continue
        col, row = int((x+right)*.5), int(y)
        b, g, r = cv2.split(image[row:row+5, col-20:col+21].astype(np.int16))
        for dy, dx in zip(*np.nonzero((r >= 242) & (r-g >= 55) & (g < 205) & (b < 135))):
            cx, cy = col+int(dx)-19.5, row+int(dy)+.5
            for u in (col-.5, col+.5, col+1.5):
                upper = ((u, cy), (cx, cy))
                if (_divided_anchor(lamp, upper) and _divided_heads(image, upper) == 'red'
                        and image[int(cy), int(u), 2] < 100):
                    return upper
    return None


def _pale_rim_phase(image, upper):
    """Read both columns of a tracked pair beside matching pale side rims."""
    (left, y), (right, other) = sorted(upper)
    if (not 20 <= right-left <= 24 or y != other or y % 1
            or left % 1 != .5 or right % 1 != .5 or left < 1 or right+1 >= image.shape[1]
            or y < 1 or y+5 > len(image)):
        return None
    columns = np.array([int(left), int(right)])[:, None] + np.arange(-1, 2)
    face = image[int(y)-1:int(y)+5, columns].astype(np.int16)
    # Allow washed-out paint on alternating rows, but require a warm
    # vertical rim on the same side of both faces. A separate lit core
    # in either adjacent column invalidates the whole observation.
    b, g, r = face[:, :, ::2].transpose(3, 0, 1, 2)
    rim = ((r >= 205) & (g >= 175) & (g < 230) & (r-g >= 8)
           & (r-g < 55) & (g-b >= 26) & (b >= 85))
    # One warm sample may remain part of a continuous pale edge. It must
    # lie between two good rim pixels on that same edge, well away from
    # clipped or strongly coloured light. Never repair a slot or a pair.
    unexpected = (np.maximum(g, r) >= 210) & ~rim
    if unexpected.any():
        if np.count_nonzero(unexpected) != 1:
            return None
        row, head, side = np.argwhere(unexpected)[0]
        if not (0 < row < len(rim)-1 and rim[row-1, head, side] and rim[row+1, head, side]
                and 140 <= b[row, head, side] and 185 <= g[row, head, side]
                and g[row, head, side]-b[row, head, side] >= 26
                and 55 <= r[row, head, side]-g[row, head, side] <= 60
                and r[row, head, side] < 250):
            return None
        rim[row, head, side] = True
        if not rim[1::2, :, side].all():
            return None
    if not rim[1::2].all(axis=(0, 1)).any():
        return None
    slots = face[:, :, 1].reshape(3, 2, 2, 3)
    dark = ((slots.max(axis=(1, 2, 3)) < 135)
            & (slots[:, 0].max(axis=(1, 2)) < 90)
            & (np.ptp(slots, axis=-1).max(axis=(1, 2)) < 60))
    b, g, r = slots.transpose(3, 0, 1, 2)
    if dark[1] and dark[2] and ((r[0] >= 240) & (r[0]-g[0] >= 55)
                                & (g[0] < 205) & (b[0] < 165)).all() and r[0].max() >= 245:
        return 'red'
    if dark[0] and dark[2] and ((r[1] >= 240) & (g[1] >= 235) & (np.abs(r[1]-g[1]) < 18)
                                & (g[1]-b[1] >= 50)).all():
        return 'yellow'
    if dark[0] and dark[1] and ((g[2] >= 241) & (g[2]-r[2] >= 23) & (r[2] > 130)
                                & (b[2] > 95) & (b[2] < 220)).all():
        return 'green'
    return None


def _split_upper_columns(image, upper):
    """Measure an existing red pair when the top lens shares a row with its rim."""
    (left, y), (right, other) = sorted(upper)
    row = int(y)
    if (not 20 <= right-left <= 24 or y != other or y % 1 != .5
            or left % 1 != .5 or right % 1 != .5 or left < 1 or right+1 >= image.shape[1]
            or row < 1 or row+5 > len(image)):
        return ()
    columns = np.array([int(left), int(right)])[:, None] + np.arange(-1, 2)
    crop = image[row-1:row+5, columns].astype(np.int16)
    b, g, r = crop.transpose(3, 0, 1, 2)
    # The adjacent samples can show the pale background or yellow trim,
    # but a second point source or a lit lower lens invalidates both heads.
    if (g.max() >= 230 or ((r[:, :, ::2] >= 215) & ((r-g)[:, :, ::2] >= 55)).any()):
        return ()
    b, g, r = b[:, :, 1], g[:, :, 1], r[:, :, 1]
    hot = (r >= 215) & (r-g >= 40) & (g >= 140) & (g-b >= 45) & (b >= 70) & (b < 140)
    strong = hot & (r >= 245) & (r-g >= 55)
    rim = (r >= 135) & (r > g) & (g >= 115) & (g-b >= 70) & (b < 65)
    dark = crop[:, :, 1].max(axis=-1) < 140
    for offset in (0, 1):
        if (hot[offset].all() and strong[offset].any() and rim[1-offset].all()
                and rim[offset+1:offset+4:2].all() and dark[offset+2:offset+5:2].all()):
            return tuple((x, y+offset-1) for x, _ in upper)
    return ()


def _bright_rim_pair(image, upper):
    """Resolve two tracked lower or middle apertures beside continuous bright rims."""
    (left, y), (right, other) = sorted(upper)
    top = int(y)-1
    if (not 20 <= right-left <= 24 or abs(y-other) > .5 or int(y) != int(other)
            or left % 1 != .5 or right % 1 != .5 or left < 1 or right+1 >= image.shape[1]
            or top < 0 or top+6 > len(image)):
        return None
    columns = np.array([int(left), int(right)])[:, None] + np.arange(-1, 2)
    face = image[top:top+6, columns].astype(np.int16)
    b, g, r = face.transpose(3, 0, 1, 2)
    # A continuous stripe of ochre paint with alternating light and dark
    # bands is beside both lenses. Never ignore a local red or white core.
    paint = ((r >= 222) & (g >= 190) & (g <= 225) & (r-g >= 10) & (b <= 110))
    bands = (b[::2] <= 25) & (b[1::2] >= 45)
    edge = paint.all(axis=0) & bands.all(axis=0)
    if not edge[:, ::2].all(axis=0).any():
        return None
    slots = face[:, :, 1].reshape(3, 2, 2, 3)
    dark = (slots.max(axis=(1, 2, 3)) < 170) & (np.ptp(slots, axis=-1).max(axis=(1, 2)) < 60)
    b, g, r = slots.transpose(3, 0, 1, 2)
    if (dark[0] and dark[1] and (slots[1, 0] < 90).all()
            and ((g[2] >= 241) & (g[2]-r[2] >= 23) & (r[2] > 130)
                 & (b[2] > 95) & (b[2] < 220)).all()):
        return 'green'
    if (dark[0] and dark[2] and (slots[2, 0] < 90).all()
            and ((r[1] >= 240) & (g[1] >= 235) & (np.abs(r[1]-g[1]) < 18)
                 & (g[1]-b[1] >= 50)).all()):
        return 'yellow'
    return None


def _bare_red_pair(cores, previous, r, g, b, x0, y0):
    """Accept two tiny red cores when JPEG removed the yellow housing rim.

    This is deliberately limited to a current, horizontally aligned pair. A
    detector anchor is still required by the caller when the pair is first
    acquired, and subsequent frames must match the same two positions.
    """
    if len(cores) != 2:
        return False
    ordered = sorted(cores)
    span = abs(ordered[0][0] - ordered[1][0])
    if not 15 <= span < 20 or abs(ordered[0][1] - ordered[1][1]) > 1.:
        return False
    old = sorted(previous) if previous else None
    for i, (cx, cy) in enumerate(ordered):
        if old and (abs(cx-old[i][0]) > 2.5 or abs(cy-old[i][1]) > 2.5):
            return False
        col, row = int(round(cx))-x0, int(round(cy))-y0
        if not (2 <= row < len(g)-2 and 2 <= col < g.shape[1]-2):
            return False
        patch_r = r[row-2:row+3, col-1:col+2]
        patch_g = g[row-2:row+3, col-1:col+2]
        patch_b = b[row-2:row+3, col-1:col+2]
        core = ((patch_r >= 235) & (patch_r-patch_g >= 45)
                & (patch_r-patch_b >= 75))
        if not core.any():
            return False
        background = ~core
        value = np.maximum(np.maximum(patch_r, patch_g), patch_b)
        if np.count_nonzero(background & (value <= 145)) < 5:
            return False
        if np.median(value[background]) > 135:
            return False
        # If any warm housing rim remains, use the structured housing
        # check above instead of the bare-core fallback. This keeps a
        # partially erased side rim from becoming a valid pair.
        warm_rim = ((patch_r >= 105) & (patch_r < 205) & (patch_g >= 80)
                    & (patch_g < 165) & (patch_r-patch_b >= 50)
                    & (patch_g-patch_b >= 32))
        if np.any(warm_rim & background):
            return False
    return True


def _upper_positions(cores, previous):
    """Project upper apertures without moving a measured row by subpixel jitter."""
    span = abs(cores[0][0]-cores[1][0])
    # A one-row jump can put the sunlit cap inside the dark-slot check.
    # Keep the measured row only within a pixel of the current projection.
    return tuple((x, old_y if abs(y-.20*span-old_y) < 1. else y-.20*span)
                 for (x, y), (_, old_y) in zip(sorted(cores), sorted(previous)))


def _red_faces(image, heads):
    """Save only the two compact housings, not the preceding camera frame."""
    step = round(.2*abs(heads[0][0]-heads[1][0]))
    # At a four-row separation keep the base below the lower aperture.
    # A one-row red has a half-integer centre in image coordinates.
    if step == 4 and (heads[0][1] % 1 == .5 or all(
            x % 1 == .5 and y % 1 == 0 for x, y in heads)):
        step = 5
    # A single scanline on one head and two on the other give their
    # centroids different fractional parts. Retain both original crops.
    if not 5 <= step <= 8 or (step == 8 and heads[0][1] % 1 != heads[1][1] % 1):
        return ()
    faces = []
    for cx, cy in sorted(heads):
        x, y = int(cx), int(cy)
        if cy-y not in (0., .5) or x < 2 or x+2 > image.shape[1] or y < 1 or y+step >= len(image):
            return ()
        # A one-column lens is centred half a pixel beyond its column index.
        faces.append((cx, cy, image[y-1:y+step+1, x-2:x+2].copy()))
    return faces


def _sampled_upper_red(pair):
    b, g, r = pair[:, 1, 1:3].transpose(2, 0, 1)
    return ((r >= 185).all() and (r-g >= 40).all() and (g-b >= 45).all()
            and r.max() >= 240 and (pair[:, 2, 1:3, 2].max(axis=1) >= 235).all()
            and pair[:, 3:6:2, 1:3].max() < 165)


def _sampled_pair_phase(image, upper, red_faces):
    """Resolve two-column apertures blended with the yellow face by resampling."""
    (left, y), (right, other) = sorted(upper)
    if (not 18 <= right-left < 22.5 or y != other or y % 1 != .5
            or left % 1 or right % 1):
        return None
    faces = _red_faces(image, upper)
    if not faces:
        return None
    current = np.stack([patch for _, _, patch in faces]).astype(np.int16)
    b, g, r = current[:, :, 1:3].transpose(3, 0, 1, 2)
    # A complete pair of painted separators and a base on both housings.
    # A third bright aperture or an adjacent red core vetoes the change.
    rim = (r >= 160) & (g >= 140) & (r >= g) & (g-b >= 65)
    if not rim[:, 2::2].all():
        return None
    sb, sg, sr = current[:, :, ::3].transpose(3, 0, 1, 2)
    if ((sr >= 210) & (sr-sg >= 45)).any() or (sg >= 230).any():
        return None
    dark = current[:, 1::2, 1:3].max(axis=(0, 2, 3)) < 165
    if _sampled_upper_red(current):
        return 'red'
    if not dark[0] or len(red_faces) != 2 or any(
            (x, row) != head or patch.shape != (7, 4, 3)
            for (x, row, patch), head in zip(red_faces, sorted(upper))):
        return None
    before = np.stack([patch for _, _, patch in red_faces]).astype(np.int16)
    delta = current-before
    # Same camera rays, unchanged middle divider and background. The red
    # aperture has to extinguish independently on both columns of each face.
    if (not _sampled_upper_red(before)
            or np.abs(delta[:, :, ::3]).max() > 32 or np.abs(delta[:, 0]).max() > 32
            or (delta[:, 1, 1:3, 2] > -65).any()):
        return None
    if (dark[2] and (r[:, 3] >= 190).all() and (g[:, 3] >= 170).all()
            and (r[:, 3] > g[:, 3]).all() and (g[:, 4] >= 210).all()):
        return 'yellow'
    # Hue alone is ambiguous in a single exposure. Require four distinctly
    # greener samples, a bright foot and an unchanged, unlit middle slot.
    if (dark[1] and np.abs(delta[:, 3:5, 1:3]).max() <= 32
            and (g[:, 5] >= 180).all() and (g[:, 5] > r[:, 5]).all()
            and (g[:, 5]-b[:, 5] >= 40).all() and (g[:, 6] >= 210).all()
            and (delta[:, 5, 1:3, 1] >= 70).all()
            and (delta[:, 5, 1:3, 1]-delta[:, 5, 1:3, 2] >= 8).all()):
        return 'green'
    return None


def _sampled_red_heads(image, lamps, lights):
    """Seed only red from two distinct current detector observations."""
    boxes = [lamp for lamp in lamps if lamp.relevant and lamp.shape == 'unknown'
             and lamp.color in ('yellow', 'off') and lamp.score < .4
             and abs(sum(lamp.box[::2])-image.shape[1]) <= .24*image.shape[1]
             and any(tuple(ob.box) == lamp.box and _current_detection(ob) for ob in lights)]
    if (len(boxes) != 2 or not any(l.color == 'yellow' for l in boxes)
            or any(l.relevant and l.color != 'off' and l not in boxes for l in lamps)):
        return None
    center = sum(sum(lamp.box[1::2]) for lamp in boxes)*.25
    for row in (round(center)-3, round(center)-2):
        heads = tuple(sorted((round(sum(lamp.box[::2])*.5), row+.5) for lamp in boxes))
        if (all(_divided_anchor(lamp, heads) for lamp in boxes)
                and _sampled_pair_phase(image, heads, ()) == 'red'):
            return heads
    return None


def _separated_rows_change(before, after):
    """Check two-pixel discs centred on single rows five rows apart."""
    old = before[:, 1:3].astype(np.int16)
    new = after[:, 1:3].astype(np.int16)
    b, g, r = old[1].T
    if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
        return False
    b, g, r = new[6].T
    if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)).all():
        return False
    dark = np.vstack((new[1], old[6]))
    if dark.max() >= 105 or np.ptp(dark, axis=1).max() >= 60:
        return False
    # Check both separators and the middle aperture. At least one
    # column must have a dark slot and the other a stable divider.
    b, g, r = new.transpose(2, 0, 1)
    rim = (r > 175) & (g > 133) & (r > g) & (g-b >= 55)
    slot = (new[3].max(axis=1) < 95) & (np.ptp(new[3], axis=1) < 55)
    if (not rim[2].all() or not rim[5].any() or not (slot & ~rim[5]).any()
            or new[4].max() > 175 or not (new[4].max(axis=1) <= 155).any()):
        return False
    # A pale reflection may extinguish together with the red. It may
    # not get brighter, change to a new colour or move the housing.
    delta = cv2.absdiff(before, after)
    delta[[1, 6], 1:3] = 0
    faded = ((old[3].min(axis=1) > 145) & (np.ptp(old[3], axis=1) <= 55)
             & (new[3].max(axis=1) < 125) & (np.ptp(new[3], axis=1) <= 35)
             & (new[3] < old[3]).all(axis=1))
    delta[3, 1:3][faded] = 0
    return delta.max() <= 32


def _single_row_change(before, after, cols, *, foreshortened=False):
    """Check both apertures, dark centre and unchanged separators on a fixed housing."""
    original, current = before[:, cols].astype(np.int16), after[:, cols].astype(np.int16)
    blue, green, red = original[1].T
    if not ((red >= 245) & (red-green >= 55) & (green < 205) & (blue < 165)).all():
        return False
    blue, green, red = current[5].T
    if not ((green >= 241) & (green-red >= 23) & (red > 130)
            & (blue > 95) & (blue < 220)).all():
        return False
    dark = np.vstack((original[[3, 5]], current[[1, 3]]))
    if dark.max() >= 135 or np.ptp(dark, axis=-1).max() >= 55:
        return False
    # The cap may fall above the housing on the smallest pair. Both
    # dividers and the base must be complete in both views. Still compare
    # the cap pixels against the original and reject a newly lit slot.
    start = 2 if foreshortened else 0
    blue, green, red = np.vstack((original[start::2], current[start::2])).transpose(2, 0, 1)
    if not ((red > 175) & (green > 133) & (red > green) & (green-blue >= 55)).all():
        return False
    delta = cv2.absdiff(before, after)
    delta[[1, 5], cols] = 0
    return delta.max() <= 32


def _vertical_switch(image, faces, cores):
    """A one-row red may illuminate two columns above a single-column green."""
    reflected = False
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        # Limit the half-pixel tolerance to the width of the *observed* red.
        if cy-py != 4.5 or abs(cx-px) > .5 or before.shape != (7, 4, 3):
            return False
        x, y = int(px), int(py)
        col = int(cx)-x+2
        after = image[y-1:y+6, x-2:x+2]
        if after.shape != before.shape:
            return False
        cols = slice(1 if px == x else 2, 3)
        b, g, r = before[1, cols].astype(np.int16).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        b, g, r = after[5:7, col].astype(np.int16).T
        if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)).all():
            return False
        dark = np.vstack((before[5:7, col], after[1, cols]))
        if dark.max() > 115 or np.ptp(dark, axis=-1).max() >= 50:
            return False
        middle = np.vstack((before[3, cols], after[3, cols]))
        if np.ptp(middle, axis=-1).max() >= 50:
            return False
        # An unchanged, neutral reflection may fill a single middle
        # aperture. Never infer a switch from two washed-out housings.
        if middle.max() >= 95:
            if (reflected or middle.max() > 205 or middle.min() < 135
                    or np.ptp(middle, axis=0).max() > 24):
                return False
            reflected = True
        for face in (before, after):
            # Both horizontal dividers must be visible. The cap and lower
            # divider can be beside the active column on a shaded housing.
            b, g, r = face[:5:2, col-1:col+2].astype(np.int16).transpose(2, 0, 1)
            warm = (r >= 130) & (r > g) & (g >= 98) & (g-b >= 55)
            if not warm.any(axis=1).all() or not warm[1, 1]:
                return False
        change = cv2.absdiff(before, after)
        change[1, cols] = change[5:7, col] = 0
        if change.max() > 32:
            return False
    return True


def _asymmetric_switch(image, faces, cores):
    """Two broad upper apertures switch to a narrow and a wider lower lens.

    At this scale the bounding-box centre can move by half a pixel as one
    column disappears. Compare the actual pixels in the original two columns.
    The two separators may be bright amber, but must not have changed.
    """
    widths = []
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        if (px % 1 or py % 1 != .5 or cy-py != 4.5 or abs(cx-px) > .5
                or before.shape != (7, 4, 3)):
            return False
        x, y = int(px), int(py)
        after = image[y-1:y+6, x-2:x+2]
        if after.shape != before.shape:
            return False
        old = before[:, 1:3].astype(np.int16)
        new = after[:, 1:3].astype(np.int16)
        b, g, r = old[1].T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        dark = np.vstack((old[3], new[[1, 3]].reshape(-1, 3)))
        if dark.max() >= 110 or np.ptp(dark, axis=1).max() >= 55:
            return False
        for patch in (old, new):
            b, g, r = patch[[2, 4]].transpose(2, 0, 1)
            if not ((r > 175) & (g > 133) & (r > g) & (g-b >= 55)).any(axis=1).all():
                return False
        b, g, r = new[5:7].transpose(2, 0, 1)
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
        if (not green.all(axis=0).any() or old[5:7][green].max() > 150
                or np.ptp(old[5:7][green], axis=1).max() >= 60):
            return False
        widths.append(int(green.any(axis=0).sum()))
        delta = cv2.absdiff(before, after).max(axis=2)
        delta[1, 1:3] = 0
        delta[5:7, 1:3][green] = 0
        if delta.max() > 32:
            return False
    return sorted(widths) == [1, 2]


def _matched_apertures(image, faces, cores):
    """One narrow and one broad two-row lens in two stationary housings."""
    if len(cores) != 2 or sorted(px % 1 for px, _, _ in faces) != [0., .5]:
        return False
    step = min(cy for _, cy in cores) - min(py for _, py, _ in faces)
    if step not in (5., 6.):
        return False
    step = int(step)
    compact = step == 5 and all(len(face) == 7 for _, _, face in faces)
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        if px != cx or cy-py != step or before.shape != (7 if compact else 8, 4, 3):
            return False
        x, y = int(px), int(py)
        after = image[y-1:y-1+len(before), x-2:x+2]
        if after.shape != before.shape:
            return False
        cols = slice(1 if px == x else 2, 3)
        old = before[:, cols].astype(np.int16)
        new = after[:, cols].astype(np.int16)
        b, g, r = old[:2].transpose(2, 0, 1)
        upper = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if step == 6 and upper.sum() >= 2:
            # A tracked red can include a slightly dimmer edge pixel.
            upper |= (r >= 242) & (r-g >= 55) & (g < 196) & (b < 155)
        b, g, r = new[step:step+2].transpose(2, 0, 1)
        lower = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
        complete = lower.all() if step == 6 else np.array_equal(upper, lower)
        if (not complete or not upper.any(axis=0).all()
                or not upper.all(axis=0).any() or upper.sum() < upper.shape[1]+1):
            return False
        dark = np.vstack((new[:2][upper], old[step:step+2][lower]))
        if (dark.max() > 145 or np.ptp(dark, axis=1).max() >= 60
                or (old[:2, :, 2]-new[:2, :, 2])[upper].min() < 90
                or (g-old[step:step+2, :, 1])[lower].min() < 90):
            return False
        for patch, face in ((old, before), (new, after)):
            if compact:
                # No spare row below the lower aperture. Require all six
                # pixels to switch, and both dividers on the wider lens.
                # A narrow divider lost in shadow needs a continuous side
                # rim between the two sockets, stable across the change.
                b, g, r = face[2:5].astype(np.int16).transpose(2, 0, 1)
                paint = (r > 190) & (g > 150) & (r > g) & (g-b >= 55)
                if (not upper.all() or not lower.all() or patch[3].max() > 125
                        or np.ptp(patch[3], axis=1).max() >= 55):
                    return False
                if px == x:
                    if not paint[[0, 2], cols].all():
                        return False
                elif (not paint[:, [1, 3]].all(axis=0).any()
                      or not (r[0, 2] > g[0, 2] > 150 and g[0, 2]-b[0, 2] >= 35)
                      or (not paint[2, 2] and patch[4].max() >= 90)):
                    return False
                continue
            if step == 6:
                # A narrow top divider may only be visible on the two
                # flanks. The entire lower divider must remain visible.
                b, g, r = face[[2, 5]].astype(np.int16).transpose(2, 0, 1)
                paint = (r > 175) & (g > 133) & (r > g) & (g-b >= 55)
                if not paint[0, cols].all() and not (px != x and patch[2].max() < 90
                                                     and paint[0, [1, 3]].all()):
                    return False
                middle = patch[3:5]
                if (not paint[1, cols].all() or middle[0].max() >= 90
                        or middle.max() > 145 or np.ptp(middle, axis=2).max() >= 55
                        or middle[1].max(axis=1).min() >= 105):
                    return False
                continue
            b, g, r = patch[[2, 4, 7]].transpose(2, 0, 1)
            paint = (r > 175) & (g > 133) & (r > g) & (g-b >= 55)
            if (not paint[0].all() or not paint[1:].any(axis=1).all()
                    or patch[4][~paint[1]].max(initial=0) > 95
                    or patch[3].max() > 145 or np.ptp(patch[3], axis=1).max() >= 55):
                return False
        delta = cv2.absdiff(before, after).max(axis=2)
        delta[:2, cols][upper] = delta[step:step+2, cols][lower] = 0
        if delta.max() > 32:
            return False
    return True


def _uneven_lower_rims(image, faces, cores):
    """A two-row upper lens can project onto one row below a transverse rim.

    Require a change in both original columns, with a stationary transverse
    divider on the wider face and a continuous side rim on the narrower one.
    """
    if not 20 <= abs(faces[0][0]-faces[1][0]) <= 24 or faces[0][1] != faces[1][1]:
        return False
    widths = []
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        if (px % 1 != .5 or py % 1 or cy-py != 4.5 or abs(cx-px) > .5
                or before.shape != (7, 4, 3)):
            return False
        x, y = int(px), int(py)
        after = image[y-1:y+6, x-2:x+2]
        if after.shape != before.shape:
            return False
        # Work in the observed columns. A bright red, white or yellow
        # middle aperture must not qualify as a phase change.
        cols = [2] if cx == px else [2, 1 if cx < px else 3]
        widths.append(len(cols))
        b, g, r = before[:2, 2].astype(np.int16).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        b, g, r = after[5, cols].astype(np.int16).T
        if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)).all():
            return False
        dark = np.vstack((after[:2, 2], before[5, cols], after[3, cols]))
        if (dark.max() >= 155 or np.ptp(dark, axis=1).max() >= 55
                or after[0, 2].max() >= 95 or after[3, cols].max(axis=1).min() >= 100):
            return False
        delta = cv2.absdiff(before, after)
        delta[:2, 2] = delta[5, cols] = 0
        if delta.max() > 32:
            return False
        for patch in (before, after):
            b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
            rim = (r >= 220) & (g >= 175) & (g < 231) & (r > g) & (r-g < 55) & (g-b >= 55)
            if len(cols) == 2:
                if not rim[4, cols].all() or patch[6, cols].max() >= 100:
                    return False
                if patch[2:4, 2].max() >= 170 or np.ptp(patch[2:4, 2], axis=1).max() >= 55:
                    return False
            elif (not rim[6, 2] or not rim[[0, 1, 2, 4, 5]][:, [1, 3]].all(axis=0).any()
                  or patch[2:5, 2].max() >= 115):
                return False
    return sorted(widths) == [1, 2]


def _narrow_upper_change(image, faces, cores):
    """Test two vertical red cores and a single lit row under each."""
    if len(faces) != 2 or len(cores) != 2:
        return False
    lit = 0
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        if (px % 1 != .5 or py % 1 or cy-py != 4.5 or abs(cx-px) > .5
                or before.shape != (7, 4, 3)):
            return False
        x, y = int(px), int(py)
        after = image[y-1:y+6, x-2:x+2]
        if before.shape != after.shape:
            return False
        # The former red column must be part of the new disc. One of
        # the two bottom discs also needs an adjacent bright sample.
        left = int(cx)-x+2 if cx % 1 else int(cx)-x+1
        cols = slice(left, left+(1 if cx % 1 else 2))
        b, g, r = before[:2, 2].astype(np.int16).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        b, g, r = after[5, cols].astype(np.int16).T
        if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)).all():
            return False
        lit += len(g)
        dark = np.vstack((after[:4, 2], after[3, cols], before[5, cols]))
        if (dark.max() > 150 or np.ptp(dark, axis=1).max() >= 60
                or after[0, 2].max() >= 95 or after[3, cols].max(axis=1).min() >= 90):
            return False
        for face in (before, after):
            b, g, r = face[[4, 6], cols].astype(np.int16).transpose(2, 0, 1)
            if not ((r > 175) & (g > 133) & (r > g) & (g-b >= 55)).all():
                return False
        delta = cv2.absdiff(before, after)
        delta[:2, 2] = delta[5, cols] = 0
        if delta.max() > 32:
            return False
    return lit >= 3


def _vertical_disc_cores(image, faces):
    """Resolve narrow discs by registering the two dividers on either side of amber."""
    if (len(faces) != 2 or abs(faces[0][1]-faces[1][1]) != .5
            or not 27.5 <= faces[1][0]-faces[0][0] < 32.5):
        return ()
    cores = []
    for px, py, old in faces:
        if old.shape != (8, 4, 3) or px % 1 != .5:
            return ()
        x, y = int(px), int(py)
        now = image[y-1:y+7, x-2:x+2]
        if now.shape != old.shape:
            return ()
        k = int(py != y)
        before = old[k:k+7].astype(np.int16)
        after = now[k:k+7].astype(np.int16)
        b, g, r = after[5:, 1:].transpose(2, 0, 1)
        green = (g >= 235) & (g-r >= 15) & (r > 130) & (b > 95) & (b < 221)
        active = np.flatnonzero(green.all(axis=0) & ((g-r) >= 23).any(axis=0))
        if len(active) != 1 or green.sum() != 2:
            return ()
        j = int(active[0])+1
        cores.append((x+j-1.5, float(y+5+k)))
        # A single bright pixel in the upper aperture can lie one column
        # to the side. Require independent extinction on both columns.
        cols = [2, j]
        b, g, r = before[0, cols].T
        if (r[0] < 245 or (r < 200).any() or (r-g < 55).any() or (g > 205).any()
                or (b >= 165).any() or after[0, cols].max() > 125
                or (r-after[0, cols, 2] < 90).any()):
            return ()
        # The unlit centre and both dividers must be unchanged across
        # the whole crop. This rejects vertical jitter and amber pulses.
        b, g, r = after[[2, 4], j].T
        if (not ((r > g) & (g >= 110) & (g-b >= 55)).all() or g[1] < 175
                or after[3, j].max() >= 130 or np.ptp(after[3, j]) >= 60
                or np.abs(after[2:5]-before[2:5]).max() > 32
                or ((after[:, :, 2] >= 205) & (after[:, :, 2]-after[:, :, 1] >= 55)).any()):
            return ()
        if before[5:, j].max() >= 165 or (after[5:, j, 1]-before[5:, j, 1] < 90).any():
            return ()
    return tuple(cores) if cores[0][1] == cores[1][1] else ()


def _paired_disc_change(image, faces, cores):
    """Verify two fixed columns per head through a six-row phase change."""
    if len(faces) != 2 or len(cores) != 2 or not 28 <= faces[1][0]-faces[0][0] <= 32:
        return False
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        x, y = int(px), int(py)
        if (px != cx or px != x or cy != y+6 or before.shape != (8, 4, 3)
                or x < 2 or y < 1 or x+2 > image.shape[1] or y+7 > len(image)):
            return False
        after = image[y-1:y+7, x-2:x+2]
        old, new = (frame[:, 1:3].astype(np.int16) for frame in (before, after))
        b, g, r = old[:2].transpose(2, 0, 1)
        red = (r >= 240) & (r-g >= 55) & (g < 201) & (b < 165)
        b, g, r = new[6:].transpose(2, 0, 1)
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 221)
        if not (red[1].all() and green.sum() >= 3 and new[:2].max() < 160 and old[6:].max() < 160
                and (old[:2, :, 2][red]-new[:2, :, 2][red]).min() >= 96
                and (new[6:, :, 1][green]-old[6:, :, 1][green]).min() >= 96):
            return False
        # Two separators and an unlit middle slot must remain in place.
        b, g, r = new[[2, 5]].transpose(2, 0, 1)
        if (not ((r > 185) & (g > 145) & (r > g+6) & (g-b >= 80)).all()
                or new[3:5].max() > 160 or new[3].max() > 100
                or np.ptp(new[3:5], axis=2).max() >= 65):
            return False
        delta = cv2.absdiff(before, after)
        delta[:2, 1:3][red] = delta[6:, 1:3][green] = 0
        if delta.max() > 32:
            return False
    return True


def _associate_enclosing_box(image, lit, paired, votes, previous_t, t):
    """Maintain a previously green pair with one extra loose casing detection."""
    if not votes or len(lit) != 3 or len(paired) != 2:
        return
    stamp, color, old = votes[-1]
    if (color != "green" or previous_t != stamp or not consecutive_signal_frames(t, stamp, .36)
            or len(old) != 2 or not 20 <= abs(paired[1][0]-paired[0][0]) <= 32
            or any(math.dist(a, b) > 1.5 for a, b in zip(sorted(paired), sorted(old)))):
        return
    green = [l for l in lit if l.color == "green" and l.shape == "round"]
    if len(green) != 2 or not (min(l.score for l in green) == 0. < max(l.score for l in green)):
        return
    amber, = [l for l in lit if l not in green]
    for lamp, core in zip(sorted(green, key=lambda l: l.box[0]), sorted(paired)):
        if (lamp.score == 0. and amber.box[0] <= lamp.box[0] < lamp.box[2] <= amber.box[2]
                and amber.box[1] <= lamp.box[1] < lamp.box[3] <= amber.box[3]
                and duplicate_lower_box(image, amber, core)):
            amber.relevant = False
            lit.remove(amber)
            return


def _red_cores_persist(image, faces, cores):
    """Verify the same two upper lenses on the current exposure despite a shaded rim."""
    if (len(faces) != 2 or len(cores) != 2 or sorted(cores) != [(a, b) for a, b, _ in faces]
            or not 22 <= faces[1][0]-faces[0][0] <= 27
            or sorted((x % 1, y % 1) for x, y in cores) != [(0., .5), (.5, 0.)]
            or abs(faces[0][1]-faces[1][1]) != .5):
        return False
    for cx, cy, old in faces:
        x, y = int(cx), int(cy)
        if (x < 2 or x+2 > image.shape[1] or y < 1 or y+6 > len(image)
                or old.shape != (7, 4, 3)):
            return False
        now = image[y-1:y+6, x-2:x+2]
        cols = slice(2 if cx % 1 else 1, 3)
        rows = slice(0 if cx % 1 else 1, 2)
        for roi in (old, now):
            b, g, r = roi[rows, cols].astype(np.int16).reshape(2, 3).T
            if not ((r >= 242) & (r-g >= 55) & (g < 196) & (b < 155)).all():
                return False
        if cv2.absdiff(old[rows, cols], now[rows, cols]).max() > 30:
            return False
        # The middle and lower slots must remain unlit on a common
        # column. Reject a competing bright source across either lens.
        slots = now[[2, 4] if cx % 1 else [3, 5]].astype(np.int16)
        if slots[:, cols].max(axis=(0, 2)).min() > 100 or slots[:, cols].max() >= 175:
            return False
        b, g, r = now[2:].astype(np.int16).transpose(2, 0, 1)
        if ((g >= 220) & (g > r+10)).any() or ((r >= 235) & (g >= 230)).any():
            return False
    return True


def _aligned_red_row(image, faces, cores):
    """A two-row red pair can shrink to one row between camera exposures."""
    if len(faces) != 2 or len(cores) != 2:
        return False
    for (ox, oy, before), (cx, cy, width) in zip(faces, sorted(cores)):
        if (before.shape != (7, 4, 3) or abs(cx-ox) > .5 or abs(cy-oy) > .5
                or oy != int(oy) or ox == int(ox)):
            return False
        x, y = int(cx), int(cy)
        if x < 1 or x+1 >= image.shape[1] or y < 1 or y+5 >= len(image):
            return False
        b, g, r = before[:2, 2].astype(np.int16).T
        if not ((r >= 242) & (r-g >= 50) & (g < 196) & (b < 155)).all():
            return False
        # Require a saturated two-pixel disc on one head. Allow a paler
        # pinprick on the other only directly over the unlit middle slot.
        strip = image[y:y+6, x-width+1:x+1].astype(np.int16)
        b, g, r = strip[0].T
        if width == 2:
            if not ((r >= 242) & (r-g >= 55) & (g < 196) & (b < 155)).all():
                return False
        elif not ((r >= 245) & (r-g >= 40) & (g-b >= 22)).all():
            return False
        b, g, r = strip[1].T
        if (not ((r >= 220) & (g >= 165) & (g-b >= 50)).any()
                or strip[2].max(axis=1).min() > 95 or strip[2].max() >= 170
                or (strip[3:, :, 1] > 235).any()):
            return False
    return True


def _staggered_apertures(image, faces, cores):
    """Check two lower apertures after a small common change in camera pitch."""
    if len(faces) != 2 or len(cores) != 2:
        return False
    ordered = sorted(cores)
    if (not 24 <= faces[1][0]-faces[0][0] <= 28
            or faces[0][1] != faces[1][1] or ordered[0][1] != ordered[1][1]
            or sorted(x % 1 for x, _, _ in faces) != [0., .5]):
        return False
    for (px, py, before), (cx, cy) in zip(faces, ordered):
        # At subpixel resolution a diagonal two-pixel core can widen
        # by one column. Both heads must shift by the very same row.
        if (py % 1 or cy-py not in (4., 5.) or abs(cx-px) > 1.
                or px % 1 != cx % 1 or before.shape != (7, 4, 3)):
            return False
        narrow = bool(px % 1)
        prev = before[:, 2:3] if narrow else before[:, 1:3]
        b, g, r = prev[:2].astype(np.int16).transpose(2, 0, 1)
        upper = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if not (upper.any(axis=1).all() and upper.any(axis=0).all()
                and prev[3].max() < 155 and prev[5:].max(axis=2).max(axis=0).min() < 145):
            return False
        if (prev[5:, :, 1] >= 235).any():
            return False
        b, g, r = prev[[2, 4]].astype(np.int16).transpose(2, 0, 1)
        if not ((r > 205) & (g >= 165) & (r > g) & (g-b >= 55)).all():
            return False
        x, y = int(cx), int(cy)
        left = x if narrow else x-1
        if not (1 <= left and x+2 <= image.shape[1] and 6 <= y and y+1 < len(image)):
            return False
        patch = image[y-6:y+2, left-1:x+2].astype(np.int16)
        b, g, r = patch.transpose(2, 0, 1)
        if ((r >= 160) & (r-g >= 55) & (g < 170) & (b < 155)).any():
            return False
        green = (g >= 241) & (g-r >= 23) & (130 < r) & (95 < b) & (b < 221)
        if not green[-3:-1, 1:-1].all() or green[:-3].any():
            return False
        # A central amber or a washed-out top on either side is a veto.
        # Only the rows between the apertures can contain bright paint.
        active = patch[:, 1:-1]
        if (active[:2].max() >= 160 or active[3].max() >= 120
                or np.ptp(active[[0, 1, 3]], axis=2).max() >= 65
                or active[2].max(axis=1).min() >= 225):
            return False
        paint = (r >= 205) & (g >= 155) & (g < 231) & (r > g) & (g-b >= 55)
        if not (paint[7, 1:-1].any() and paint[2:5].any(axis=1).sum() >= 2
                and ((active[2].max(axis=1) < 225) | paint[2, 1:-1]).all()
                and ((active[4].max(axis=1) < 110) | paint[4, 1:-1]).all()):
            return False
    return True


def _narrow_phase_change(image, faces, cores):
    """Confirm two tiny lower lenses against differently sampled upper lenses."""
    if (len(faces) != 2 or len(cores) != 2 or not 22 <= faces[1][0]-faces[0][0] <= 27
            or sorted((px % 1, py % 1) for px, py, _ in faces) != [(0., .5), (.5, 0.)]
            or int(faces[0][1]) != int(faces[1][1])):
        return False
    # Rounding can change a two-pixel core from horizontal to vertical.
    # The same old columns must now have a dark top, a separate dark
    # middle slot and a newly illuminated lower aperture on both heads.
    for (px, py, old), (cx, cy) in zip(faces, sorted(cores)):
        if (old.shape != (7, 4, 3) or abs(cx-px) > .5 or not 3.5 <= cy-py <= 5.
                or (cy % 1, cx % 1) not in ((.5, 0.), (0., .5))):
            return False
        x = int(px)
        upper = old[1:2, 1:3] if py % 1 else old[:2, 2:3]
        b, g, r = upper.astype(np.int16).reshape(-1, 3).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        # Both previous dark slots and both separators must belong to
        # the same column as the newly bright pixels.
        columns = (int(cx),) if cx % 1 else (int(cx)-1, int(cx))
        col = min(columns, key=lambda n: abs(n+.5-px))
        if col != x and not (px == x and col == x-1):
            return False
        j = col-x+2
        previous = old[:, j].astype(np.int16)
        if previous[[3, 5]].max() > 120:
            return False
        b, g, r = previous[[2, 4]].T
        if not ((r > 205) & (g > 155) & (r > g) & (g-b > 55)).all():
            return False
        low = int(cy) if cy % 1 else int(cy)-1
        if not (low >= 5 and low+1 < len(image) and 2 <= col < image.shape[1]-2):
            return False
        pair = (image[low:low+1, columns[0]:columns[-1]+1] if cy % 1
                else image[low:low+2, col:col+1])
        b, g, r = pair.astype(np.int16).reshape(-1, 3).T
        if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 221)).all():
            return False
        strip = image[low-5:low, col].astype(np.int16)
        b, g, r = strip.T
        paint = (r >= 210) & (g >= 165) & (r > g+6) & (g-b >= 55)
        dark = (strip.max(axis=1) < 155) & (np.ptp(strip, axis=1) < 70)
        if not (dark[1] and paint[2] and dark[3] and (paint[4] or dark[4])
                and (paint[0] or dark[0])):
            return False
        b, g, r = image[low-4:low, col-1:col+2].astype(np.int16).transpose(2, 0, 1)
        if ((r >= 175) & (r-g >= 58) & (g < 165) & (b < 145)).any():
            return False
    return True


def _level_disc_change(image, faces, cores):
    """A vertical and a horizontal lower disc below two level red apertures."""
    if (len(faces) != 2 or len(cores) != 2 or faces[0][1] != faces[1][1]
            or faces[0][1] % 1 != .5 or not 28. <= faces[1][0]-faces[0][0] < 32.5
            or sorted(x % 1 for x, _, _ in faces) != [0., .5]):
        return False
    for (x, y, before), (cx, cy) in zip(faces, sorted(cores)):
        narrow = x % 1 == .5
        if cx != x or cy-y != (5.5 if narrow else 5.) or before.shape != (8, 4, 3):
            return False
        row, col = int(y), int(x)
        after = image[row-1:row+7, col-2:col+2]
        if after.shape != before.shape:
            return False
        strips = np.stack((before, after)).astype(np.int16)
        lens = slice(2 if narrow else 1, 3)
        b, g, r = strips[0, 1, lens].T
        if (not ((r >= 230) & (r-g >= 48) & (b < 160)).all()
                or strips[1, :2, 1:3].max() > 160
                or (r-strips[1, 1, lens, 2]).min() < 92):
            return False
        # Require a steady, unlit centre, separators on both sides, and
        # no shifted background. The lamp halo can fill the bottom rows.
        diff = cv2.absdiff(before, after)
        if (diff[2:6].max() > 35 or diff[:, ::3].max() > 35
                or np.median(diff[:, ::3]) > 12 or strips[:, 3:5, lens].max() > 155
                or strips[0, 6:, lens].max() > 150):
            return False
        b, g, r = strips[:, 2:6:3, 1:3].transpose(3, 0, 1, 2)
        if not ((r >= 165) & (g >= 135) & (r > g) & (g-b >= 65)).any(axis=2).all():
            return False
        b, g, r = strips[1, 6:8 if narrow else 7, lens].reshape(-1, 3).T
        if (g.max() < 245 or not ((g >= 228) & (g-r >= 16) & (g-b >= 48)
                                   & (b >= 115) & (r >= 145)).all()
                or (g-strips[0, 6:8 if narrow else 7, lens, 1].reshape(-1)).min() < 85):
            return False
        blue, green, red = strips[1].transpose(2, 0, 1)
        if ((red >= 225) & (red-green >= 48)).any() or (green[:6] >= 230).any():
            return False
    return True


def _mixed_row_change(image, faces, cores):
    """Two compact red apertures of unequal sampled height in fixed housings."""
    if len(faces) != 2 or len(cores) != 2 or abs(faces[0][1]-faces[1][1]) != .5:
        return False
    if all(len(face) == 8 for _, _, face in faces):
        return _paired_disc_change(image, faces, cores)
    # A horizontal and a vertical two-pixel aperture can keep their
    # respective orientations. Require exact columns and unchanged paint
    # at BOTH separators in this case, with no tolerance for a shifted head.
    retained = all(px == cx and (cy-py == (4. if py % 1 else 5.))
                   and px % 1 != py % 1 for (px, py, _), (cx, cy) in zip(faces, sorted(cores)))
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        # Both lower cores must occupy two columns on the same projected
        # row. The upper aperture can occupy one or both of those columns.
        x, y = int(px), int(py)
        if len(before) != 7 or (not retained and (cx % 1 or abs(cx-px) > .5 or cy != int(cy)+.5
                or int(cy)-y != (5 if py % 1 else 4))):
            return False
        after = image[y-1:y+6, x-2:x+2]
        if after.shape != before.shape:
            return False
        upper = np.s_[1:2, 1:3] if py % 1 else np.s_[:2, 2:3]
        # A one-column upper core can lie above either lower column.
        left = int(cx)-x+1
        cols = slice(left, left+2)
        lower = np.s_[5:6 if py % 1 else 7, upper[1]] if retained else np.s_[int(cy)-y+1, cols]
        b, g, r = cv2.split(before[upper].astype(np.int16))
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        b, g, r = after[lower].reshape(-1, 3).astype(np.int16).T
        if not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)).all():
            return False
        if (before[lower].max() > (145 if retained else 125) or after[upper].max() > 150
                or np.ptp(after[upper], axis=-1).max() >= 55):
            return False
        middle = after[3 if retained else int(cy)-y-1, upper[1]]
        if middle.max() >= 165 or np.ptp(middle, axis=-1).max() >= 65:
            return False
        # Keep the rest of each face fixed, including the separator above
        # the lower slot. A new light, glare or a camera shift vetoes the vote.
        if retained:
            if (middle.max() >= 105 or np.ptp(before[lower], axis=-1).max() >= 55
                    or (before[upper][:, :, 2].astype(np.int16)-after[upper][:, :, 2]).min() < 90):
                return False
            divider = after[2:5:2, upper[1]].reshape(-1, 3).astype(np.int16)
        else:
            divider = after[int(cy)-y, cols].astype(np.int16)
        b, g, r = divider.T
        if not ((r > 175) & (g > 133) & (r > g) & (g-b >= 55)).all():
            return False
        delta = cv2.absdiff(before, after)
        delta[upper] = delta[lower] = 0
        if delta.max() > 32:
            return False
    return True


def _resampled_rim(before, after, green):
    """A narrow rim can move across a pixel without moving either aperture."""
    if before.shape != (9, 4, 3) or green.shape != (3, 2) or green.sum() != 4:
        return False
    old = before[:, 1:3].astype(np.int16)
    new = after[:, 1:3].astype(np.int16)
    # The top divider must stay anchored across both lens columns. There
    # must also be an identifiable lower separator and two unlit middle rows.
    b, g, r = new.transpose(2, 0, 1)
    rim = (r > 175) & (g > 133) & (r > g+10) & (g-b >= 55)
    if (not rim[2].all() or np.abs(old[2]-new[2]).max() > 32 or not rim[5].any()
            or new[3:5].max() > 145 or np.ptp(new[3:5], axis=-1).max() >= 65
            or new[3:5].max(axis=-1).min(axis=1).max() > 90):
        return False
    # Reject another active colour at an edge or behind a partial green.
    b, g, r = after.astype(np.int16).transpose(2, 0, 1)
    if ((r >= 150) & (r-g >= 55) & (b < 165)).any():
        return False
    b, g, r = old[-3:].transpose(2, 0, 1)
    return not ((g > 220) & (g-r > 12)).any()


def _wide_lower_change(image, faces, cores):
    """Check two fixed upper lenses and lower discs with a one-pixel horizontal rim."""
    if len(faces) != 2 or len(cores) != 2:
        return False
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        x, y = int(px), int(py)
        if (before.shape != (9, 4, 3) or x != px or y != py
                or abs(cx-px) > .5 or cy-py != 6.5):
            return False
        after = image[y-1:y+8, x-2:x+2]
        if after.shape != before.shape:
            return False
        old, new = before.astype(np.int16), after.astype(np.int16)
        # Both upper rows have to extinguish in the original columns.
        b, g, r = old[:2, 1:3].transpose(2, 0, 1)
        red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        upper = new[:2, 1:3]
        if (red.sum() < 3 or upper[red].max() > 155 or np.ptp(upper, axis=2).max() >= 65
                or (r-upper[:, :, 2])[red].min() < 90 or upper.max() >= 210):
            return False
        b, g, r = new[-3:].transpose(2, 0, 1)
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
        chord = green[:, 1:3]
        if (not chord.all(axis=0).any() or not chord[1].all() or not _resampled_rim(before, after, chord)
                or np.abs(new[3:6, 1:3]-old[3:6, 1:3]).max() > 32
                or green.sum() != (4 if px == cx else 5)
                or (px != cx and not green[1, 0 if cx < px else 3])
                or old[-3:][green].max() > 145 or np.ptp(old[-3:][green], axis=1).max() >= 65):
            return False
    return True


def _sampled_aperture_change(image, faces, cores, rows):
    """Verify both lens transitions, including partially visible round discs."""
    if len(faces) != 2 or len(cores) != 2:
        return False
    heights = (rows, rows) if isinstance(rows, int) else rows
    if len(heights) != 2 or any(h not in (2, 3) for h in heights):
        return False
    mixed = heights[0] != heights[1]
    for (px, py, before), ((cx, cy), rows) in zip(faces, sorted(zip(cores, heights))):
        x, y = int(px), int(py)
        step = len(before)-2
        if px != cx or y != py or cy-py != step-(rows-2)*.5 or not 6 <= step <= 8:
            return False
        after = image[y-1:y+step+1, x-2:x+2]
        if before.shape != after.shape or before.shape[1] != 4:
            return False
        # Odd-width components have half-pixel centres. Test exactly the
        # columns covered by both the old upper and the new lower disc.
        end = 3 if px == x else 4
        old = before[:, 1:end].astype(np.int16)
        new = after[:, 1:end].astype(np.int16)
        b, g, r = old[:2].transpose(2, 0, 1)
        red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        # Retain the same minimum used for a previously tracked red pixel.
        # Three neighbours must pass the original saturation threshold.
        if (rows == 3 or mixed) and red.sum() >= 3:
            red |= (r >= 242) & (r-g >= 55) & (g < 196) & (b < 155)
        b, g, r = new[-rows:].transpose(2, 0, 1)
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
        if (red.sum() < end or not red.any(axis=0).all()
                or green.sum() < end or not green.any(axis=0).all()
                or not green.any(axis=1).all() or not red.any(axis=1).all()):
            return False
        if rows == 3 or mixed:
            # A partial disc needs a full vertical chord and a wider centre
            # row. Demand a complete red disc, extinguished on every pixel.
            if (step != 7 or not red.all() or green.sum() != 4
                    or not green.all(axis=0).any() or not green[1].all()
                    or (old[:2, :, 2]-new[:2, :, 2]).min() < 90
                    or new[:2].max() > (160 if mixed else 155) or new[0].max() > 100):
                return False
        elif new[:2][red].max() > 145:
            return False
        if (np.ptp(new[:2][red], axis=1).max() >= 65
                or old[-rows:][green].max() > 145 or np.ptp(old[-rows:][green], axis=1).max() >= 65):
            return False
        # Compare the full housing first. Only a fully resolved three-row
        # transition has enough information to check a resampled rim.
        delta = cv2.absdiff(before, after).max(axis=2)
        delta[:2, 1:end][red] = delta[-rows:, 1:end][green] = 0
        middle = new[1+step//2]
        if delta.max() > 32 and (rows != 3 or not _resampled_rim(before, after, green)):
            return False
        if (middle.max() > 145 or np.ptp(middle, axis=1).max() >= 65
                or middle.max(axis=1).min() >= 90):
            return False
    return True


def _unequal_disc_change(image, faces, cores):
    """Two equal-width lower discs sampled across one and two rows."""
    if len(faces) != 2 or len(cores) != 2 or faces[0][1] != faces[1][1]:
        return False
    # The centroid of a single upper scanline is half a pixel below its
    # row boundary. Compare the actual rows in both crops, not the centroid
    # distance rounded to an integer. Neither housing may move.
    single = faces[0][1] % 1 == .5
    rows = set()
    for (px, py, before), (cx, cy) in zip(faces, sorted(cores)):
        x, y = int(px), int(py)
        if (px != cx or px % 1 or py % 1 not in (0., .5)
                or before.shape != (7 if single else 8, 4, 3) or cy-y not in (5., 5.5)):
            return False
        rows.add(cy-y)
        after = image[y-1:y-1+len(before), x-2:x+2]
        if before.shape != after.shape:
            return False
        old, new = before[:, 1:3].astype(np.int16), after[:, 1:3].astype(np.int16)
        upper = slice(1 if single else 0, 2)
        b, g, r = old[upper].transpose(2, 0, 1)
        red = (r >= 242) & (r-g >= 55) & (g < 205) & (b < 165)
        if single:
            if (not red.all() or r.max() < 245 or g.max() >= 196 or b.max() >= 155
                    or new[1].max() >= 100 or np.ptp(new[1], axis=1).max() >= 60):
                return False
        elif (not red[0].all() or not red[1].any() or r[0].min() < 245
              or new[:2].max() > 155 or new[0].max() > 115
              or np.min((r-new[:2, :, 2])[red]) < 85):
            return False
        b, g, r = new[5:7].transpose(2, 0, 1)
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)
        if (not green[1].all() or green[0].sum() != int(cy-y == 5.)
                or old[5:7][green].max() > 145 or (g-old[5:7, :, 1])[green].min() < 95):
            return False
        if single and (old[5:7][green].max() >= 100 or np.ptp(old[5:7][green], axis=1).max() >= 60):
            return False
        for patch in (old, new):
            b, g, r = patch.transpose(2, 0, 1)
            paint = (r > 200) & (g > 170) & (r > g) & (g-b >= 55)
            if single:
                # No base is resolved below the lower lens. Require a dark
                # middle slot beside an uninterrupted two-row divider.
                slot = ((patch[3].max(axis=1) < 95) & (patch[4].max(axis=1) < 155)
                        & (np.ptp(patch[3:5], axis=2).max(axis=0) < 60))
                if (not paint[2].all() or not (paint[4] & paint[5] & slot[::-1]).any()
                        or patch[3].max() >= 200 or np.ptp(patch[3], axis=1).max() >= 65):
                    return False
                continue
            if (not paint[[2, 4, 7]].any(axis=1).all() or patch[3].max() > 115
                    or np.ptp(patch[3], axis=1).max() >= 60):
                return False
            if cy-py == 5.5:
                if not paint[[2, 4, 7]].all() or patch[5].max() > 150:
                    return False
            elif not paint[5, ~green[0]].all() or not paint[7, ~green[0]].all():
                return False
        delta = cv2.absdiff(before, after).max(axis=2)
        delta[upper, 1:3][red] = delta[5:7, 1:3][green] = 0
        if delta.max() > 32:
            return False
    return rows == {5., 5.5}


def _registered_column_switch(image, faces, cores):
    """Compare two fixed vertical stacks when only the inner column resolves.

    The same column must show an extinguished upper lens, a dark centre
    between unchanged separators and a newly bright two-row lower lens.
    Use the adjacent column to verify the red halo disappeared as well.
    """
    if (len(faces) != 2 or len(cores) != 2 or cores[0][1] != cores[1][1]
            or not 22.5 <= faces[1][0]-faces[0][0] < 27.5):
        return False
    for (cx, cy, old), (gx, gy) in zip(faces, sorted(cores)):
        x, y = int(cx), int(cy)
        if (old.shape != (7, 4, 3) or gx % 1 != .5 or gy != y+5.5
                or abs(gx-cx) > .5 or x < 2 or y < 1):
            return False
        now = image[y-1:y+6, x-2:x+2]
        if now.shape != old.shape:
            return False
        # Put the saturated column at index 2 on either side of the pair.
        col = int(gx)-x+2
        # A half-pixel centroid can have its halo on either side.
        adjacent = [j for j in (col-1, col+1) if old[1, j, 2] >= 235]
        if len(adjacent) != 1:
            return False
        pair = [adjacent[0], col]
        a, b = [j for j in range(4) if j not in pair]
        before, after = (p[:, [a, *pair, b]].astype(np.int16) for p in (old, now))
        delta = after-before
        if (np.abs(delta[:, ::3]).max() > 32 or np.abs(delta[2:5]).max() > 32
                or after[3, 2].max() >= 125 or after[1, 2].max() >= 145
                or before[5:, 2].max() >= 145 or (delta[:2, 1:3, 2] > -25).any()
                or delta[1, 2, 2] > -100 or delta[1, 1, 2] > -55):
            return False
        b, g, r = before[1, 1:3].T
        if (r.min() < 235 or r[1] < 245 or r[1]-g[1] < 55 or (r-g < 40).any()
                or g.max() >= 205 or b.max() >= 165):
            return False
        b, g, r = after.transpose(2, 0, 1)
        paint = (r > g) & (g >= 135) & (g-b >= 65)
        if (not paint[[2, 4], 2].all() or ((r >= 215) & (r-g >= 50)).any()
                or g[6, 2] < 241 or g[6, 2]-r[6, 2] < 23 or not 95 < b[6, 2] < 220
                or g[5, 2] < 165 or g[5, 2] < r[5, 2]-10
                or delta[6, 2, 1] < 110 or delta[5, 2, 1] < 65
                or delta[5:, 2, 0].min() < 40 or delta[5:, 1, 1].min() < 20):
            return False
    return True


def _static_middle_rim(before, after, delta):
    """Check a warm edge beside a dark middle aperture on a registered lamp."""
    # Only the eight-row housing has this two-row middle slot. The centre
    # must stay dark and the adjacent paint must be present on the red
    # exposure as well. Reject a new highlight or a change in either row.
    if before.shape != (8, 4, 3):
        return False
    middle = delta[3:5, 1:3]
    if np.abs(middle).max() > 24 or np.abs(middle[:, :, 1]).max() > 16:
        return False
    for face in (before, after):
        if face[3:5, 2].max() >= 145:
            return False
        b, g, r = face[3:5, 1].T
        luma = .299*r + .587*g + .114*b
        if not ((luma < 145) & (g < 145) & (r > g) & (r-g < 40) & (g-b >= 48)).all():
            return False
    # Require stronger current green and a larger change across both
    # lower columns. All normal lens and conflict checks still apply.
    return (after[-2, 2, 1]-after[-2, 2, 2] >= 30
            and (delta[-2, 1:3, 1] >= 85).all() and (delta[-2, 1:3, 0] >= 60).all())


def _registered_disc_pair(image, faces, cores):
    """Compare fixed housings when the lower lens is sampled on a single row.

    Register the change on both columns of each aperture. A projected
    separation can be a row too long, but the two measured separations
    must agree. The outside columns, separators and middle aperture are
    controls for camera motion, exposure changes and an active yellow.
    """
    if len(faces) != 2 or len(cores) != 2 or faces[0][1] != faces[1][1]:
        return False
    spacing = .2 * abs(faces[1][0]-faces[0][0])
    step = cores[0][1]-faces[0][1]
    if not (5 <= step <= 7 and step == int(step) and 0. <= spacing-step <= 1.):
        return False
    for (cx, cy, old), (gx, gy) in zip(faces, sorted(cores)):
        x, y = int(cx), int(cy)
        if (cx-x != .5 or cy-y != .5 or gx not in (x, cx) or gy-cy != step
                or old.shape != (int(step)+3, 4, 3) or x < 2 or y < 1):
            return False
        current = image[y-1:y-1+len(old), x-2:x+2]
        if current.shape != old.shape:
            return False
        before, after = old.astype(np.int16), current.astype(np.int16)
        delta = after-before
        if (np.abs(delta[:, ::3]).max() > 32 or np.abs(delta[2:-2]).max() > 32
                or after[1, 1:3].max() >= 145 or before[-2, 1:3].max() >= 125):
            return False
        if after[3:-3, 1:3].max() >= 155 and not _static_middle_rim(before, after, delta):
            return False
        b, g, r = before[1, 1:3].T
        if (r[1] < 245 or r[1]-g[1] < 55 or g[1] >= 205 or b[1] >= 165
                or r[0] < 175 or r[0]-g[0] < 45 or (delta[0, 1:3, 2] > -30).any()
                or delta[1, 1, 2] > -60 or delta[1, 2, 2] > -100):
            return False
        b, g, r = after.transpose(2, 0, 1)
        rims = (r > g) & (g >= 105) & (g-b >= 55)
        if (not rims[[2, -3], 1:3].all() or ((r >= 215) & (r-g >= 45)).any()
                or (g[1:-2, 1:3] >= 230).any() or g[-2, 2] < 241
                or g[-2, 2]-r[-2, 2] < 23 or not 95 < b[-2, 2] < 220
                or r[-2, 2] <= 130 or g[-2, 1] < 175 or g[-2, 1]-r[-2, 1] < 5
                or (delta[-2, 1:3, 1] < 70).any() or (delta[-2, 1:3, 0] < 40).any()
                or (delta[-1, 1:3, 1] < 20).any()):
            return False
    return True


def _lower_pair_geometry(faces, cores):
    """Identify the sampled lower apertures from a registered pair of red heads."""
    if (len(faces) != 2 or faces[0][1] != faces[1][1] or len(cores) != 2
            or round(.2*(faces[1][0]-faces[0][0])) != 7
            or cores[0][1] != cores[1][1] or sorted(cx % 1 for cx, _ in cores) != [0., .5]):
        return ()
    positions = []
    for (px, py, old), (cx, cy) in zip(faces, sorted(cores)):
        x, y = int(px), int(py)
        if (old.shape != (9, 4, 3) or y != py or cy-py != 6.5 or x < 2 or y < 1
                or abs(cx-px) > .5 or (cx == int(cx) and cx != px)):
            return ()
        positions.append((px, py, cx, cy))
    return tuple(positions)


def _bright_middle_pixels(face):
    """The middle socket occupies both rows between the two painted dividers."""
    return (face[3:5, :, 1] >= 190) | (face[3:5, :, 2] >= 220)


def _new_middle_light(image, faces, cores):
    """Veto a newly lit slot even when the lower blob changed its shape."""
    if (len(faces) != 2 or any(old.shape != (9, 4, 3) or y % 1 or abs(cx-x) > 1.5
                               or not 5.5 <= cy-y <= 7.5
                               for (x, y, old), (cx, cy) in zip(faces, sorted(cores)))):
        return False
    for px, py, old in faces:
        x, y = int(px), int(py)
        now = image[y-1:y+8, x-2:x+2]
        if now.shape != old.shape:
            return True
        # A darkened rim next to a stationary highlight cannot light the
        # socket. The changed pixel must itself be bright in this image.
        changed = cv2.absdiff(now[3:5], old[3:5]).max(axis=2) > 32
        if (changed & _bright_middle_pixels(now)).any():
            return True
    return False


def _current_lower_pair(image, positions, anchors, current_boxes):
    """Require the complete lower apertures, dark upper slots and two current boxes."""
    boxes = []
    for px, py, cx, cy in positions:
        x, y = int(px), int(py)
        # Both the upper and lower aperture must be inside the same fresh
        # detector observation. Do not promote an arrow or a stop colour.
        matched = [l for l in anchors if l.relevant and l.box in current_boxes and l.score >= .20
                   and l.shape == 'unknown' and l.color in ('off', 'green')
                   and l.box[0] <= min(cx, px)-.5 and l.box[2] >= max(cx, px)+.5
                   and l.box[1] <= y-1 and l.box[3] >= cy+.5]
        if len(matched) != 1:
            return False
        boxes.append(matched[0])
        now = image[y-1:y+8, x-2:x+2]
        if now.shape != (9, 4, 3):
            return False
        after = now.astype(np.int16)
        # Scattered warm pixels are not evidence of a dark middle slot.
        b, g, r = after.transpose(2, 0, 1)
        if (((r >= 215) & (r-g >= 45)).any() or ((r >= 245) & (g >= 230)).any()
                or g[:2].max() >= 210 or g[2:6].max() >= 230 or _bright_middle_pixels(after).any()):
            return False
        # A one-column lens has a half-integer centre.
        col = int(cx)-x+2
        cols = slice(col, col+1) if cx % 1 else slice(1, 3)
        cur = after[:, cols]
        if (np.count_nonzero((g >= 241) & (g-r >= 23)) != cur.shape[1]
                or max(cur[3:5].max(), cur[:2].max()) >= 145
                or np.ptp(cur[:2], axis=2).max() >= 65):
            return False
        b, g, r = cur[[2, 5]].transpose(2, 0, 1)
        if not ((r > g) & (g >= 135) & (g-b >= 55)).all():
            return False
        b, g, r = cur[7].T
        if (not ((g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 220)).all()
                or cur[6, :, 1].min() < 165 or (cur[6, :, 1]-cur[6, :, 2]).min() < 5):
            return False
    # Also require the independent full-height lens comparison. Do not
    # mutate any lamp or discard competing colours during this check.
    return len(boxes) == 2 and boxes[0] is not boxes[1] and any(
        vote == 'green' for _, _, vote, _, _ in _lens_pairs(image, boxes))


def _registered_lower_pair(image, faces, cores, anchors, current_boxes):
    """Additionally require a measured red-to-green change before releasing a stop."""
    positions = _lower_pair_geometry(faces, cores)
    if not positions or not _current_lower_pair(image, positions, anchors, current_boxes):
        return False
    for (px, py, old), (_, _, cx, _) in zip(faces, positions):
        x, y = int(px), int(py)
        before = old.astype(np.int16)
        delta = image[y-1:y+8, x-2:x+2]-before
        col = int(cx)-x+2
        cols = slice(col, col+1) if cx % 1 else slice(1, 3)
        prev, change = before[:, cols], delta[:, cols]
        if (np.abs(delta[2:6]).max() > 32 or delta[:2].max() > 32 or delta[6:].min() < -32
                or prev[3:5].max() >= 145 or prev[6:8].max() >= 130 or np.ptp(prev[7], axis=1).max() >= 60):
            return False
        b, g, r = prev[:2].transpose(2, 0, 1)
        red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if (not red.any(axis=0).all() or not red.any(axis=1).all() or r.min() < 235
                or (r-g).min() < 50 or change[:2, :, 2].max() > -100):
            return False
        b, g, r = prev[[2, 5]].transpose(2, 0, 1)
        if (not ((r > g) & (g >= 135) & (g-b >= 55)).all()
                or change[7, :, 1].min() < 130 or change[7, :, 0].min() < 65
                or change[6, :, 1].min() < 70 or change[6, :, 0].min() < 50):
            return False
    return True


def _single_pixel_switch(image, faces, cores):
    """Check two saturated green pixels against the complete preceding red faces.

    When a disc straddles two columns, only one may survive thresholding.
    The adjoining column must change too, with the same dark middle slot
    and stationary separators. A solitary green point is insufficient.
    """
    if _registered_disc_pair(image, faces, cores):
        return True
    if (len(faces) != 2 or len(cores) != 2 or faces[0][1] != faces[1][1]
            or not 22.5 <= faces[1][0]-faces[0][0] < 27.5):
        return False
    single = all(x % 1 == .5 for x, _, _ in faces)
    for (cx, cy, old), (gx, gy) in zip(faces, sorted(cores)):
        x, y = int(cx), int(cy)
        blended = single and gx == x
        tall = blended and gy-cy == 4.5
        if (old.shape != (7, 4, 3) or cy-y != .5 or (gy-cy != 5. and not tall)
                or (gx % 1 != .5 and not blended) or abs(gx-cx) > .5
                or x < 2 or x+2 > image.shape[1] or y < 1 or y+6 > len(image)):
            return False
        # Orient both samples with the saturated lower column on the right.
        step = 1 if int(gx) == x else -1
        before = old[:, ::step].astype(np.int16)
        after = image[y-1:y+6, x-2:x+2][:, ::step].astype(np.int16)
        delta = after-before
        if (np.abs(delta[:, ::3]).max() > 32 or np.abs(delta[2:5]).max() > 32
                or (delta[0, 1:3, 2] > 0).any() or np.abs(delta[0]).max() > (110 if single else 70)):
            return False
        b, g, r = before[1, 1:3].T
        red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if (not red[1] or (cx == x and not red[0]) or after[1, 1:3].max() >= 145
                or (delta[1, 1:3, 2][red] > -100).any()
                or before[6, 1:3].max() >= 145 or before[5, 1:3].max() >= 200):
            return False
        if single:
            # On two one-column discs the cap also loses the red halo.
            # Verify the weaker neighbouring column changes in lockstep.
            if not (r[0] >= 175 and r[0]-g[0] >= 45 and delta[1, 1, 2] <= -60
                    and (delta[0, 1:3, 2] <= -30).all() and after[0:2, 1:3].max() < 205
                    and after[3, 1:3].max() < 120 and before[6, 1:3].max() < 125):
                return False
        b, g, r = after.transpose(2, 0, 1)
        if single:
            paint = (r >= 120) & (r > g) & (g-b >= 45) & (g >= 105)
            if blended and not (g[6, 1] >= 220 and g[6, 1]-r[6, 1] >= 15):
                return False
            if tall and not (g[5, 2] >= 225 and g[5, 2]-r[5, 2] >= 10):
                return False
            if not (paint[[2, 4], 1:3].all() and paint[0, 1] and (g[5, 1:3] >= 175).all()
                    and (delta[5, 1:3, 1] >= 40).all() and (delta[5, 1:3, 0] >= 28).all()
                    and not ((r >= 215) & (r-g >= 45)).any()
                    and g[6, 2] >= 245 and g[6, 2]-r[6, 2] >= 30 and 125 < b[6, 2] < 215
                    and r[6, 2] > 145 and g[6, 1] >= 155 and g[6, 1] >= r[6, 1]-5
                    and (delta[6, 1:3, 1] >= 70).all() and (delta[6, 1:3, 0] >= 40).all()):
                return False
            continue
        rim = (r >= 125) & (r > g) & (g-b >= 55) & (g >= 105)
        if (not rim[[0, 2, 4], 1:3].all() or after[3, 1:3].max() > 130
                or ((r >= 235) & (r-g >= 50)).any()
                or ((g >= 220) & (r > g)).any()):
            return False
        if not (g[6, 2] >= 241 and g[6, 2]-r[6, 2] >= 23 and 95 < b[6, 2] < 220
                and r[6, 2] > 130 and g[6, 1] >= 175 and g[6, 1]-r[6, 1] >= 5
                and (delta[6, 1:3, 1] >= 65).all() and (delta[6, 1:3, 0] >= 40).all()
                and (g[5, 1:3] >= 155).all() and (delta[5, 1:3, 1] >= 40).all()):
            return False
    return True


def _offset_apertures(image, faces, cores):
    """Two adjacent rows can win the red centroids of a level pair.

    Register each housing on its new lower disc. Both middle sockets,
    including the paint on either side, must remain fixed and unlit.
    """
    if len(faces) != 2 or len(cores) != 2:
        return False
    mixed = all(old.shape == (9, 4, 3) for _, _, old in faces)
    if mixed:
        # With a one-row core on one housing and a two-row core on
        # the other, use the common raster rows of the physical lenses.
        if (abs(faces[0][1]-faces[1][1]) != .5
                or int(cores[0][1]) != int(cores[1][1])
                or max(y for _, y in cores)-min(y for _, y in cores) > .5):
            return False
    elif abs(faces[0][1]-faces[1][1]) != 1. or cores[0][1] != cores[1][1]:
        return False
    for (px, py, old), (cx, cy) in zip(faces, sorted(cores)):
        if mixed:
            if (cx % 1 or px != cx or int(cy)-py not in (6., 6.5)):
                return False
        elif (old.shape != (10, 4, 3) or cx % 1 or cy % 1 or py % 1
              or abs(cx-px) > .5 or cy-py not in (7., 8.)):
            return False
        x, y = int(px), int(py)
        start = int(cx)-x+1
        cols = slice(start, start+2)
        now = image[y-1:y-1+len(old), x-2:x+2]
        if now.shape != old.shape:
            return False
        # Scan along the same two columns in both camera exposures.
        before, after = old.astype(np.int16), now.astype(np.int16)
        low = int(cy)-y
        start = low-6 if mixed else 0
        upper, lower = np.s_[start:start+2, cols], np.s_[low:low+2, cols]
        b, g, r = before[upper].transpose(2, 0, 1)
        red = (r >= 240) & (r-g >= 55) & (g < 205) & (b < 165)
        if mixed:
            if (not red[0].all() or r[0].min() < 245 or r[1].min() < 190
                    or (r[1]-g[1]).min() < 40 or after[upper][0].max() >= 125
                    or after[upper][1].max() >= 165 or (r-after[upper][:, :, 2] < 65).any()):
                return False
        elif (red.sum() < 3 or r.max() < 245 or after[upper].max() >= 215
                or after[upper].max(axis=2).min(axis=0).max() > 135
                or (after[upper][red, 2] > r[red]-55).any()):
            return False
        b, g, r = after[lower].transpose(2, 0, 1)
        green = (g >= (232 if mixed else 241)) & (g-r >= 15) & (r > 130) & (b > 95) & (b < 231)
        if mixed and ((g[1] < 241).any() or before[lower].max() >= 145
                      or (g-before[lower][:, :, 1] < 75).any()):
            return False
        if (green.sum() < 3 or (green & (g-r >= 23)).sum() < 2 or not green[int(mixed)].all()
                or (g < 185).any() or (r-g > 12).any() or (b >= 231).any()
                or before[lower][green].max() >= 145 or (g[green]-before[lower][green, 1] < 90).any()):
            return False
        band = slice(low-4, low) if mixed else slice(low-5, low-1)
        sockets = after[band, cols]
        b, g, r = sockets[[0, -1]].transpose(2, 0, 1)
        if (not ((r >= 145) & (r > g) & (g-b >= 55)).all()
                or sockets[1:3].max() >= 145 or np.abs(after[band]-before[band]).max() > 32
                or ((after[:, :, 2] >= 200) & (after[:, :, 2]-after[:, :, 1] >= 45)).any()):
            return False
    return True


def _fixed_column_change(image, faces, cores):
    """Check a one-column red-to-green change against two fixed, complete housings."""
    if (len(faces) != 2 or len(cores) != 2 or faces[0][1] != faces[1][1]
            or not 20. <= faces[1][0]-faces[0][0] <= 22.):
        return False
    for (x, y, old), (cx, cy) in zip(faces, sorted(cores)):
        if (x % 1 != .5 or y % 1 != .5 or (cx, cy) != (x, y+4.)
                or old.shape != (7, 4, 3)):
            return False
        col, row = int(x), int(y)
        now = image[row-1:row+6, col-2:col+2]
        if now.shape != old.shape:
            return False
        pair = np.stack((old, now)).astype(np.int16)
        b, g, r = pair[:, :, 2].transpose(2, 0, 1)
        if not (r[0, 1] >= 245 and r[0, 1]-g[0, 1] >= 60 and b[0, 1] < 155
                and g[1, 5] >= 245 and g[1, 5]-r[1, 5] >= 28 and 120 <= b[1, 5] <= 205
                and r[1, 5] >= 145):
            return False
        # The cap and both dividers are visible in both exposures. Keep
        # the middle aperture dark and compare the background separately
        # from the halo at the foot, which brightens with the green lamp.
        paint = (r >= 155) & (g >= 130) & (r > g) & (g-b >= 65)
        dark = pair[:, 3, 2].max() < 100 and max(pair[0, 5, 2].max(), pair[1, 1, 2].max()) < 110
        if (not dark or not paint[:, :5:2].all() or g[1, 6] < g[0, 6]+45
                or g[1, 6] > 190 or r[1, 6] > g[1, 6]):
            return False
        diff = cv2.absdiff(old, now)
        if (diff[0:5:2, 2].max() > 40 or diff[3].max() > 30 or diff[:5, ::3].max() > 32
                or np.median(diff[:, ::3]) > 12):
            return False
        # Never let the yellow housing conceal a competing aperture.
        blue, green, red = pair[1].transpose(2, 0, 1)
        if (((red >= 230) & (red-green >= 50)).any()
                or ((green >= 230) & (red >= 215) & (green-blue >= 55)).any()
                or np.count_nonzero(green >= 240) != 1):
            return False
    return True


def _stationary_change(image, faces, cores):
    """Check a red-to-green transition against unchanged sunlit housings."""
    if _offset_apertures(image, faces, cores):
        return True
    if faces[0][1] % 1 != faces[1][1] % 1:
        return _mixed_row_change(image, faces, cores)
    expected = .2*abs(faces[0][0]-faces[1][0])
    # Near a sampling boundary the centre-to-centre spacing lies between
    # rows. Only correct the projection when both measured heads agree.
    short_projection = (6.5 <= expected <= 7. and len(faces) == len(cores) == 2
                        and all(px == cx == int(px) and y == int(y) and cy-y == 6.
                                and len(patch) == 9 for (px, y, patch), (cx, cy)
                                in zip(faces, sorted(cores))))
    # The same foreshortening occurs on a narrower lens. Both columns
    # must switch in place, with a fixed base and two dark middle rows.
    separation = round(expected)-1
    vertical_pair = (4.5 <= expected <= 6. and separation in (4, 5) and len(faces) == len(cores) == 2
                     and all(px == cx and px % 1 == .5 and y == int(y) and cy-y == separation
                             and len(patch) == separation+3 for (px, y, patch), (cx, cy)
                             in zip(faces, sorted(cores))))
    lit_area = 0
    visible_base = False
    for (px, y, before), (cx, cy) in zip(faces, sorted(cores)):
        x, step = int(px), len(before)-2
        if y % 1 == .5:
            # The previous upper aperture and this lower one must cover
            # exactly the same columns. Require both housings at this scale.
            if step == 5 and px == cx == x and cy-y == 5. and abs(expected-5.) <= .6:
                row = int(y)
                after = image[row-1:row+6, x-2:x+2]
                if before.shape != after.shape or not _separated_rows_change(before, after):
                    return False
                lit_area += 2
                continue
            if not (px == cx and cy-y == 4. and abs(expected-4.) <= 1. and step == 5):
                return False
            row = int(y)
            after = image[row-1:row+6, x-2:x+2]
            cols = slice(1 if px == x else 2, 3)
            if after.shape != before.shape or not _single_row_change(
                    before, after, cols, foreshortened=round(expected) == 4):
                return False
            lit_area += cols.stop-cols.start
            continue
        y = int(y)
        # At larger separations the lower disc spans three scanlines.
        # Its centroid is half a pixel above the two-row projection.
        tall = step == 8
        one_row = cy != int(cy) and not tall
        if px != cx:
            return False
        if tall:
            if px != x or cy != y+step-.5:
                return False
        elif not (short_projection or vertical_pair) and (abs(cy-y-expected) > 1. if one_row else cy != y+step):
            return False
        after = image[y-1:y+step+1, x-2:x+2]
        if before.shape != after.shape or after.shape[1] != 4:
            return False
        # The lower lens must occupy the very same columns as the top one.
        cols = slice(1 if px == x else 2, 3)
        upper = np.s_[:2, cols]
        b, g, r = cv2.split(before[upper].astype(np.int16))
        red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if (red.sum() < 2 or not red.any(axis=0).all() or after[upper][red].max() > 145
                or np.ptp(after[upper][red], axis=1).max() >= 65):
            return False
        start = int(cy)-y+int(one_row)
        height = 3 if tall else 1 if one_row else 2
        lower = np.s_[start:start+height, cols]
        b, g, r = cv2.split(after[lower].astype(np.int16))
        green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
        if vertical_pair:
            b0, g0, r0 = after[-1, 2].astype(np.int16)
            # With an extra row between the lenses, require a measured
            # divider and a dark upper and lower socket in the off phase.
            middle = after[start-2:start, 2]
            if separation == 5:
                blue, yellow, warm = after[2, 2].astype(np.int16)
                if (not (warm > yellow >= 135 and yellow-blue >= 55)
                        or after[upper].max() >= 90 or before[lower].max() >= 90):
                    return False
            elif middle[0].max() >= 90:
                return False
            if (not green.all() or not (r0 > g0 >= 135 and g0-b0 >= 55)
                    or before[lower].max() > 145 or np.ptp(before[lower], axis=-1).max() >= 60
                    or middle.max() > 145 or np.ptp(middle, axis=1).max() >= 60
                    or np.min(g-before[lower][:, :, 1]) < 90
                    or np.min(before[upper][:, :, 2].astype(int)-after[upper][:, :, 2]) < 90):
                return False
            change = cv2.absdiff(before, after)
            change[upper] = change[lower] = 0
            if change.max() > 32:
                return False
            lit_area += int(green.sum())
            continue
        if short_projection:
            # Distinguish a complete foreshortened housing from a cut
            # aperture. Require both separators and a visible base below
            # the measured lens. Check their stability in the delta below.
            b0, g0, r0 = after[[2, 5, 8], cols].astype(np.int16).transpose(2, 0, 1)
            paint = (r0 > 175) & (g0 > 133) & (r0 > g0) & (g0-b0 >= 55)
            if (red.sum() < 3 or green.sum() < 3 or before[lower][green].max() > 145
                    or not paint[0].all() or not paint[1].any()):
                return False
            visible_base |= bool(paint[2].all())
            if not paint[2].all():
                # A base lost in shadow must have a continuous side rim
                # beside two fully resolved apertures on this same head.
                side_b, side_g, side_r = after[:, (0, 3)].astype(np.int16).transpose(2, 0, 1)
                side = (side_r > side_g) & (side_g >= 165) & (side_g-side_b >= 55)
                if not (red.all() and green.all() and side.all(axis=0).any()):
                    return False
            if not paint[1].all() and (not paint[2].all() or after[5, cols][~paint[1]].max() > 95):
                return False
        if tall and (not green.all() or red.sum() < 3 or np.ptp(before[lower], axis=-1).max() >= 60):
            return False
        if not green.any(axis=0).all() or (not one_row and green.sum() < 3):
            return False
        # On a fully resolved 2x2 lens, use the same neutral-background
        # check as for a taller lamp. Require an actual rise on all four
        # green pixels, not just an absolute brightness threshold.
        complete = (green.shape == (2, 2) and green.all() and red.sum() >= 3
                    and np.ptp(before[lower], axis=-1).max() < 60
                    and np.min(g-before[lower][:, :, 1]) >= 90)
        neutral_corner = (short_projection and green.sum() == 3 and paint[2].all()
                          and before[lower][~green].min() >= 145
                          and before[lower][~green].max() <= 220
                          and np.ptp(before[lower][~green]) <= 45
                          and np.ptp(after[lower][~green]) <= 45)
        if not neutral_corner and (before[lower].max() > (155 if tall or complete else 145)
                                   or after[lower][~green].max(initial=0) > 145):
            # A lower corner can be a fixed piece of the yellow rim. It
            # must be present and unchanged in both images. Require all
            # four upper pixels to extinguish and all three other lower
            # pixels to switch from dark to green on the same columns.
            if (green.shape != (2, 2) or green.sum() != 3 or not green[0].all()
                    or not red.all() or before[lower][green].max() > 145):
                return False
            rim = before[lower][~green].astype(np.int16)
            blue, green_channel, red_channel = rim[0]
            if (not (red_channel > green_channel >= 175 and green_channel-blue >= 55)
                    or np.abs(after[lower][~green]-rim).max() > 12):
                return False
        # Only the two measured apertures may change. A shifted casing,
        # surviving red or newly lit middle aperture still vetoes release.
        delta = cv2.absdiff(before, after).max(axis=2)
        delta[upper][red] = delta[lower][green] = 0
        middle = after[int((y+cy)*.5)-y+1, cols]
        if (delta.max() > 32 or np.ptp(middle, axis=1).max() >= 65
                or middle.max(axis=1).min() >= (100 if one_row else 85)):
            return False
        lit_area += int(green.sum())
    return lit_area >= 3 and (not short_projection or visible_base)


def _shaded_switch(image, faces):
    """Extra checks after a stationary colour change under a dim divider."""
    for cx, cy, before in faces:
        if cx % 1 or cy % 1 or len(before) != 8:
            return False
        x, y = int(cx), int(cy)
        after = image[y-1:y+7, x-1:x+1]
        b, g, r = before[:2, 1:3].astype(np.int16).transpose(2, 0, 1)
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return False
        # Both two-pixel upper rows must go dark. Neither of the middle
        # rows can light up. Preserve the dividers above and below them.
        if (after[:2].max() >= 90 or after[3:5].max() >= 100 or before[6, 1:3].max() >= 90):
            return False
        b, g, r = after[[2, 7]].astype(np.int16).transpose(2, 0, 1)
        if not ((r >= 130) & (r > g) & (g >= 98) & (g-b >= 55)).any(axis=1).all():
            return False
    return True


def _compact_phase_conflict(mask):
    """Treat a connected 2-pixel warm patch as a lit slot, not a rim glint."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return False
    if mask.ndim == 1:
        return bool(mask.sum() <= 1 or (mask[:-1] & mask[1:]).any())
    return bool(mask.sum() <= 1 or (mask[:-1] & mask[1:]).any()
                or (mask[:, :-1] & mask[:, 1:]).any())


def _green_transition_pair(image, cores, previous, r, g, b, x0, y0):
    """Accept compact green after red when the lower lens overlapped the red frame."""
    if len(cores) != 2 or len(previous) != 2:
        return False
    lit = 0
    for (cx, cy), (px, py) in zip(sorted(cores), sorted(previous)):
        col, upper, lower = int(cx)-x0, int(py)-y0, int(cy)-y0
        if (abs(cx-px) > 1.5 or not 4 <= lower-upper <= 7
                or not 1 <= col < g.shape[1]-1 or upper < 1 or lower+1 >= len(g)):
            return False
        stripe = slice(col-1, col+2)
        upper_band = np.s_[upper-1:lower-1, stripe]
        red = ((r[upper_band] >= 220) & (r[upper_band]-g[upper_band] >= 35)
               & (r[upper_band]-b[upper_band] >= 55))
        amber = ((r[upper_band] >= 225) & (g[upper_band] >= 165)
                 & (r[upper_band] > g[upper_band]))
        dim_rim = ((g[upper_band] >= 70) & (g[upper_band] < 130)
                   & (r[upper_band] < 145) & (b[upper_band] < 180))
        span = abs(previous[0][0]-previous[1][0])
        dim_conflict = _compact_phase_conflict(dim_rim)
        # The rendered lower edge can leave a two-pixel horizontal dark rim
        # immediately above the green core. It is a housing edge when it is
        # confined to the last row of the upper slot.
        if dim_rim[-1].any() and not dim_rim[:-1].any():
            dim_conflict = False
        elif (23.5 <= span <= 25.5 and dim_rim.sum() == 1
              and (red.any() or amber.any())
              and not _compact_phase_conflict(red)
              and not _compact_phase_conflict(amber)):
            # At this compact render scale, one isolated dim sample can sit
            # inside the alternating warm housing rim. A real lit slot still
            # has a connected red or amber core and remains a conflict.
            dim_conflict = False
        if (_compact_phase_conflict(red) or _compact_phase_conflict(amber)
                or dim_conflict):
            return False
        dark = np.maximum(np.maximum(r[upper_band], g[upper_band]), b[upper_band]) < 75
        green = ((g[lower-1:lower+1, stripe] >= 241)
                 & (g[lower-1:lower+1, stripe]-r[lower-1:lower+1, stripe] >= 23)
                 & (r[lower-1:lower+1, stripe] > 130)
                 & (b[lower-1:lower+1, stripe] > 95)
                 & (b[lower-1:lower+1, stripe] < 231))
        warm = ((r[upper_band] >= 145) & (g[upper_band] >= 90)
                & (r[upper_band]-b[upper_band] >= 35))
        divider_rows = (lower-4, lower-2)
        divider = ((r[divider_rows, col-1:col+2] >= 145)
                   & (g[divider_rows, col-1:col+2] >= 90)
                   & (r[divider_rows, col-1:col+2]-b[divider_rows, col-1:col+2] >= 35))
        foot = ((r[lower+1, col-1:col+2] >= 100)
                & (g[lower+1, col-1:col+2] >= 80)
                & (r[lower+1, col-1:col+2]-b[lower+1, col-1:col+2] >= 35))
        relaxed = (23.5 <= span <= 25.5 and dark.sum() >= 4 and warm.any()
                   and green.sum() >= 2 and (divider.any() or foot.any()))
        strict = (dark.sum() >= 2 and warm.any()
                  and divider.any(axis=1).all() and foot.any()
                  and green.sum() >= 2)
        if not (strict or relaxed):
            return False
        lit += int(green.sum())
    return lit >= 4


def _soft_upper_pair(image, previous):
    """Recheck a moving red pair when each upper aperture spreads across pixels."""
    (left, a), (right, b) = sorted(previous)
    if not (24. <= right-left <= 29. and abs(a-b) <= 1.
            and 2 <= left and right+2 <= image.shape[1] and min(a, b) >= 2
            and max(a, b)+5 < len(image)):
        return ()
    peaks = []
    for cx, cy in sorted(previous):
        # A horizontal and a vertical core in the same pair can straddle
        # a row boundary. Both dark sockets must still share the same row.
        x, y = int(cx), int(max(a, b))
        strip = image[y-1:y+5, x-1:x+2].astype(np.int16)
        blue, green, red = strip.transpose(2, 0, 1)
        upper = ((red >= 210) & (red-green >= 50) & (green < 195)
                 & (green-blue >= 40) & (blue <= 140))
        rim = (red >= 145) & (green >= 115) & (red > green) & (green-blue >= 60)
        # Two measured separators and both dark apertures on the same
        # column. A single red glint on yellow paint cannot fill a disc.
        dark = strip.max(axis=2) < 130
        stack = rim[2] & dark[3] & rim[4] & dark[5]
        if (not (upper[:2].any(axis=0) & stack).any() or upper[:2].sum() < 2
                or red[:2][upper[:2]].max() < 230 or upper[2:].any()
                or strip[[3, 5], 1].max() >= 155 or green[[3, 5]].max() >= 220
                or ((green >= 210) & (green > red)).any()):
            return ()
        row, col = np.nonzero(upper[:2])
        peaks.extend(zip(row+y-1, col+x-1))
    return peaks


def _faded_upper_column(image, previous):
    """Recheck a previously observed red pair under unequal background exposure."""
    (x, y), (u, v) = sorted(previous)
    if not (20 <= u-x <= 27 and abs(y-v) <= 1 and min(x, u) >= 2
            and u+2 < image.shape[1] and min(y, v) >= 2 and max(y, v)+6 < len(image)):
        return False
    for (a, b), (c, d) in ((previous[0], previous[1]), (previous[1], previous[0])):
        if a % 1 or c % 1 != .5 or b != d or b % 1 != .5:
            continue
        col, row, peer = int(a), int(b), int(c)
        wide = image[row:row+5, col-1:col+1].astype(np.int16)
        narrow = image[row-1:row+6, peer].astype(np.int16)
        blue, green, red = wide.transpose(2, 0, 1)
        strong = (red >= 245) & (red-green >= 55) & (green < 205) & (blue < 165)
        rim = (red >= 220) & (green >= 180) & (red-green >= 10) & (green-blue >= 55)
        if not (strong[0].all() and rim[1].all() and rim[3].any()
                and wide[[2, 4]].max() < 110):
            continue
        blue, green, red = narrow.T
        # The single pale upper pixel must lie below an ochre cap
        # and above a dark slot, with a separate lower divider.
        paint = (red >= 225) & (green >= 185) & (red > green) & (green-blue >= 55)
        if (paint[0] and paint[4] and narrow[2].max() < 85
                and narrow[5:].max() < 190 and narrow[5:].max(axis=1).min() < 120
                and red[1] >= 240 and 38 <= red[1]-green[1] <= 54
                and 135 <= blue[1] < 185 and green[1]-blue[1] >= 30):
            return True
    return False


def _split_upper_pair(image, faces, lamps, detections):
    """Track an upper disc split over two rows on both moving housings."""
    if (len(faces) != 2 or not 22.5 <= faces[1][0]-faces[0][0] < 27.5
            or faces[0][1] != faces[1][1] or faces[0][1] % 1 != .5
            or any(cx % 1 or patch.shape != (7, 4, 3) for cx, _, patch in faces)):
        return None
    pair = sorted((l for l in lamps if l.relevant and l.color != 'off'), key=lambda l: l.box[0])
    if len(pair) != 2:
        return None
    heads = []
    for (cx, cy, before), lamp in zip(faces, pair):
        if (lamp.color != 'yellow' or not _divided_anchor(lamp, [(cx, cy)])
                or not any(tuple(ob.box) == lamp.box and _current_detection(ob) for ob in detections)):
            return None
        b, g, r = before[1, 1:3].astype(np.int16).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return None
        # Rounding can move a housing by one column. Require exactly
        # one complete two-column disc inside this detection.
        x, y = int(cx), int(cy)
        if not (2 <= x <= image.shape[1]-2 and 1 <= y < len(image)-5
                and y-2.5 <= lamp.box[1] <= y-1):
            return None
        b, g, r = image[y-1:y+1, x-2:x+2].astype(np.int16).transpose(2, 0, 1)
        top = ((r >= 200) & (r-g >= 48) & (g-b >= 38) & (g < 205) & (b < 145)).all(axis=0)
        centers = np.flatnonzero(top[1:] & top[:-1])+x-1
        if len(centers) != 1 or not lamp.box[0]+1 <= centers[0] <= lamp.box[2]-1:
            return None
        heads.append((int(centers[0]), float(y)))
    now = np.stack([image[int(y)-1:int(y)+6, x-1:x+1] for x, y in heads]).astype(np.int16)
    b, g, r = now.transpose(3, 0, 1, 2)
    rim = (r >= 145) & (r > g) & (g >= 115) & (g-b >= 65)
    if (not (r[:, :2].max(axis=(1, 2)) >= 235).all()
            or not (r[:, :2] >= 245).all(axis=(1, 2)).any()
            or not rim[:, 2::2].all() or now[:, 3:6:2].max() >= 175
            or (g[:, 2:] >= 220).any() or (g[:, 2:] > r[:, 2:]+10).any()):
        return None
    for lamp in pair:
        lamp.color, lamp.shape = 'red', 'round'
        lamp.size_pair_px = tuple(heads)
        lamp.size_px = (heads[1][0]-heads[0][0])/3.*.22
    return tuple(heads)


def _split_red_sample(image, faces, anchors):
    """Check a red aperture split across two scanlines against its unchanged peer."""
    if (len(faces) != 2 or not 22 <= faces[1][0]-faces[0][0] <= 27
            or faces[0][1] != faces[1][1] or faces[0][1] % 1 != .5
            or sorted(x % 1 for x, _, _ in faces) != [0., .5]):
        return None
    sample = None
    for cx, cy, before in faces:
        x, y = int(cx), int(cy)
        if (before.shape != (7, 4, 3) or y < 1 or y+6 > len(image)
                or x < 2 or x+2 > image.shape[1]
                or not any(l.box[0] <= cx <= l.box[2] and l.box[1] <= cy-1
                           and cy+4 <= l.box[3] and l.color not in ('green', 'red')
                           for l in anchors)):
            return None
        # A single-column peer must still have two strict red samples.
        # The wider top must have been measured in both columns before
        # one column faded. Do not seed a new stop or infer a green.
        columns = slice(2 if cx % 1 else 1, 3)
        b, g, r = before[1, columns].astype(np.int16).T
        if not ((r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)).all():
            return None
        strip = image[y-1:y+6, x-2:x+2].astype(np.int16)
        b, g, r = strip.transpose(2, 0, 1)
        if ((g[2:] >= 225).any() or ((r[2:] >= 235) & (b[2:] >= 115)).any()
                or ((g[2:] > r[2:]+10) & (g[2:] >= 160)).any()):
            return None
        # Verify both dark slots and both dividers on the actual column.
        dark = strip.max(axis=2) < 110
        rim = (r >= 145) & (g >= 115) & (r-g >= 10) & (g-b >= 55)
        stack = dark[3] & dark[5] & rim[2] & rim[4]
        strong = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
        if cx % 1:
            if not stack[2] or not strong[:2, 2].all():
                return None
        else:
            faded = (stack & (r[0] >= 200) & (r[0]-g[0] >= 65) & (g[0]-b[0] >= 30)
                     & (r[1] >= 240) & (r[1]-g[1] >= 40) & (g[1]-b[1] >= 55)
                     & (g[1] < 205) & (b[1] < 130))
            if faded.sum() != 1 or not faded[1:3].any() or strong[:2, 1:3].any():
                return None
            sample = (y, x-2+int(faded.argmax()))
    return sample


def _simulator_heads(image, lamps, prior_red=None, *, red_only=False, allow_new_green=True,
                     follow_green=False, compact_pair_recheck=False, weak_red=(), red_faces=(),
                     current_boxes=(), reviewed_lower=()):
    """Two level front-facing lamp cores in the shared camera image.

    The small lower lenses can be one saturated pixel wide. Look for the
    same exposure's other core, including where the detector only found
    one of the two. Keep red and any unrelated central conflicts.
    """
    if image is None:
        return False
    height, width = image.shape[:2]
    if width < 320 or height < 240:
        return False
    # Keep native pixels for the tiny apertures. Only the search window
    # follows the image size, not the required physical pattern of the pair.
    mid = width / 2.
    x0, x1 = round(.32*width), round(.68*width)
    y0, y1 = round(.10*height), round(.49*height)
    anchors = [l for l in lamps if l.relevant and 6 <= l.box[3]-l.box[1] <= 54
               and 2 <= l.box[2]-l.box[0] <= .85*(l.box[3]-l.box[1])
               and abs(.5*(l.box[0]+l.box[2])-mid) < .15625*width]
    if not anchors and not prior_red and not weak_red:
        return False
    if prior_red and compact_pair_recheck:
        # Sample the exact same two columns. A missing detector box may
        # only be bridged by a fresh, complete pair in the current image.
        striped = _bright_rim_pair(image, prior_red)
        divided = _divided_heads(image, prior_red)
        sampled = _sampled_pair_phase(image, prior_red, red_faces)
        if not sampled and not red_only and not weak_red and not (striped or divided):
            sockets = tuple((x, y) for x, y, _ in red_faces)
            # A green core can peak on the neighbouring column of the
            # same two-pixel disc. Preserve the original sampling grid.
            if (len(sockets) == 2 and len(prior_red) == 2 and
                    (sockets == tuple(sorted(prior_red)) or
                     (follow_green and all(y == v and abs(x-u) <= 1.
                                           for (x, y), (u, v) in zip(sockets, sorted(prior_red)))))
                    and compact_socket_change(image, red_faces, sockets, lamps, current_boxes)):
                sampled, prior_red = 'green', sockets
        fixed = (sampled or striped or _one_column_pair(image, prior_red) or _pale_rim_phase(image, prior_red)
                 or (divided if divided != 'red' else None))
        if not fixed and not follow_green and _faded_upper_column(image, prior_red):
            fixed = "red"
        if (not fixed and not allow_new_green and not follow_green and len(red_faces) == 2
                and sorted(prior_red) == [(a, b) for a, b, _ in red_faces]
                and any(l.color == 'yellow' and _divided_anchor(l, prior_red) for l in anchors)
                and all(l.color == 'off' or not l.relevant or _divided_anchor(l, prior_red) for l in lamps)):
            measured = _split_upper_columns(image, prior_red)
            if measured:
                fixed, prior_red = 'red', measured
        # A small change in pitch can move both upper apertures by a row.
        # Move the reference only on two fully observed red stacks.
        if not fixed and not follow_green and 20 <= abs(prior_red[0][0]-prior_red[1][0]) <= 24:
            for delta in (-1, 1):
                shifted = tuple((x, y+delta) for x, y in prior_red)
                if _pale_rim_phase(image, shifted) == 'red':
                    fixed, prior_red = 'red', shifted
                    break
        if fixed and (not red_only or fixed == 'red'):
            def on_rim(lamp):
                x, y, right, bottom = lamp.box
                if (divided or sampled) and _divided_anchor(lamp, prior_red):
                    return True
                return (striped and lamp.shape == 'unknown' and right-x <= 4. and 5. <= bottom-y <= 8.
                        and any(x <= cx <= right and cy-2. <= y <= cy and cy+4. <= bottom <= cy+7.
                                for cx, cy in prior_red))
            if fixed == 'green' and any(l.relevant and l.color in ('red', 'yellow')
                                        and not on_rim(l) for l in lamps):
                return False
            size = max(1., abs(prior_red[0][0]-prior_red[1][0])/3.*.22)
            for cx, cy in prior_red:
                lamp = next((l for l in anchors if l.box[0] <= cx <= l.box[2]
                             and l.box[1] <= cy <= l.box[3] and (l.box[3]-l.box[1] <= 10.
                             or ((divided or sampled) and _divided_anchor(l, prior_red)))), None)
                if lamp is None:
                    lamp = TrafficLamp((cx-1.5, cy-1., cx+1.5, cy+5.), 0., relevant=True)
                    lamps.append(lamp)
                lamp.color, lamp.shape, lamp.size_px = fixed, 'round', size
                lamp.size_pair_px = tuple(sorted(prior_red))
            return tuple((cx, cy+4. if fixed == 'green' else cy) for cx, cy in prior_red)
    b, g, r = cv2.split(image[y0:y1, x0:x1].astype(np.int16))
    # A yellow casing must be present above a green core or below a red
    # one. Require similar scale, alignment and compactness on both sides.
    paint = (r > 175) & (g > 133) & (g < 226) & (b < 115) & (r > g+10)
    ochre = (r >= 130) & (r < 210) & (g >= 98) & (g < 165) & (g-b >= 70)
    rim = ochre & (r-g >= 15)
    red = (r >= 245) & (r-g >= 55) & (g < 205) & (b < 165)
    green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
    # The rendered bottom aperture can be partly covered by yellow paint.
    # Only supplement a recently confirmed pair, at BOTH predicted lower
    # apertures. The upper and middle apertures must now be dark.
    if prior_red:
        span = abs(prior_red[0][0] - prior_red[1][0])
        if 20 <= span <= 42:
            # A single distant red core can lose saturation between
            # consecutive exposures. Require the other predicted red
            # aperture to remain bright under the original threshold.
            expected = np.zeros_like(red)
            for cx, cy in prior_red:
                col, row = int(cx-x0), int(cy-y0)
                expected[max(0, row-1):row+2, col-1:col+2] = True
            if (compact_pair_recheck and not follow_green and not allow_new_green
                    and len(red_faces) == 2 and sorted(prior_red) == [(a, b) for a, b, _ in red_faces]
                    and not any(l.relevant and l.color == 'green' for l in lamps)
                    and any(l.color in ('red', 'yellow') and l.shape == 'unknown'
                            and any(l.box[0] <= x <= l.box[2] and l.box[1] <= y <= l.box[3]
                                    for x, y in prior_red) for l in anchors)):
                for row, col in _soft_upper_pair(image, prior_red):
                    if 0 <= row-y0 < len(red) and 0 <= col-x0 < red.shape[1]:
                        red[row-y0, col-x0] = True
            rows = (expected & red).any(axis=1)
            if rows.any():
                # A weak upper pixel still needs complete lamp geometry in
                # this frame and a match to the current tracked pair.
                if compact_pair_recheck and not follow_green and span <= 28:
                    if (not allow_new_green and len(red_faces) == 2
                            and sorted(prior_red) == [(a, b) for a, b, _ in red_faces]):
                        sample = _split_red_sample(image, red_faces, anchors)
                        if sample is not None:
                            row, col = sample[0]-y0, sample[1]-x0
                            if 1 <= row < len(red) and 0 <= col < red.shape[1] and expected[row, col]:
                                red[row-1:row+1, col] = True
                    pixel = paired_red_stack_pixel(r, g, b)
                    if pixel is not None and expected[pixel]:
                        red[pixel] = True
                    # A bright pair beside a single dimmer upper lens.
                    # Both housings need matching dividers and a dark
                    # middle slot in the same columns on this exposure.
                    strong = expected & red
                    for row, col in np.argwhere(strong[:, :-1] & strong[:, 1:]):
                        if row+5 >= len(paint):
                            continue
                        dark = np.maximum.reduce((r[row+2], g[row+2], b[row+2])) < 105
                        pair_cols = slice(col, col+2)
                        if not (paint[row+1, pair_cols].all() and paint[row+3, pair_cols].any()
                                and dark[pair_cols].any()):
                            continue
                        peers = np.flatnonzero(expected[row] & ~red[row] & paint[row+1]
                                               & dark & (r[row] >= 240) & (r[row]-g[row] >= 60)
                                               & (g[row] < 190) & (b[row] < 135))
                        if (len(peers) == 1 and abs(abs(peers[0]-col-.5)-span) <= 1.5
                                and paint[row+3:row+6:2, peers[0]-1:peers[0]+2].any(axis=1).all()):
                            red[row, peers[0]] = True
                red |= expected & (r >= 242) & (r-g >= 50) & (g < 196) & (b < 155)
                # At 8–10 pixels per head the bright core may be mixed
                # with a light backdrop. Require a pale red pixel at the
                # tracked top aperture, distinct from the yellow casing.
                if span <= 30:
                    # A white reflection raises all channels. Test their
                    # differences, still requiring a strict red on the same
                    # or adjacent scanline of the opposite head.
                    aligned = (rows | np.r_[rows[1:], False] | np.r_[False, rows[:-1]])
                    red |= (expected & aligned[:, None] & (r >= 240) & (r-g >= 40)
                            & (b >= 120) & (g-b >= 22))
            extra = np.zeros_like(green)
            for cx, cy in prior_red:
                col, row = int(cx-x0), int(cy-y0)
                low = row + round(.20*span)
                if row < 1 or low+2 >= len(g) or not 1 <= col < g.shape[1]-1:
                    break
                stripe = slice(col-1,col+2)
                if (g[row-1:row+2, stripe].min() > 115
                        or g[round((row+low)/2), stripe].min() > 120):
                    break
                extra[low-1:low+2, stripe] = True
            else:
                green |= extra & (g >= 226) & (g-r >= 12) & (r > 115) & (b > 80) & (b < 235)
    slim = ()
    if (compact_pair_recheck and prior_red and red_faces and not red_only
            and (sorted(prior_red) == [(px, py) for px, py, _ in red_faces] or follow_green)):
        slim = _vertical_disc_cores(image, red_faces)
        # Only supply the two measured lower components. The normal
        # conflict checks and four independent votes still apply.
        for cx, cy in slim:
            col, row = int(cx)-x0, int(cy)-y0
            if 0 <= col < green.shape[1] and 1 <= row < len(green):
                green[row-1:row+1, col] = True
    for color, mask in (("red", red), ("green", green)):
        if red_only and color != "red":
            continue
        if mask.sum() > 180:
            continue
        candidates = []
        contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cores = [cv2.boundingRect(contour) for contour in contours]
        if color == "green" and prior_red:
            # Only pair current lower cores that still sit below one of the
            # previously confirmed upper heads. An unrelated green glint in
            # the same central window cannot become the second head.
            expected = tuple(prior_red)
            filtered = []
            for core in cores:
                x, y, w, h = core
                cx, cy = x+w/2+x0, y+h/2+y0
                if any(abs(cx-ox) <= 5. and 2. <= cy-oy <= 12.
                       for ox, oy in expected):
                    filtered.append(core)
            cores = filtered
        if color == "red":
            # Contour order depends on the lowest lit pixel. Prefer the
            # two previously aligned heads over a pair with a side lamp.
            def priority(core):
                x, y, w, h = core
                center = (x+w/2+x0, y+h/2+y0)
                if prior_red:
                    return min(math.dist(center, old) for old in prior_red)
                return abs(center[0]-mid)
            cores.sort(key=priority)
        for x, y, w, h in cores:
            if max(w, h) > 14 or x < 5 or x+w+5 > mask.shape[1]:
                continue
            u, v = x+w/2+x0, y+h/2+y0
            for left, top, other, bottom in candidates:
                span = abs(left-u)
                size = span/3.
                distant = compact_pair_recheck and 15 <= span < 20
                if ((not distant and not 20 <= span <= 154) or abs(top-v) > max(2., .15*size)
                        or abs((u+left)/2-mid) > .072*width or max(w,h,other,bottom) > .50*size):
                    continue
                if (compact_pair_recheck and color == 'green' and prior_red and not allow_new_green
                        and sorted(prior_red) == [(px, py) for px, py, _ in red_faces]
                        and _new_middle_light(image, red_faces, ((u, v), (left, top)))):
                    continue
                vertical = (compact_pair_recheck and color == "green" and prior_red and red_faces
                            and w == other == 1 and h == bottom == 2 and 23 <= span <= 27
                            and all(cy % 1 == .5 and len(face) == 7 for _, cy, face in red_faces))
                if vertical and not _vertical_switch(image, red_faces, ((u, v), (left, top))):
                    continue
                if (slim and color == "green" and w == other == 1 and h == bottom == 2
                        and tuple(sorted(((u, v), (left, top)))) == slim):
                    vertical = True
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and min(w*h, other*bottom) == 1):
                    # JPEG sampling may join the lower halo to one core.
                    # Permit subpixel drift only after a confirmed switch.
                    isolated = max(w*h, other*bottom) == 1
                    blended = (sorted(((w, h), (other, bottom))) in ([(1, 1), (2, 1)], [(1, 1), (2, 2)])
                               and all(px % 1 == .5 for px, _, _ in red_faces))
                    if (isolated or blended) and all(
                            oy == py and abs(ox-px) <= (.5 if follow_green else 0.)
                            for (ox, oy), (px, py, _) in zip(sorted(prior_red), red_faces)):
                        vertical = _single_pixel_switch(image, red_faces, ((u, v), (left, top)))
                        if isolated and not vertical:
                            vertical = _registered_column_switch(image, red_faces, ((u, v), (left, top)))
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and sorted((w, other)) == [1, 2] and h == bottom == 2):
                    if (len(red_faces) == 2 and sorted(px % 1 for px, _, _ in red_faces) == [0., .5]
                            and all(py == int(py) and len(face) == 8 for _, py, face in red_faces)):
                        vertical = _matched_apertures(image, red_faces, ((u, v), (left, top)))
                        # A displaced pair can leave two dark patches at the
                        # previous locations. Never use those for release.
                        if not vertical and not allow_new_green:
                            continue
                    elif (len(red_faces) == 2 and 23 <= span < 27.5
                          and all(py == int(py) and len(face) == 7 for _, py, face in red_faces)
                          and sorted(px % 1 for px, _, _ in red_faces) == [0., .5]):
                        vertical = _matched_apertures(image, red_faces, ((u, v), (left, top)))
                    elif 22 <= span <= 28:
                        vertical = _asymmetric_switch(image, red_faces, ((u, v), (left, top)))
                narrow = (compact_pair_recheck and color == "green" and prior_red and red_faces
                          and not allow_new_green and w*h == other*bottom == 2
                          and _narrow_phase_change(image, red_faces, ((u, v), (left, top))))
                if narrow:
                    vertical = True
                elif (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and sorted(((w, h), (other, bottom))) == [(1, 2), (2, 1)]
                        and 22 <= span <= 28):
                    vertical = _mixed_row_change(image, red_faces, ((u, v), (left, top)))
                    if (not vertical and not allow_new_green and len(red_faces) == 2
                            and abs(red_faces[0][1]-red_faces[1][1]) == .5):
                        continue
                if (compact_pair_recheck and color == "green" and prior_red and len(red_faces) == 2
                        and sorted(((w, h), (other, bottom))) == [(1, 2), (2, 1)]
                        and (not allow_new_green or follow_green) and 28. <= span < 32.5
                        and not any(l.relevant and l.color == "red" for l in lamps)):
                    # On departure the tracker stores projected upper rows.
                    # Require that very projection, never a nearest neighbour.
                    positions = tuple((a, b) for a, b, _ in red_faces)
                    cores_now = ((u, v), (left, top))
                    expected = _upper_positions(cores_now, positions) if follow_green else positions
                    if tuple(sorted(prior_red)) == expected:
                        vertical = vertical or _level_disc_change(image, red_faces, cores_now)
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and ((h == bottom == 2 and sorted((w, other)) == [2, 3])
                             or (max(h, bottom) == 3 and min(h, bottom) >= 2 and w == other == 2))):
                    vertical = _sampled_aperture_change(image, red_faces, ((u, v), (left, top)), (h, bottom))
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and h == bottom == 3 and sorted((w, other)) == [2, 3]):
                    vertical = _wide_lower_change(image, red_faces, ((u, v), (left, top)))
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and max(w, other) <= 2 and h == bottom == 1
                        and all(px % 1 == .5 and not py % 1 and len(face) == 7
                                for px, py, face in red_faces)
                        and all(cy-py == 4.5 for (_, cy), (_, py, _) in
                                zip(sorted(((u, v), (left, top))), red_faces))):
                    vertical = (_narrow_upper_change(image, red_faces, ((u, v), (left, top)))
                                or _uneven_lower_rims(image, red_faces, ((u, v), (left, top))))
                    if not vertical and not allow_new_green:
                        continue
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and w == other == 2 and {h, bottom} == {1, 2} and 25 <= span <= 32):
                    vertical = _unequal_disc_change(image, red_faces, ((u, v), (left, top)))
                if (compact_pair_recheck and color == "green" and prior_red and red_faces
                        and w == h == other == bottom == 1 and (not allow_new_green or follow_green)
                        and sorted(prior_red) == [(a, b) for a, b, _ in red_faces]
                        and not any(l.relevant and l.color in ("red", "yellow")
                                    and not _divided_anchor(l, prior_red) for l in lamps)):
                    vertical = vertical or _fixed_column_change(image, red_faces, ((u, v), (left, top)))
                staggered = (compact_pair_recheck and color == "green" and prior_red and red_faces
                             and h == bottom == 2 and sorted((w, other)) == [1, 2]
                             and (not allow_new_green or follow_green)
                             and _staggered_apertures(image, red_faces, ((u, v), (left, top))))
                registered = (compact_pair_recheck and color == "green" and prior_red and red_faces
                              and w == other == 2 and max(h, bottom) <= 2
                              and all(len(patch) == 9 for _, _, patch in red_faces)
                              and _offset_apertures(image, red_faces, ((u, v), (left, top))))
                switched = vertical or staggered or registered or (compact_pair_recheck and color == "green" and prior_red and red_faces
                            and max(w, other) <= 2 and h == bottom <= 3
                            and _stationary_change(image, red_faces, ((u, v), (left, top))))
                if (follow_green and color == 'green' and reviewed_lower and h == bottom == 1
                        and sorted((w, other)) == [1, 2]
                        and tuple(sorted(((u, v), (left, top)))) == reviewed_lower):
                    # The current image resolved both lenses. This path is
                    # available only while following a confirmed green.
                    switched = True
                if (not switched and compact_pair_recheck and color == 'green' and prior_red
                        and (not allow_new_green or follow_green) and h == bottom == 1
                        and sorted((w, other)) == [1, 2] and len(red_faces) == 2
                        and all(len(face) == 9 and py == int(py) for _, py, face in red_faces)):
                    # Never fall back to counting disconnected yellow flecks
                    # when these same two registered housings disagree.
                    if (any(oy != py or abs(ox-px) > (.5 if follow_green else 0.)
                            for (ox, oy), (px, py, _) in zip(sorted(prior_red), red_faces))
                            or not _registered_lower_pair(image, red_faces, ((u, v), (left, top)),
                                                          anchors, current_boxes)):
                        continue
                    switched = True
                shaded = (switched and w == other == 2 and h == bottom == 1
                          and all(cy == py+5.5 for (_, cy), (_, py, _) in
                                  zip(sorted(((u, v), (left, top))), red_faces))
                          and _shaded_switch(image, red_faces))
                background = ([l for l in lamps if unlit_side_candidate(image, l, ((u, v), (left, top)))]
                              if (switched or follow_green) and color == 'green' else [])
                if compact_pair_recheck and color == "green" and not allow_new_green:
                    # A dim housing may be labelled amber. Veto a resolved
                    # amber lens at this level, a directional signal or red.
                    middle_y = (v+top)/2 - .10*span
                    def same_housing(lamp):
                        x1, y1, x2, y2 = lamp.box
                        if (registered and lamp.color == "yellow" and lamp.shape == "digits"
                                and 2. <= x2-x1 <= 6. and 7. <= y2-y1 <= 12.):
                            # The same two switching columns must lie completely
                            # inside this box. An adjacent amber stays a veto.
                            return any(x1 <= x-1 and x+1 <= x2 and y1 <= int(y)-7
                                       and y2 >= int(y)+1 for x, y in ((u, v), (left, top)))
                        return ((shaded or staggered) and lamp.color == "yellow" and lamp.shape == "digits"
                                and 2. <= x2-x1 <= 6. and 7. <= y2-y1 <= 12.
                                and any(x1 <= x-1 and x+1 <= x2 and y1 <= y-1 and y2 >= y+6
                                        for x, y, _ in red_faces))
                    if not prior_red or any(
                            l.relevant and l not in background and not same_housing(l)
                            and abs((l.box[0]+l.box[2]-u-left)/2) <= max(46., 1.1*span)
                            and (l.color == "red" or (l.color == "yellow" and
                                 (l.shape != "unknown" or
                                  (abs((l.box[1]+l.box[3])/2 - middle_y) <= .55*size
                                   and _distinct_amber_lens(image, l.box)
                                   and not (switched and any(l.box[0] < x < l.box[2] and l.box[1] <= y
                                             and l.box[3] >= y+len(face)-2 for x, y, face in red_faces))))))
                            for l in lamps):
                        continue
                    if span > 48 and any(abs(cx-ox) > 3. or abs(cy-oy-.2*span) > 3.
                                         for (cx, cy), (ox, oy) in
                                         zip(sorted(((u, v), (left, top))), sorted(prior_red))):
                        continue
                def casing(cx, cy):
                    a, c = round(cx-x0), round(cy-y0)
                    pad = max(3, round(size*.3))
                    start, end = ((c-round(size*.85), c) if color == "green"
                                  else (c, c+round(size*.85)))
                    # Include the rim on the far side of a tiny aperture.
                    # At 8–12 px the top or bottom rim can account for
                    # half the visible casing, especially against a pole.
                    if size <= 12.:
                        start -= 2
                        end += 2
                    region = paint[max(0,start):end, max(0,a-pad):a+pad+1]
                    return len(region) >= .55*size and np.count_nonzero(region.any(axis=1)) >= max(2, round(.20*size))
                bright_case = vertical or shaded or registered or (casing(u,v) and casing(left,top))
                def nearby(cx):
                    return next((l for l in anchors if l.box[0]-2 <= cx <= l.box[2]+2
                                 and l.box[1]-2 <= v <= l.box[3]+2
                                 and .55*size < l.box[3]-l.box[1] < 1.65*size), None)
                pair = [nearby(cx) for cx in (u,left)]
                if prior_red and color == "red":
                    old_span = abs(prior_red[0][0]-prior_red[1][0])
                    # Do not pair one tracked head with a distant red
                    # building pixel of the same height. Other detected
                    # red boxes still go through the regular classifier.
                    if 20 <= old_span <= 48 and span > 1.6*old_span and not all(pair):
                        continue
                # At long range a 3 x 8 pixel lamp sometimes drops below
                # the detector threshold. Recover only the same two cores,
                # in THIS exposure, each backed by a yellow housing.
                tracked = False
                stack_pair = False
                if distant:
                    bare_red = (color == "red" and
                                _bare_red_pair(sorted(((u, v), (left, top))), prior_red,
                                               r, g, b, x0, y0))
                    if (max(w, h, other, bottom) > 2 or
                            (not _distant_pair(sorted(((u, v), (left, top))), prior_red,
                                               color, r, g, b, x0, y0)
                             and not bare_red and not (color == 'red' and not prior_red
                                 and _one_column_pair(image, ((u, v), (left, top))) == 'red'))):
                        continue
                    # A new red must still have a detector anchor. A green can
                    # only match the last confirmed pair, never bootstrap it.
                    tracked = bool(prior_red)
                    stack_pair = True
                if prior_red and 20 <= span <= 48:
                    old = sorted(prior_red)
                    tracked = all(abs(cx-ox) <= 3. and
                                  abs(cy-oy-(.2*span if color == "green" else 0.)) <= 2.5
                                  for (cx, cy), (ox, oy) in zip(sorted(((u, v), (left, top))), old))
                    if not tracked and follow_green and allow_new_green and color == "green":
                        # On departure both heads can rise by one additional
                        # scanline together. Require the two current stacks,
                        # never use the wider gate to release a stop.
                        ordered = sorted(((u, v), (left, top)))
                        rise = [oy+.2*span-cy for (_, cy), (_, oy) in zip(ordered, old)]
                        tracked = (1.5 <= min(rise) and max(rise) <= 3.5 and max(rise)-min(rise) <= 1.
                                   and all(abs(cx-ox) <= 1.5 and _lit_lower_stack(cx, cy, span, rim, r, g, b, x0, y0)
                                           for (cx, cy), (ox, _) in zip(ordered, old)))
                    if tracked and color == "green":
                        # A confirmed pair rises and spreads after departure.
                        # Reproject on the new cores only after matching both
                        # against the previous positions. Never release red
                        # by this tracking path.
                        if follow_green and allow_new_green:
                            ordered = sorted(((u, v), (left, top)))
                            old = _upper_positions(ordered, old)
                            stack_pair = all(_lit_lower_stack(cx, cy, span, rim, r, g, b, x0, y0)
                                             for cx, cy in ordered)
                        def upper_dark(cx, cy, lower_y):
                            col, row = int(cx)-x0, int(cy)-y0
                            if not (1 <= row < len(g)-1 and 1 <= col < g.shape[1]-1):
                                return False
                            # Use the actual lower core. At long range a
                            # one-pixel error can sample the yellow rim.
                            middle = int((cy+lower_y)*.5)-y0
                            upper = np.s_[row-1:int(lower_y)-y0-1, col-1:col+2]
                            # A pale reflection on the rim can sit beside a
                            # dark aperture. Keep bright centre pixels and
                            # saturated amber anywhere across the housing.
                            amber = ((r[upper] >= 230) & (g[upper] >= 180)
                                     & (r[upper] > g[upper]))
                            conflict = red[upper] | (amber & (g[upper]-b[upper] >= 55))
                            if (_compact_phase_conflict(amber)
                                    or _compact_phase_conflict(red[upper])):
                                return False
                            return (not _compact_phase_conflict(conflict) and middle < len(g)
                                    and g[row-1:row+2, col-1:col+2].min() <= 115
                                    and g[middle, col-1:col+2].min() <= 120)
                        tracked = stack_pair or (bright_case and switched) or all(upper_dark(ox, oy, gy) for (ox, oy), (_, gy)
                                                    in zip(old, sorted(((u, v), (left, top)))))
                        if (tracked and compact_pair_recheck and prior_red
                                and _green_transition_pair(
                                    image, sorted(((u, v), (left, top))), old,
                                    r, g, b, x0, y0)):
                            # The lower lens can already be lit in the last
                            # red exposure. Keep current dark-upper and
                            # saturated-green evidence without requiring the
                            # lower patch to have changed between frames.
                            switched = True
                            stack_pair = True
                    if color == "green" and not tracked:
                        continue
                if (tracked and compact_pair_recheck and color == "red" and not bright_case
                        and not allow_new_green and not follow_green and red_faces
                        and h == bottom == 1 and sorted((w, other)) == [1, 2] and top == v
                        and any(pair) and not any(l.relevant and l.color not in ("red", "off") for l in lamps)
                        and _aligned_red_row(image, red_faces, ((u, v, w), (left, top, other)))):
                    stack_pair = True
                if (tracked and compact_pair_recheck and color == "red" and not bright_case
                        and not follow_green and not allow_new_green and red_faces
                        and sorted(((w, h), (other, bottom))) == [(1, 2), (2, 1)]
                        and (casing(u, v) or casing(left, top))
                        and not any(l.relevant and l.color not in ("red", "off") for l in lamps)
                        and _red_cores_persist(image, red_faces, ((u, v), (left, top)))):
                    stack_pair = True
                # A low-score detector hit can locate a stop signal only. It
                # cannot classify another colour or vote on a missing frame.
                if (compact_pair_recheck and color == "red" and 20 <= span <= 27
                        and w == other == 1 and h == bottom == 2 and (tracked or weak_red)
                        and _vertical_red_pair(((u, v), (left, top)), r, g, b, x0, y0)):
                    stack_pair = True
                    if not tracked and not any(pair):
                        for i, (cx, cy) in enumerate(((u, v), (left, top))):
                            anchor = next((a for a in weak_red if a.box[0] <= cx <= a.box[2]
                                           and a.box[1] <= cy <= a.box[1]+3.
                                           and a.box[3] >= cy+4.), None)
                            if anchor is not None:
                                pair[i] = TrafficLamp(tuple(anchor.box), float(anchor.score), relevant=True)
                                lamps.append(pair[i])
                                break
                if not any(pair) and not tracked:
                    continue
                if (compact_pair_recheck and color == "red" and not bright_case
                        and 22 <= span <= 26 and w == other == 2 and h == bottom == 1):
                    stack_pair = _compact_upper_pair(((u, v), (left, top)), r, g, b, x0, y0)
                # With no red history, two *independent* current detections
                # may establish the lower pair. Never use this shortcut
                # for release of an outstanding red or for a missing box.
                if (not bright_case and color == "green" and not prior_red and allow_new_green
                        and span <= 42 and all(pair) and pair[0] is not pair[1]):
                    bright_case = all(_boxed_lower_green(lamp, cx, cy, span, rim, green, r, g, b, x0, y0)
                                      for lamp, (cx, cy) in zip(pair, ((u,v), (left,top))))
                if (compact_pair_recheck and tracked and color == "green" and not bright_case
                        and not stack_pair and 20 <= span <= 27 and (not allow_new_green or follow_green)
                        and not any(l.relevant and l.color in ("red", "yellow") and
                                    abs((l.box[0]+l.box[2]-u-left)/2) <= 2*span for l in lamps)):
                    stack_pair = _compact_lower_pair(sorted(((u, v), (left, top))),
                                                     sorted(prior_red), r, g, b, x0, y0)
                if not bright_case and not stack_pair:
                    # At long range two thin, dim yellow rims can remain
                    # visible, with a dark middle lens between them. Require
                    # that structure on BOTH heads. A green additionally
                    # needs the tracked upper apertures and two lower cores.
                    if span > 42 or (color == "green" and not tracked):
                        continue
                    def dim_case(cx, cy, upper_y):
                        col, row = int(cx)-x0, int(upper_y)-y0
                        low = int(cy)-y0 if color == "green" else row+round(.2*span)
                        if row < 2 or low >= len(g) or low-row < 4:
                            return False
                        stripe = slice(col-1, col+2)
                        if not (g[row+1:low-1, stripe] < 70).any():
                            return False
                        if rim[row-2:row, stripe].any() and rim[low-2:low, stripe].any():
                            return True
                        # Both upper lenses can still have visible rims even
                        # when the bottom of a tracked housing is in shade.
                        # Only renew red from two current red cores. A bright
                        # middle or lower lens cannot support this pattern.
                        if color == "red" and tracked and 20 <= span <= 36:
                            center = (row+low)//2
                            if green[row:low+1, stripe].any():
                                return False
                            if rim[row-1, stripe].any() and rim[row+1, stripe].any():
                                return g[center, stripe].min() < 70 and g[low, stripe].min() < 70
                            # The cap may blend into the background during
                            # approach. Require the current red core, divider
                            # and two dark apertures on the very same column.
                            slots = np.s_[[center, low], stripe]
                            dark = np.maximum(np.maximum(r[slots], g[slots]), b[slots]).max(axis=0) < 70
                            divider = rim[row+1, stripe] | rim[center+1:low, stripe].any(axis=0)
                            return compact_pair_recheck and (red[row, stripe] & divider & dark).any()
                        # With a foreshortened top, require both separators
                        # and the base around a bright lower lens. This
                        # alternative is only for previously tracked heads.
                        if color != "green" or low+1 >= len(g):
                            return False
                        center = (row+low)//2
                        # A two-row lower lens can cover the lower divider.
                        # Check the active column itself against the tracked
                        # red location. Both upper slots must be dark. The
                        # divider may be on either column of the lower lens.
                        if (compact_pair_recheck and 5 <= low-row <= 7
                                and 24 <= span <= 36 and green[low-1:low+1, stripe].sum() >= 3):
                            core = green[low-1, stripe] & green[low, stripe]
                            slots = np.s_[[row, center], stripe]
                            dark = np.maximum(np.maximum(r[slots], g[slots]), b[slots]).max(axis=0) < 70
                            # Either row can be the wider one. The foot must
                            # still line up with the full two-row lit column.
                            divider = (rim[row+1:center, stripe].any(axis=0)
                                       & green[low-1:low+1, stripe].any(axis=0))
                            foot = rim[low+1, stripe] | paint[low+1, stripe]
                            if divider.any() and (core & dark & foot).any():
                                return True
                            # A shadow can hide the bottom rim. Require a
                            # full 2x2 lens, both dark slots on BOTH active
                            # columns, and two distinct dividers above it.
                            full = core & dark & rim[low-2, stripe]
                            if (full[:-1] & full[1:]).any():
                                # A subpixel divider can lose saturation.
                                # Keep the stronger rim test nearest the lens.
                                band = np.s_[row+1:center, stripe]
                                upper = ochre[band] & (r[band]-g[band] >= 8)
                                if (full & upper.any(axis=0)).any():
                                    return True
                        return (rim[row+1:center, stripe].any() and rim[low-1, stripe].any()
                                and rim[low+1, stripe].any()
                                and g[row, stripe].min() < 70 and g[center, stripe].min() < 70
                                and g[low, stripe].max() >= 241)
                    ordered = sorted(((u, v), (left, top)))
                    expected = old if color == "green" else ordered
                    if not all(dim_case(cx, cy, oy) for (cx, cy), (_, oy) in zip(ordered, expected)):
                        continue
                # Limit the vertical group to its own approach. At an
                # intersection side-facing backs can resemble arrows.
                def same_group(l):
                    return abs((l.box[0]+l.box[2]-u-left)/2.) <= max(46., 1.1*span)
                if color == "green" and any(l.color == "red" and same_group(l) for l in anchors):
                    continue
                for lamp in background:
                    lamp.relevant = False
                if color == "green" and compact_pair_recheck and allow_new_green and any(pair):
                    for lamp in lamps:
                        if (lamp.relevant and not same_group(lamp)
                                and side_paint_without_red(image, lamp, ((u, v), (left, top)))):
                            lamp.relevant = False
                middle_y = (v+top)/2 + (.10 if color == 'red' else -.10)*span
                for lamp in lamps:
                    # The face of another housing below the tracked group
                    # can be close in x. Reject only a parallel, two-tone
                    # casing well below the pair. A separate lit aperture
                    # or an unresolved amber at this level still vetoes go.
                    if (tracked and lamp.relevant and lamp.box[1] > middle_y
                            and (lamp.box[1]+lamp.box[3])/2 > middle_y+.55*size
                            and _thin_amber_edge(image, lamp, require_reflection=True)):
                        lamp.relevant = False
                    remote = abs((lamp.box[0]+lamp.box[2]-u-left)/2.) > max(80., 2.5*span)
                    # A much larger side-facing cabinet well outside the
                    # forward pair may alternate between arrow and disc.
                    side_case = (remote and span <= 48 and color == "red"
                                 and lamp.box[3]-lamp.box[1] <= 2.5*size
                                 and (lamp.box[3] <= v+size*.5 or lamp.score < .3))
                    # A side cabinet can occupy twice the height of the
                    # forward heads. Only separate it after tracking the
                    # same two lower apertures on a verified phase change.
                    # Never discard a red or a compact amber lens.
                    side_height = lamp.box[3]-lamp.box[1]
                    side_cabinet = (color == "green" and remote
                                    and abs((lamp.box[0]+lamp.box[2]-u-left)/2.) > 3.5*span
                                    and 1.8*size < side_height <= 2.5*size
                                    and lamp.box[3] < min(v, top)
                                    and ((tracked and (switched or follow_green)
                                          and (lamp.size_px >= side_height or side_casing(image, lamp)))
                                         or (allow_new_green and bright_case and any(pair)
                                             and side_casing(image, lamp))))
                    if (not same_group(lamp) and lamp.color == "yellow"
                            and (side_height <= 1.8*size or side_case or side_cabinet
                                 or (color == "green" and lamp.relevant
                                     and side_amber_reflection(image, lamp, ((u, v), (left, top)))))):
                        lamp.relevant = False
                for cx, cy, lamp in zip((u,left), (v,top), pair):
                    if lamp is None and color == 'green' and compact_pair_recheck:
                        # A box just below the anchor height cannot establish
                        # a pair. After both cores are verified, associate its
                        # own lower core rather than adding a duplicate lamp.
                        lamp = next((l for l in lamps if l.relevant and l.color == 'yellow'
                                     and l.shape == 'unknown' and 0. < l.score < .3
                                     and 5. <= l.box[3]-l.box[1] < 6. <= l.size_px
                                     and 2. <= l.box[2]-l.box[0] <= 4.
                                     and l.box[0] <= cx <= l.box[2] and cy-1 <= l.box[3] <= cy+2
                                     and l.box[1] < cy-3 and not _distinct_amber_lens(image, l.box)), None)
                    if lamp is None:
                        base = cy-size*(.8 if color == "green" else .2)
                        lamp = TrafficLamp((cx-.2*size, base, cx+.2*size, base+size), 0., relevant=True)
                        lamps.append(lamp)
                    lamp.color, lamp.shape, lamp.size_px = color, "round", max(1., size*.22)
                    lamp.size_pair_px = tuple(sorted(((u, v), (left, top))))
                return ((u,v), (left,top))
            candidates.append((u,v,w,h))
    return False


def _lens_pairs(image, lamps):
    """Compare the upper, middle and lower bands of two current lamp boxes."""
    height, width = image.shape[:2]
    votes = []
    for lamp in lamps:
        x, y, right, bottom = map(round, lamp.box)
        w, h = right-x, bottom-y
        u = (right+x)/2.
        if (not lamp.relevant or lamp.shape != "unknown" or lamp.color == "red"
                or abs(u-width/2) > .12*width or not 10 <= h <= 30
                or not 3 <= w <= .6*h or x < 0 or right > width or y < 0 or bottom > height):
            continue
        # The lens occupies the central columns. A uniform yellow back
        # plate and a reflection along its edge do not give a valid vote.
        stripe = image[y:bottom, x+w//4:right-w//4].astype(np.int16)
        blue, green, red = cv2.split(stripe)
        amber = (red > blue+30) & (green > blue+20) & (red > 115)
        if amber.mean() < .2 or not (green < 115).any():
            continue
        # Trim dark background below a loosely boxed light. Compare
        # the illuminated rows, ignoring the narrow yellow dividers.
        end = len(green)
        if green[-(h//3):].max() >= 230:
            while end > max(9, .75*h) and green[end-1].mean() < 115:
                end -= 1
        green, red = green[:end], red[:end]
        top, mid, low = np.array_split(green, 3)
        bright = (green >= 230) & (green >= red-12)
        if (np.count_nonzero(bright[-len(low):]) >= 2 and low.max() >= 237
                and low.mean() > top.mean()+24 and low.mean() > mid.mean()+12
                and not bright[:len(top)-1].any()):
            vote = "green"
        elif top.mean() > low.mean()+25 and top.mean() > mid.mean()+10 and top.max() >= 175:
            vote = "red"
        elif mid.mean() > max(top.mean(), low.mean())+25 and mid.max() >= 240:
            vote = "yellow"
        else:
            continue
        votes.append((lamp, vote, u, y, h))
    for i, (a, vote, u, y, h) in enumerate(votes):
        for b, other, v, z, k in votes[i+1:]:
            if (other == vote and abs(u-v) >= 1.5*max(h, k) and abs(y-z) <= .25*h
                    and .75*h <= k <= 1.34*h and abs((u+v)/2-width/2) <= .07*width):
                yield a, b, vote, h, k


def _paired_lenses(image, lamps):
    """Resolve small, front-facing signals despite yellow paint and JPEG chroma bleed."""
    width = image.shape[1]
    for a, b, vote, h, k in _lens_pairs(image, lamps):
        a.color = b.color = vote
        a.size_px = b.size_px = min(h, k)/3.
        if vote == "green":
            # Small off-axis yellow backs are not straight heads.
            # Keep reds, directional arrows and central conflicts.
            for lamp in lamps:
                x, _, right, _ = lamp.box
                if (lamp.color == "yellow" and lamp.shape in ("unknown", "round")
                        and lamp.box[3]-lamp.box[1] <= 1.5*max(h, k)
                        and abs((x+right)/2-width/2) > .12*width):
                    lamp.relevant = False


def _amber_artwork(image, box):
    """Return the printed face only if its colour bands have no independent light."""
    x, y, right, bottom = map(round, box)
    p = _LAMP_PAD
    if not (p <= x < right <= image.shape[1]-p and p <= y < bottom <= len(image)-p):
        return None
    crop = image[y-p:bottom+p, x-p:right+p]
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    # Check the classifier margin too. Allow a pale background along
    # the border but retain an isolated white peak, even one pixel wide.
    if (val.max() >= 240 or ((sat >= 235) & (val >= 85)).any()
            or ((sat >= 80) & (val >= 95) & ((hue < 6) | (hue > 38))).any()
            or _distinct_amber_lens(image, box)):
        return None
    pale_background = ((sat < 80) & (val >= 190)).astype(np.uint8)
    support = cv2.boxFilter(pale_background, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    if ((sat < 65) & (val >= 215) & (support < 2)).any():
        return None
    hue, sat, val = (c[p:-p, p:-p] for c in (hue, sat, val))
    third = len(val)//3
    colour = (hue >= 7) & (hue <= 35) & (sat >= 100) & (val >= 130)
    pale = (sat < 95) & (val >= 125)
    if (((sat < 65) & (val >= 210)).any() or (val < 95).mean() < .08
            or colour.mean() < .6 or (colour & (hue <= 15)).mean() < .06
            or min(colour[:third].mean(), colour[-third:].mean()) < .55
            or pale[third:-third, 1:-1].mean(axis=1).max() < .5):
        return None
    return crop[p:-p, p:-p]


def _continued_amber_artwork(image, box):
    """Check for the missing top of a print and a second copy in the same image."""
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    extra, p = w//2, _LAMP_PAD
    top = y-extra
    if not (top >= 0 and x >= p and right+p <= image.shape[1] and bottom+p <= len(image)):
        return False
    crop = image[top:bottom+p, x-p:right+p]
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    # A horizontal pale stripe at the crop boundary has to interrupt
    # broad, continuous ink. Protect a single hot, saturated or coloured
    # point, including in the margin used by the original classifier.
    warm = (hue >= 7) & (hue <= 35) & (sat >= 100) & (val >= 130)
    pale = (sat < 95) & (val >= 125)
    inner = slice(p+1, -p-1)
    middle = np.s_[extra+h//3:extra+h-h//3, inner]
    if (val.max() >= 235 or ((sat >= 220) & (val >= 85)).any()
            or ((sat >= 80) & (val >= 110) & ((hue < 6) | (hue > 38))).any()
            or ((sat < 65) & (val >= 210))[extra:-p-1, inner].any()
            or warm[:extra, inner].mean(axis=1).min() < .5 or pale[extra, inner].mean() < .5
            or warm[:-p, inner].mean() < .65 or warm[middle].mean() < .8
            or (warm & (hue <= 15))[extra:-p, inner].mean() < .07
            or (val[extra:-p, p:-p] < 95).mean() < .08):
        return False
    # The opposite edge can include a column of sky. Search a bounded
    # neighbourhood at adjacent scales, keeping the continuation in the
    # template and excluding the observed panel and its margins.
    left = max(0, x-12*w)
    strip = image[max(0, top-w):bottom+w, left:right+12*w]
    for a, b in ((1, 2), (2, 1)):
        face = image[top:bottom, x+a:right-b]
        for scale in (1., 1.125, 1.25):
            sample = cv2.resize(face, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            rows, cols = sample.shape[:2]
            if rows > len(strip) or cols > strip.shape[1]:
                continue
            scores = cv2.matchTemplate(strip, sample, cv2.TM_CCOEFF_NORMED)
            scores[:, max(0, x-left-2*w):right-left+w] = -1
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < .82:
                continue
            match = strip[v:v+rows, u:u+cols]
            if cv2.absdiff(sample, match).mean() >= 20:
                continue
            ch, cs, cv = cv2.split(cv2.cvtColor(match, cv2.COLOR_BGR2HSV))
            ink = (ch >= 7) & (ch <= 35) & (cs >= 100) & (cv >= 130)
            if (cv.max() < 225 and not ((cs >= 230) & (cv >= 85)).any()
                    and not ((cs >= 80) & (cv >= 95) & ((ch < 6) | (ch > 38))).any()
                    and not ((cs < 65) & (cv >= 215)).any() and ink.mean() >= .65
                    and (cv < 95).mean() >= .06 and ((cs < 95) & (cv >= 125))[:rows//3].mean(axis=1).max() >= .5):
                return True
    return False


def _repeated_amber_artwork(image, lamp, lamps):
    """Check a full-height arrow vote against a larger, unlit copy in this image."""
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if not (lamp.color == 'yellow' and lamp.shape in (*TURN_SHAPES, 'arrow_up') and 0. < lamp.score < .6
            and 8 <= w <= 16 and 1.75*w <= h <= 3*w and lamp.size_px >= h+_LAMP_PAD
            and all(other is lamp or other.color == 'off' for other in lamps)):
        return False
    if h <= 2.25*w and lamp.size_px >= h+2*_LAMP_PAD and _continued_amber_artwork(image, lamp.box):
        return True
    if lamp.shape == 'arrow_up' or lamp.score >= .5:
        return False
    face = _amber_artwork(image, lamp.box)
    if face is None or face.max() >= 230:
        return False
    for other in lamps:
        if other is lamp or not other.relevant or other.shape != 'unknown' or other.score < .4:
            continue
        a, b, c, d = map(round, other.box)
        if not (1.4*w <= c-a <= 3*w and max(x-c, a-right) >= c-a
                and 2.5*(c-a) <= d-b <= 4*(c-a)):
            continue
        height = round(w*(d-b)/(c-a))
        if height < h:
            continue
        full = _amber_artwork(image, other.box)
        if full is None:
            continue
        # A detector can crop the bottom of a small sign. Preserve aspect
        # ratio and slide vertically, ignoring one column of background bleed.
        scaled = cv2.resize(full, (w, height), interpolation=cv2.INTER_AREA)
        scores = cv2.matchTemplate(scaled[:, 1:-1], face[:, 1:-1], cv2.TM_CCOEFF_NORMED)
        top = int(scores.argmax())
        if scores[top, 0] >= .82 and cv2.absdiff(scaled[top:top+h, 1:-1], face[:, 1:-1]).mean() < 22:
            return True
    return False


def _paired_lower_flecks(image, lamp):
    """Reject an isolated amber casing vote. This cannot establish green."""
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .3):
        return False
    left, top, right, bottom = map(round, lamp.box)
    h, w = bottom-top, right-left
    width = image.shape[1]
    if not (5 <= h <= 8 and 2 <= w <= 4 and 1.6*w <= h <= 3*w and top >= 1
            and bottom <= image.shape[0] and abs(left+right-width) < .16*width):
        return False
    # Search for exactly two level, isolated green peaks. Require the
    # same yellow surround and dark upper aperture at both locations.
    x0, x1 = max(0, left-4*h), min(width, right+4*h)
    b, g, r = image[top:bottom, x0:x1].astype(np.int16).transpose(2, 0, 1)
    ys, xs = np.nonzero((g >= 242) & (g-r >= 28) & (g-b >= 55) & (b >= 110) & (r >= 140))
    if (len(xs) != 2 or ys[0] != ys[1] or not .55*h <= ys[0] < h-1
            or not 2*h <= xs[1]-xs[0] <= 3.5*h
            or not np.any((xs+x0 >= left) & (xs+x0 < right))
            or abs(xs.sum()+2*x0-width) > .12*width):
        return False
    row = ys[0]
    for col in xs:
        if col < 1 or col+1 >= g.shape[1]:
            return False
        area = np.s_[:, col-1:col+2]
        if (r[area].max() >= 225 or np.count_nonzero(g[area] >= 210) != 1
                or max(r[row-3, col], g[row-3, col], b[row-3, col]) >= 110):
            return False
        rims = np.s_[[row-2, row-1, row+1], col]
        if not ((g[rims] >= 110) & (g[rims]-b[rims] >= 65) & (r[rims] >= 130)).all():
            return False
    return True


def _small_lens(image, box):
    """Resolve a distant, vertically stacked simulator lamp inside the yellow case."""
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    if not (8 <= h <= 12 and 3 <= w <= min(7, .7*h)
            and 0 <= y < bottom <= image.shape[0] and 0 <= x < right <= image.shape[1]
            and abs(x+w/2-image.shape[1]/2) < .09*image.shape[1]):
        return None
    patch = image[y:bottom, x:right].astype(np.int16)
    b, g, r = cv2.split(patch)
    # An upright bank with a yellow edge, dark unlit apertures and
    # a luminous lower lens. Mere absence of orange is not a green.
    casing = (g > 130) & (g > b+18) & (r > b+25)
    if casing.sum(axis=0).max() < .55*h or not (g < 85).any():
        return None
    cut = round(.62*h)
    bright = (g >= 225) & (r-g < 22)
    if bright[:cut].any():
        return None
    for col in range(1, w-1):
        lower = g[cut:, col]
        if (bright[cut:, col].any() and np.count_nonzero(lower >= 210) >= 2
                and lower.mean() > g[:cut, col].mean()+60
                and g[:cut, col].max() < 220 and g[:cut, col].min() < 90):
            return "green"
    return None


def _oversized_amber_glare(image, lamp):
    """Reject a full-height rim or padding-sized reflection without a lens."""
    x, y, right, bottom = map(round, lamp.box)
    h, w = bottom-y, right-x
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or lamp.score >= .55
            or not (4 <= w and 1.5*w <= h and lamp.size_px >= max(1.5*w, .7*h))
            or x < 0 or y < 0 or right > image.shape[1] or bottom > image.shape[0]):
        return False
    hue, sat, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
    # An isolated pale JPEG fleck cannot account for a component as
    # tall as the whole post. Preserve dim saturated, bright and white
    # apertures, including those at the edge of the central slot.
    slot = np.s_[h//3:h-h//3, :]
    warm = ((hue <= 38) | (hue >= 160)) & (sat >= 52) & (value >= 95)
    lit = warm & ((sat >= 90) | (value >= 190))
    amber = (hue >= 14) & (hue <= 34) & (sat >= 60) & (value >= 120)
    # A long vertical border can be brighter than the whole interior
    # (posts beside banners, windows). Require continuity on the same
    # edge and reject the hypothesis if the middle has its own aperture.
    if lamp.score < .35 and lamp.size_px >= h and h >= 10:
        # On tiny detections a single column of background in the colour
        # crop can span the entire housing. Require a continuous *outside*
        # stripe and a dark face with no luminous or deeply coloured core.
        # Even a dim saturated point in the original box vetoes removal.
        if (w <= 9 and (value < 65).mean() >= .6 and value.max() < 180
                and not ((sat >= 100) & (value >= 75))[1:-1, 1:-1].any()
                and not ((sat >= 140) & (value >= 75)).any()
                and not lit[slot].any() and not amber.any()
                and 0 < x and right < image.shape[1]):
            sides = image[y:bottom, [x-1, right]]
            sh, ss, sv = cv2.split(cv2.cvtColor(sides, cv2.COLOR_BGR2HSV))
            stripe = (sh >= 12) & (sh <= 38) & (ss >= 60) & (sv >= 120)
            if stripe.mean(axis=0).max() >= .65 and sv.max() < 210:
                return True
        rim = warm[:, (0, -1)].mean(axis=0)
        center = np.s_[h//3:h-h//3, 1:-1]
        if (rim.max() >= .7 and not lit[center].any() and value[center].max() < 210
                and not _distinct_amber_lens(image, lamp.box)
                and (np.median(value[center]) < 90 or np.median(sat[center]) < 45)):
            return True
    return bool(w >= 5 and (value < 80).mean() >= .65 and value.max() < 210
                and not lit[slot].any() and not lit[1:-1, 1:-1].any()
                and amber[1:-1, 1:-1].sum() <= 1 and amber.sum() < 4)


def _amber_supported_outside(amber, support, face, pad):
    """Each amber edge sample needs supporting colour beyond the box."""
    exterior = support.astype(np.uint8)
    exterior[face] = 0
    near = cv2.dilate(exterior, np.ones((3, 2*pad+1), np.uint8))
    near |= cv2.dilate(exterior, np.ones((2*pad+1, 3), np.uint8))
    return not (amber[face] & (near[face] == 0)).any()


def _reflected_amber_border(image, box, score, shape):
    """Only peripheral colour supported by the exterior of a dark box."""
    x, y, right, bottom = map(round, box)
    h, w = bottom-y, right-x
    pad = _LAMP_PAD
    if (score >= .5 or w < 5 or h < 1.25*w or x < pad or y < pad
            or right+pad > image.shape[1] or bottom+pad > image.shape[0]):
        return False
    patch = image[y-pad:bottom+pad, x-pad:right+pad]
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    face = np.s_[pad:-pad, pad:-pad]
    inner = np.s_[pad+1:-pad-1, pad+1:-pad-1]
    amber = (hue >= 14) & (hue <= 34) & (sat >= 60) & (value >= 120)
    if amber.sum() < 6:
        return False
    # The detector may clip the side of the middle slot. Even a single
    # vivid or white-hot sample at that edge still vetoes a start.
    middle = np.s_[pad+h//3:-pad-h//3, pad:-pad]
    stop = ((hue <= 34) | (hue >= 160)) & (sat >= 100) & (value >= 120)
    white = (value >= 210) & (sat < 40)
    if stop[middle].any() or white[middle].any() or value[middle].max() >= 230:
        return False
    warm = ((hue <= 38) | (hue >= 160)) & (sat >= 52) & (value >= 105)
    # A dark panel can pick up a dim colour stripe from just outside
    # the box. Check the unpadded pixels before closing joins the stripe
    # to a glint along the bottom. Preserve even a single interior lens.
    if (score < .3 and shape == 'unknown' and w >= 8
            and (value[inner] < 75).mean() >= .8 and value[inner].max() < 105
            and not stop[face].any() and not white[pad:-pad-1, pad:-pad].any()
            and amber.sum() >= 2*amber[face].sum()):
        if _amber_supported_outside(amber, warm & (hue >= 10) & (hue <= 38), face, pad):
            return True
    if amber.sum() < 3*amber[face].sum():
        return False
    if h >= 2*w:
        # A pale, continuous reflection along a dark post can join the
        # upper border across the padding and even take on an arrow shape.
        # Require two full dark columns and no middle or upper stop core.
        body = np.s_[pad+h//4:-pad-h//4, pad+1:-pad-1]
        dark = (value[face] < 75).mean(axis=0) >= .8
        strong = ((hue <= 34) | (hue >= 160)) & (sat >= 120) & (value >= 120)
        if ((dark[1:] & dark[:-1]).any() and not strong[face].any()
                and (value[body] < 75).mean() >= .7 and value[body].max() < 150
                and not warm[body].any() and not amber[pad+h//4:-pad-h//4, pad:-pad].any()):
            return True
    if (score >= .35 or shape != 'unknown' or (value[inner] < 75).mean() < .8
            or value[inner].max() >= 200 or warm[inner].any()
            or (warm & (sat >= 145) & (value >= 120))[face].any()
            or white[face].any()):
        return False
    # Check the raw pixels before closing connects a sparse reflection
    # into an apparent lens. Each amber edge sample must have adjacent
    # support beyond the box, even if there is one dull row in between.
    return _amber_supported_outside(amber, amber, face, pad)


def _amber_background_edge(patch, pad):
    """A strip of scenery alongside a dark support can fill the padded colour vote."""
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    height, width = value.shape
    h, w = height-2*pad, width-2*pad
    middle = slice(pad+h//3, height-pad-h//3)
    amber = (hue >= 14) & (hue <= 34) & (sat >= 60) & (value >= 120)
    housing = value[pad:-pad, pad:-pad]
    inside = amber[pad:-pad, pad:-pad]
    # Before morphological closing, scattered yellow-green highlights on
    # a dark background have no contiguous middle aperture. A two-pixel
    # colour fringe and the padding can otherwise supply a whole lens.
    if 8 <= w <= 18 and w < h <= 2 * w and (housing < 80).mean() >= .68:
        face = np.s_[pad:-pad, pad:-pad]
        warm = (((hue <= 38) | (hue >= 160)) & (sat >= 50) & (value >= 100))[face]
        stop = ((hue <= 31) | (hue >= 160))[face] & warm
        rows = slice(h//3, h-h//3)
        center = np.s_[rows, (w-1)//2:w//2+1]
        # Check the unpadded core and the surrounding face independently.
        # Preserve even a single central sample, vivid warm point or
        # clipped middle aperture. Greenish edge noise isn't a red core.
        red = ((hue[face] <= 12) | (hue[face] >= 160)) & (sat[face] >= 60)
        if (warm.sum() >= 5 and warm[:h//3, 1:-1].sum() >= 3
                and housing[center].max() < 80
                and housing[rows].max() < 200
                and not (stop & (sat[face] >= 145)).any()
                and not (red & (housing >= 110)).any()
                and not (stop[rows] & (housing[rows] >= 185)).any()):
            _, _, stats, _ = cv2.connectedComponentsWithStats(warm[rows, 1:-1].astype(np.uint8), 8)
            if not ((stats[1:, cv2.CC_STAT_AREA] >= 3)
                    & (stats[1:, cv2.CC_STAT_WIDTH] > 1)
                    & (stats[1:, cv2.CC_STAT_HEIGHT] > 1)).any():
                return True
    # Preserve a dim central aperture and bright or saturated off-centre cores.
    face = np.s_[middle, pad:-pad]
    margin = pad+w//4
    if (value[middle, (width-1)//2:width//2+1].max() >= 80
            or value[(height-1)//2:height//2+1, margin:-margin].max() >= 80
            or value[face].max() >= 200
            or np.any((value[face] >= 120) & (sat[face] >= 150))):
        return False
    # Below a dark sign, separate fragments of sunlit wall can fill the
    # bottom padding. Only allow dull bleed on the outermost pixels of
    # an otherwise dark face. Preserve dim saturated and white-hot cores.
    if (w >= 8 and amber[-pad:].sum() >= 3 and not inside[1:-1, 1:-1].any()
            and inside.sum() <= .25*amber.sum() and (housing < 80).mean() >= .6
            and housing.max() < 210 and housing[pad:-pad, pad:-pad].max() < 100
            and not ((housing >= 120) & (sat[pad:-pad, pad:-pad] >= 100)).any()):
        return True
    n, labels, stats, _ = cv2.connectedComponentsWithStats(amber.astype(np.uint8), 8)
    if n <= 1:
        return False
    k = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, strip_width, span, area = stats[k]
    if (span < max(.6*h, 2*strip_width) or area < .65*amber.sum()
            or (x == 0) == (x+strip_width == width)):
        return False
    if not inside.any():
        return bool(housing.max() < 200 and (housing < 80).mean() >= .6)
    # When the strip enters the box, require it to cross both ends of
    # the crop and recede diagonally through the middle without a bulge.
    inner = labels[middle, pad+1:-pad-1]
    if y != 0 or span != height or np.any((inner != 0) & (inner != k)):
        return False
    strip = labels[:middle.stop] == k
    edge = np.argmax(strip[:, ::-1] if x == 0 else strip, axis=1)
    steps = np.diff(edge)
    return bool(edge[0] < width//2 < edge[-1] and np.all((steps == 0) | (steps == 1)))


def _bridge_shaded_paint(patch, amber, paint, value, glint):
    """Bridge one desaturated sample beside a continuous reflection."""
    edge = glint[:-2] & glint[1:-1] & glint[2:]
    neighbor = np.zeros_like(edge)
    neighbor[:, 1:] |= edge[:, :-1]
    neighbor[:, :-1] |= edge[:, 1:]
    muted = (~amber & (patch[:, :, 0] >= 75) & (patch[:, :, 1] >= 100)
             & (patch[:, :, 2] == value) & (value < 165))
    filled = paint.copy()
    filled[1:-1] |= muted[1:-1] & neighbor & paint[:-2] & paint[2:]
    return filled


def _horizontal_red_trim(image, lamp):
    """A single dull scanline of facade trim cannot measure a circular lens."""
    if (lamp.shape != 'unknown' or lamp.color != 'red' or lamp.score >= .3
            or lamp.size_px < 6):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if not (10 <= w <= 20 and 2*w <= h <= 3.5*w
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        return False
    b, g, r = cv2.split(image[y:bottom, x:right].astype(np.int16))
    if np.any((r >= 150) & (r-g >= 30)) or np.any(r >= 235):
        return False
    red = (r >= 105) & (r-g >= 35) & (r-b >= 35)
    # Preserve the range veto even for a dim two-row core. The line must
    # extend to the edge and lie below the upper aperture of the housing.
    if (red[1:, 1:-1] & red[:-1, 1:-1]).any() or red[:h//3, 1:-1].any():
        return False
    for row in red[h//3:]:
        cols = np.flatnonzero(row)
        if (len(cols) >= max(lamp.size_px, w/2) and cols[-1]-cols[0]+1 == len(cols)
                and (cols[0] <= 1 or cols[-1] >= w-2)):
            return True
    return False


def _nested_housing(lamp, lit):
    """A weak full-housing box around a measured red lens is not a lens diameter."""
    if lamp.color != 'yellow' or lamp.shape != 'unknown' or lamp.score >= .35:
        return False
    x, y, r, b = lamp.box
    w, h = r-x, b-y
    if not (0. < w and h >= 2.*w and lamp.size_px > 2.*w):
        return False
    for head in lit:
        if head.color != 'red' or head.shape != 'round' or not 0. < head.size_px <= w:
            continue
        l, t, u, v = head.box
        if x <= l < u <= r and y <= t < v <= b and abs((l+u-x-r)/2.) < .25*w:
            return True
    return False


def _spans_side_housing(lamp, heads):
    """A component taller than an entire side housing cannot size the front lenses."""
    if len(heads) != 2 or lamp.color != "yellow" or lamp.score >= .5:
        return False
    x, y, right, bottom = lamp.box
    w, h = right-x, bottom-y
    separation = abs(heads[0][0]-heads[1][0])
    return (0. < 2*w <= h < lamp.size_px and separation > 0.
            and min(abs(.5*(x+right)-u) for u, _ in heads) > 2*separation)


def _vertical_amber_strip(image, lamp):
    """Reject a vertical extent as a lens diameter only for paired-red ranging."""
    if lamp.shape != "unknown" or lamp.color != "yellow":
        return False
    x, y, right, bottom = map(round, lamp.box)
    h, w = bottom-y, right-x
    if not (4 <= w <= 6 and 2*w <= h <= 12 and lamp.size_px > 1.5*w
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        return False
    patch = image[y:bottom, x:right]
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    amber = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 105)
    columns = np.flatnonzero(amber.any(axis=0))
    if (len(columns) != 2 or columns[1] != columns[0]+1 or columns[0] == 0 or columns[1] == w-1
            or value[-1].max() >= 65 or value[:, columns].max() >= 180 or value.max() >= 200):
        return False
    # A dim stripe continues down most of the housing. A separate aperture,
    # a bright core or an isolated patch must keep its conservative range.
    strip = amber[:, columns] & (patch[:, columns, 1] >= 102)
    return bool(strip[:-1].all(axis=0).any() and strip.all(axis=1).sum() >= h/2)


def _thin_amber_edge(image, lamp, *, require_reflection=False):
    """A thin casing edge gives no lamp diameter, even after closing the mask."""
    if lamp.color != 'yellow' or lamp.shape != 'unknown' or lamp.score >= .5:
        return False
    x, y, right, bottom = map(round, lamp.box)
    h, w = bottom-y, right-x
    if not (3 <= w <= 6 and max(6, w+1) <= h <= 12 and lamp.size_px >= .5*h
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        return False
    if require_reflection and h < 1.5*w:
        return False
    patch = image[y:bottom, x:right]
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    amber = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 105)
    strip = amber & (value < 180) & (patch[:, :, 1] >= 102)
    mid = slice(h//3, h-h//3)
    # The same two columns must carry both the reflection and the dull
    # strip over at least half the housing. Allow one interrupted row.
    glint = amber & (patch[:, :, 0] >= 75) & (patch[:, :, 1] >= 170) & (value >= 180) & (value < 240)
    if glint.any():
        if (((amber | (value >= 215)) & ~(strip | glint))[mid, 1:-1].any()
                or (value[mid] >= 240).any()):
            return False
        strip = _bridge_shaded_paint(patch, amber, strip, value, glint)
        for adjacent in (glint[:, 1:] & strip[:, :-1], strip[:, 1:] & glint[:, :-1]):
            for column in np.flatnonzero(adjacent.sum(axis=0) >= 3):
                rows = np.flatnonzero(adjacent[:, column])
                # Stronger detections also need two dark rows under both
                # columns. A lone bright edge cannot veto a real aperture.
                if lamp.score >= .4 and (len(rows) < 4 or rows[-1]+2 >= h
                        or value[rows[-1]+1:rows[-1]+3, column:column+2].max() >= 65):
                    continue
                length = rows[-1]-rows[0]+1
                # When a distant rim is clipped to three rows, require the
                # reflection at the outer edge, uninterrupted paint beside
                # it, and two dark samples directly below the paint. A lens
                # on either side must still veto departure.
                if (lamp.score < .35 and w <= 4 and h <= 7 and length == 3
                        and rows[0] <= 1 and column in (0, w-2)):
                    edge = 0 if column == 0 else w-1
                    inner = 1 if column == 0 else w-2
                    end = rows[-1]+1
                    if end < h and strip[end, inner]:
                        end += 1
                    other = np.ones(w, bool)
                    other[column:column+2] = False
                    if (glint[rows, edge].all() and end+2 <= h
                            and value[end:end+2, inner].max() < 65
                            and not ((value >= 200) | (amber & (value >= 120)))[mid, other].any()
                            and not ((value >= 200) | amber)[rows[-1]+1:mid.stop, edge].any()):
                        return True
                if (max(4, h/2) <= length <= len(rows)+1 and rows[0] < mid.start
                        and rows[-1] >= h//2 and not np.any(glint[mid, :column])
                        and not np.any(glint[mid, column+2:])):
                    return True
        return False
    if lamp.score >= .4 or require_reflection or h < 1.5*w:
        return False
    # Retain the range veto for even a dim separate aperture, or a bright
    # core. Only bridge a neutral highlight inside the same dull column.
    if value[mid].max() >= 180 or (amber[mid] & ~strip[mid]).any() or amber[mid].any(axis=0).sum() != 1:
        return False
    column = int(np.argmax(strip.sum(axis=0)))
    rows = np.flatnonzero(strip[:, column])
    return (len(rows) >= max(4, h/2) and rows[0] < mid.start and rows[-1] >= mid.stop
            and rows[-1]-rows[0] <= len(rows) and value[rows[0]:rows[-1]+1, column].min() >= 100)


def _small_amber_strip(patch, amber, paint, value):
    """Two vertical paint columns that continue past the middle aperture."""
    h, w = value.shape
    middle = slice((h-1)//2, h//2+1)
    # The sunlit edge can be brighter than the rest of the case. It must
    # follow the same column for at least four rows beside the dull strip.
    glint = (amber & (patch[:, :, 0] >= 75) & (patch[:, :, 1] >= 170)
             & (value >= 205) & (value < 240))
    # Chroma bleed can leave a single dull sample on the shaded side of
    # an otherwise continuous two-tone strip. Require paint on both sides
    # of it and an uninterrupted reflection in the adjacent column.
    if glint.any():
        paint = _bridge_shaded_paint(patch, amber, paint, value, glint)
    beside = np.zeros_like(glint)
    beside[:, 1:] |= paint[:, :-1]
    beside[:, :-1] |= paint[:, 1:]
    paired = glint & beside
    reflection = paired & (paired[:-3] & paired[1:-2] & paired[2:-1] & paired[3:]).any(axis=0)
    separate = ((amber & ~paint) | (value >= 205)) & ~reflection
    if separate[middle, 1:-1].any() or (value[middle] >= 240).any():
        return False
    # A dark base or a long strip running off the crop distinguishes the
    # unlit rear face from a compact centre surrounded by dark apertures.
    strip = paint | reflection
    # A single shaded paint sample can fall below the brightness cutoff.
    # Only fill it between two matching samples, after the lens veto.
    strip[1:-1] |= paint[:-2] & paint[2:] & amber[1:-1] & (value[1:-1] < 180)
    base = (value[-1] < 65).mean() >= .75
    pairs = strip[:, 1:] & strip[:, :-1]
    margin = int(w > 3)
    for column in range(margin, w-1-margin):
        rows = np.flatnonzero(pairs[:, column])
        if (len(rows) < max(3, h//3) or strip[:, column:column+2].sum(axis=0).max() < h/2
                or rows[-1]-rows[0]+1 > len(rows)+1
                or rows[0] > h//2+1 or rows[-1] < (h-1)//2):
            continue
        # An isolated centre lens has dark separated slots above and
        # below it. Look for the two differently lit sides of a casing.
        blue = patch[rows, column:column+2, 0].astype(np.int16)
        if np.count_nonzero(np.abs(blue[:, 0]-blue[:, 1]) >= 20) < 2:
            continue
        # One background column can fill a third of a tightly cropped
        # housing. Require both remaining columns to end in a dark base,
        # and a continuous strip from the top through the middle.
        clipped = (w == 3 and len(rows) >= 4 and (value[-2:] < 65).all(axis=0).sum() >= 2
                   and paint[:middle.stop, column:column+2].all(axis=0).any())
        if base or clipped or (len(rows) >= 4 and rows[-1] == h-1):
            return True
    return False


def _distant_lower_rims(image, x, y, right, bottom):
    """Two aligned lower points can explain dull paint, never grant a release."""
    h, w = bottom-y, right-x
    left = max(0, x-4*h-1)
    b, g, r = cv2.split(image[y:bottom, left:right+4*h+1].astype(np.int16))
    green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 231)
    rows, cols = np.nonzero(green)
    if len(rows) != 2 or rows[0] != rows[1] or not 1.5*h <= cols[1]-cols[0] <= 4*h:
        return False
    row = rows[0]
    if (not max(3, .45*h-.5) <= row < h-1 or cols[0] < 1 or cols[1]+1 >= g.shape[1]
            or not any(.2*w <= c+left+.5-x <= .8*w for c in cols)):
        return False
    value = np.maximum(np.maximum(r, g), b)
    rim = (120 <= r) & (r < 180) & (95 <= g) & (g < 150) & (r-b >= 40) & (g-b >= 12)
    for col in cols:
        # Both upper slots dark, a divider, and a continuous side strip
        # past the lower aperture. Preserve even a dim independent lens.
        if (value[row-3, col] >= 75 or value[row-1, col] >= 75 or value[row+1, col] >= 180
                or not rim[row-2, col] or g[row-2, col]-b[row-2, col] < 70):
            return False
        sides = rim[row-2:row+2, [col-1, col+1]].all(axis=0)
        if sides.sum() != 1:
            return False
        other = col+1 if sides[0] else col-1
        area = np.s_[row-1:row+2, other]
        if (value[area].max() >= 200 or ((r[area] >= 120) & (r[area]-b[area] >= 40)).any()):
            return False
    return True


def _amber_on_dark_border(image, x, y, score, amber, sat, val):
    """Weak detections of dark posts with colour confined to the surroundings."""
    h, w = val.shape
    if (score >= .35 or not 5 <= w <= 6 or not w < h <= 14 or not amber.any()
            or x < 2 or x+w+2 > image.shape[1]):
        return False
    # Preserve even a dim middle aperture, and any bright core.
    face = np.s_[h//4:h-h//4, 1:-1]
    if (val[h//3:h-h//3, 2:-2].max() >= 75 or val[face].max() >= 120
            or ((val[face] >= 80) & (sat[face] >= 52)).any()):
        return False
    if (score < .25 and h >= 2*w and not amber[h//4:].any()
            and max((val[:h//2, k] >= 215).sum() for k in (0, -1)) >= 3
            and val[h//4:h-h//4].max() < 240):
        return True
    # A single horizontal streak enters at the outermost column. Verify
    # that it continues outside the box with the same hue.
    rows, cols = np.nonzero(amber[1:-1])
    if (len(rows) != 1 or cols[0] not in (0, w-1) or val[1:-1, 1:-1].max() >= 70
            or np.count_nonzero(val[1:-1] >= 120) != 1):
        return False
    row = y+1+rows[0]
    n = 2 if score >= .25 else 1
    start = x-n if cols[0] == 0 else x+w-1
    strip = image[row:row+1, start:start+n+1]
    hues, saturation, levels = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
    return bool(np.ptp(hues) <= 4 and saturation.min() >= 80 and levels.min() >= 120
                and levels.max() < 225)


def _unlit_amber_box(image, box, score=1.):
    """Distinguish yellow surroundings from an illuminated middle aperture."""
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    pad = _LAMP_PAD
    if 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]:
        # A band outside the detector rectangle can dominate the padded
        # colour vote under an overpass. Require a dark, achromatic face,
        # a continuous horizontal band above it, and no bright or saturated
        # point inside. Keep even a dim coloured point in the shadow.
        if (score < .35 and 6 <= w <= 10 and 1.8*w <= h <= 2.6*w
                and min(x, y) >= pad and right+pad <= image.shape[1]
                and bottom+pad <= image.shape[0]):
            crop = image[y-pad:bottom+pad, x-pad:right+pad]
            hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
            face = np.s_[pad:-pad, pad:-pad]
            dark = val[face] < 55
            band = (hue <= 35) & (val >= 65) & (sat >= 95)
            if (band[:pad].all(axis=1).any() and dark.mean() > .60
                    and val.max() < 200 and val[face].max() < 180
                    and not ((sat[face] >= 95) & (val[face] >= 45)).any()
                    and not ((np.ptp(crop[face], axis=2) >= 22) & (val[face] < 45)).any()
                    and not ((val >= 100) & (sat >= 185)).any()
                    and (val[face] >= 135).sum() >= 3):
                return True
        if score < .65 and w >= 1.8*h and h >= 8:
            # A dark street luminaire has a pale reflector. Sparse, barely
            # saturated pixels there and in the crop padding can add up to
            # an amber vote. Preserve colourful or clipped lens cores.
            hue, sat, val = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
            face = np.s_[h//4:h-h//4, w//3:w-w//3]
            pale = (val >= 145) & (val < 210) & (sat < 80)
            amber = (hue >= 12) & (hue <= 38) & (sat >= 80) & (val >= 110)
            if ((val < 70).mean() >= .5 and pale.mean() >= .06 and pale[face].any()
                    and not amber[face].any() and val[face].max() < 210):
                return True
        elif score < .65 and 2 <= w <= 6 and 5 <= h <= 14:
            if (score < .35 and 3 <= w <= 5 and max(5, 1.4*w) <= h <= 9
                    and _distant_lower_rims(image, x, y, right, bottom)):
                return True
            # A narrow yellow edge can span most of a small housing even
            # when the middle aperture is dark. Keep bright, dim isolated
            # and white-hot lenses. Never infer green from the casing.
            patch = image[y:bottom, x:right]
            hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            amber = (hue >= 12) & (hue <= 38) & (sat >= 52) & (val >= 105)
            paint = amber & (val < 180) & (patch[:, :, 1] >= 102)
            if _amber_on_dark_border(image, x, y, score, amber, sat, val):
                return True
            # At long range a rear casing can be only five pixels high.
            # A pair of dull columns crosses the centre and terminates on
            # a dark base. A reflection at its foot is outside the lens.
            # Keep any separate dim, bright or clipped middle aperture.
            if score < .4 and w >= 3 and _small_amber_strip(patch, amber, paint, val):
                return True
            if score < .3 and w == 2 and h >= 5 and paint.all() and int(val.max())-int(val.min()) < 55:
                # The entire two-column crop is continuous dull paint.
                # Check both flanks too before ruling out an aperture.
                if x > 0 and right < image.shape[1]:
                    sides = image[y:bottom, [x-1, right]]
                    if sides.max() < 180 and np.ptp(sides, axis=2).max() < 45:
                        return True
            if h < 6 or h < 1.5*w:
                return False
            mid = slice(h//3, h-h//3)
            # Check each column for a separate middle lens, including a
            # dim one inside a brighter rim. The rim itself can be intact.
            isolated = ((val[1:mid.start] < 80).any(axis=0) & (val[mid.stop:-1] < 80).any(axis=0)
                        & ~(paint[mid.start-1:mid.stop+1]).all(axis=0)
                        & (amber[mid] | (val[mid] >= 210)).any(axis=0))
            if isolated.any():
                return False
            # On the back of a light, adjacent yellow columns run through
            # all three apertures. A pale reflection outside this continuous
            # strip is not a lens. Never mask a bright central pixel.
            if w >= 4:
                strip = (paint[:, 1:] & paint[:, :-1]).sum(axis=0)
                if (strip.max() >= .65*h and val[mid, 1:-1].max() < 180
                        and not (amber[mid, 1:-1] & ~paint[mid, 1:-1]).any()):
                    return True
            if (score < .5 and h <= 12 and paint.sum(axis=0).max() >= max(4, .5*h)
                    and val[mid].max() < 180 and not (amber[mid] & ~paint[mid]).any()):
                # One unbroken edge can occupy less than 18% of a small
                # crop. It must reach the top and cross the whole middle,
                # with no other coloured sample beside it there.
                if (paint.mean() >= .18 or (score < .35 and paint[:mid.stop].all(axis=0).any()
                                            and amber[mid].any(axis=0).sum() == 1)):
                    return True
    if (score < .5 and w >= 5 and h >= w and x >= pad and y >= pad
            and right+pad <= image.shape[1] and bottom+pad <= image.shape[0]
            and _amber_background_edge(image[y-pad:bottom+pad, x-pad:right+pad], pad)):
        return True
    if (score < .3 and 9 <= w <= 16 and 1.3*w <= h < 1.55*w
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        # A distant dark sign can include sunlit branches above the face.
        # Require a dark middle across all but the two outermost columns.
        hue, sat, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
        face = np.s_[round(.3*h):h-round(.3*h), 1:-1]
        warm = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 105)
        if ((value < 80).mean() >= .75 and (value[face] < 75).mean() >= .95
                and value[face].max() < 100 and warm[:h//3].sum() >= 5
                and not warm[h//3:-2, 1:-1].any() and not ((value >= 120) & (sat >= 120)).any()):
            return True
    if (score < .5 and w >= 5 and h >= max(14, 1.55*w)
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        # The classifier includes padding. Reflections outside a dark
        # housing and the borders of a poster can dominate its vote.
        hue, sat, value = cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))
        amber = (hue >= 14) & (hue <= 34) & (sat >= 60) & (value >= 120)
        middle = np.s_[h//3:h-h//3, w//5:w-w//5]
        core = (value >= 215) & (sat < 60)
        # A narrow post in front of a bright background can collect an
        # entire yellow vote from the two pixels of classifier padding.
        # Require darkness across the centre and check the wider interior
        # for dim, off-centre or white-hot lenses before discarding it.
        warm = (hue >= 12) & (hue <= 38) & (sat >= 52) & (value >= 105)
        # Sunlight along one upper corner can cover a third of the edge
        # of a dark cabinet. Preserve a coloured centre (even dim), a
        # saturated sample anywhere or a clipped middle aperture.
        if 9 <= w <= 16 and 1.8*w <= h <= 3*w:
            rows = slice(h//4, h-h//4)
            face = np.s_[rows, 2:-2]
            edge = warm[:h//3, :2].sum(), warm[:h//3, -2:].sum()
            # A dark post against foliage can also collect pale flecks
            # down its outside edge. Check the whole inner face for any
            # illuminated aperture, including a single dim coloured point.
            if (score < .35 and max(edge) >= 3 and (value[:, 2:-2] < 75).mean() >= .90
                    and not warm[face].any() and value[face].max() < 215
                    and not ((value[face] >= 100) & (sat[face] >= 52)).any()
                    and not ((value >= 120) & (sat >= 120)).any()):
                return True
            if (max(edge) >= 3 and (value[:, 2:-2] < 75).mean() >= .90
                    and value[rows].max() < 200 and not warm[face].any()
                    and not ((value >= 120) & (sat >= 120)).any()
                    and not ((value[face] >= 105) & (sat[face] >= 52)
                             & ((hue[face] < 12) | (hue[face] >= 160))).any()):
                return True
        if score < .35 and 5 <= w <= 7 and h >= 2*w:
            margin = (w-2)//2
            face = np.s_[h//5:h-h//5, 1:-1]
            # A reflection confined to the top of a dark post can be
            # taller than the apparent lamp. Require a dark central
            # aperture and preserve even a single dim coloured pixel.
            if (score < .25 and warm[:h//3].sum() >= 3 and not warm[h//3:, 1:-1].any()
                    and value[middle].max() < 125 and value[h//3:h-h//3, margin:-margin].max() < 100
                    and not ((value[middle] >= 90) & (sat[middle] >= 90)).any()
                    and not ((value >= 120) & (sat >= 120)).any()):
                return True
            if (value[h//4:h-h//4, margin:-margin].max() < 100
                    and value[face].max() < 200 and not warm[face].any()):
                return True
        # The padded ROI may include a sunlit upper corner and one rim of
        # a dark housing. Require the entire interior below that corner
        # to be free of amber, including a dim single-pixel aperture.
        if (w >= 8 and (value < 75).mean() >= .80 and amber[:, (0, -1)].sum() >= 4
                and value[middle].max() < 210 and not warm[h//4:, 1:-1].any()):
            return True
        red = ((hue <= 12) | (hue >= 160)) & (sat >= 60) & (value >= 120)
        if not core[middle].any() and not red[middle].any() and np.count_nonzero(amber[middle]) < 4:
            outside = not amber[:, 1:-1].any()
            borders = (amber[:h//4].any() and amber[-h//4:].any()
                       and not amber[2*h//5:3*h//5].any()
                       and not np.any(amber & (value >= 200)))
            if outside or borders:
                return True
    if (score < .35 and 6 <= right-x <= 12 and 12 <= bottom-y <= 18
            and 0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        chip = image[y:bottom, x:right]
        hue, sat, val = cv2.split(cv2.cvtColor(chip, cv2.COLOR_BGR2HSV))
        amber = (hue >= 10) & (hue <= 38) & (sat >= 50)
        if ((val < 80).mean() >= .65 and val[1:-1, 1:-1].max() < 110
                and val.max() < 235 and not np.any(amber & (val >= 145))):
            return True
    if (not 7 <= right-x <= 18 or not 14 <= bottom-y <= 32 or bottom-y <= right-x
            or x < 0 or y < 0 or right > image.shape[1] or bottom > image.shape[0]):
        return False
    value = image[y:bottom, x:right].max(axis=2)
    return bool((value < 80).mean() >= .80 and value[1:-1, 1:-1].max() < 120
                and value.max() < 180)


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
        signals = [l for l in signals if l.shape not in ("arrow_left", "arrow_right")]
        if not signals:
            return "unknown", "只看到转向箭头灯，直行信号灯暂未检出"
    colors = {l.color for l in signals}
    straight = [l for l in signals if l.shape in STRAIGHT_SHAPES]
    if len(colors) == 1:
        if colors == {"green"} and all(l.shape in TURN_SHAPES for l in signals):
            return "unknown", "只看到转向绿箭头，等待直行信号"
        shapes = sorted({SHAPE_TEXT[l.shape] for l in signals})
        return colors.pop(), "、".join(shapes)
    if straight and len({l.color for l in straight}) == 1:
        if straight[0].color == "green" and any(
                l.color != "green" and l.shape not in ("arrow_left", "arrow_right") for l in signals):
            return "unknown", "存在方向未确认的红黄灯，等待直行信号"
        other = sorted({f"{SHAPE_TEXT[l.shape]}{COLOR_TEXT[l.color]}" for l in signals if l not in straight})
        return straight[0].color, SHAPE_TEXT[straight[0].shape]+("；另有"+"、".join(other) if other else "")
    return "unknown", "各灯颜色不一致，未能确定直行信号"


def _matching_stop_heads(required, current):
    """Each stop position needs its own unambiguous green on this exposure."""
    matched = []
    for head in required:
        nearby = [point for point in current if math.dist(head, point) <= 8.]
        if len(nearby) != 1 or nearby[0] in matched:
            return []
        matched.append(nearby[0])
    return matched


class TrafficLightRecognizer:
    def __init__(self, cfg: dict, width: int, height: int):
        o = (cfg.get("obstacles") or {}).get("traffic_lights") or {}
        self.options = o
        self.color_backend = str(o.get("color_backend", "legacy")).lower()
        self.autoware_color = (AutowareHSVClassifier()
                               if self.color_backend in ("autoware_hsv", "autoware_hsv_fallback")
                               else None)
        self.autoware_min_confidence = float(o.get("autoware_min_confidence", .15))
        # Every source uses the same evidence. The offline comparison tool
        # explicitly disables the recheck for its historical baseline.
        self.compact_pair_recheck = o.get("compact_pair_recheck", True) is True
        self.enabled = bool(o.get("enabled", True))
        self.W, self.H = width, height
        self.min_conf = float(o.get("min_conf", .20))
        self.lateral = float(o.get("lateral_ratio", .30))
        self.max_bottom = float(o.get("max_bottom_ratio", .60))
        self.window = float(o.get("window_s", .75))
        self.confirm = int(o.get("confirm_frames", 4))
        self.pair_window = float(o.get("pair_confirm_window_s", 1.25))
        self.share = float(o.get("confirm_share", .60))
        self.hold = float(o.get("hold_s", 1.5))
        self.turn_rate = float(o.get("turning_yaw_rate_deg_s", 10.))
        self.turn_heading = float(o.get("turning_heading_deg", 12.))
        self.turn_window = float(o.get("turning_window_s", 2.5))
        self.arrow_memory = float(o.get("arrow_memory_s", 6.))
        self.lamp_m = float(o.get("lamp_diameter_m", .30))
        self.stop_options = o.get("stop_position") or {}
        advisory = cfg.get("advisory") or {}
        self.protected_range_m = max(float(advisory.get("slow_dist_m", 12.)),
                                     float(advisory.get("stop_dist_m", 5.)),
                                     float((advisory.get("emergency") or {}).get("ahead_stop_m", 6.)))
        self.vehicle_half_m = .5 * float((cfg.get("road_guidance") or {}).get("width_m", 1.8))
        self.reset()

    def reset(self) -> None:
        self.history: deque = deque()
        self.state, self.detail, self.seen_t, self.last_t = "none", "", None, None
        self.sim_red_pending = False
        self.sim_red_heads = None
        self._empty_red_exposure = None
        self.red_faces = ()
        self._signal_reference = None
        self._amber_panel = None
        self._print_reference = None
        self._fixed_print = None
        self._previous_scene = None
        self._graphic_track = None
        self.green_reference = None
        self._lower_pair_guard = ()
        self.pair_votes = deque(maxlen=max(1, self.confirm))
        self.divided_votes = deque(maxlen=max(1, self.confirm))
        self.stop_votes = deque(maxlen=max(1, self.confirm))
        self.stop_heads = None
        self.stop_memory = None
        self.stop_candidate = None
        self.stop_timestamp = None
        self.nearest_marking = math.inf
        self.reached_memory = None
        self.distance_memory = None
        self.lead_memory = None
        self.queue_limits = {}
        self.arrows_separate_t = None
        self.yaw_history: deque = deque()
        self.red_lamps: list = []          # red lamps followed over time: {"u", "v", "size", "t", "votes": deque[(t, shape)]}
        self.right_last = None
        self.single_red_votes: deque = deque(maxlen=3)
        self.first_red_pixel = None
        # A compact, unresolved red head is allowed to complete its vote only
        # after the current road was inspected once.  The identity guard keeps
        # a reused or copied lamp from replaying that inspection.
        self.single_red_armed = False
        self._distant_candidate_lamp = None
        self._last_lamp_objects = ()

    def _vote_for_heads(self, votes, t, color, positions, max_gap):
        """Require consecutive observations of the same physical lights."""
        centers = sorted(positions)
        if votes:
            last, previous_color, previous = votes[-1]
            if (previous_color != color or not consecutive_signal_frames(t, last, max_gap) or len(centers) != len(previous)
                    or any(math.dist(a, b) > 8. for a, b in zip(previous, centers))):
                votes.clear()
        votes.append((t, color, centers))
        return len(votes) >= self.confirm and t-votes[0][0] <= self.pair_window

    def update(self, img, lights: list[Obstacle], t: float, yaw_rate_deg_s: float = math.nan,
               fx: float = math.nan) -> TrafficSignal:
        if not self.enabled:
            return TrafficSignal(enabled=False)
        track, self._graphic_track = self._graphic_track, None
        scene, self._previous_scene = self._previous_scene, None
        fixed, self._fixed_print = self._fixed_print, None
        previous_t = self.last_t
        if ((self.sim_red_pending or self.stop_heads is not None or self._lower_pair_guard)
                and (not math.isfinite(t) or (previous_t is not None and t <= previous_t))):
            # A replay interrupts the vote. Keep the original stop positions
            # and their expiry time, so an unrelated green cannot take over
            # and the same pair can still be verified on fresh exposures.
            self.history.clear()
            self.pair_votes.clear()
            self.divided_votes.clear()
            self.stop_votes.clear()
            self.single_red_votes.clear()
            self._empty_red_exposure = None
            self._signal_reference = None
            return TrafficSignal(state="unknown", observation_age_s=math.inf,
                                 note="信号灯画面时间异常，等待重新确认")
        duplicate_frame = self.last_t is not None and t == self.last_t
        continuous = previous_t is not None and consecutive_signal_frames(t, previous_t)
        if self.last_t is not None and not 0 < t-self.last_t <= .5:
            pending = self.sim_red_pending and t > self.last_t
            heads = self.stop_heads if t > self.last_t else None
            pixel = self.first_red_pixel if t > self.last_t else None
            candidate_guard = self._distant_candidate_lamp is not None
            # A capture gap invalidates every vote and image. The old
            # positions can only veto an unverified return in the same boxes.
            lower_guard = self._lower_pair_guard
            self.reset()
            self._lower_pair_guard = lower_guard
            self.sim_red_pending = pending
            self.stop_heads = heads
            self.first_red_pixel = pixel
            if candidate_guard:
                # A backwards/seeked timestamp must not replay the one-shot
                # horizon inspection from the previous exposure.
                self._distant_candidate_lamp = object()
        self.last_t = t
        lamps: list[TrafficLamp] = []
        current_boxes = set()
        conflicting_colour = False
        weak_red = []
        for ob in sorted(lights, key=lambda item: -item.score):
            if ob.score < self.min_conf:
                if self.compact_pair_recheck and .10 <= ob.score < .20 and _current_detection(ob):
                    x1, y1, x2, y2 = ob.box
                    if (2 <= x2-x1 <= 5 and 6 <= y2-y1 <= 10 and y1 > 1
                            and y2 <= self.max_bottom*self.H
                            and abs((x1+x2)/2-self.W/2) <= min(.12, self.lateral)*self.W):
                        weak_red.append(ob)
                continue
            if any(_inside_fraction(ob.box, kept.box) >= .6 or _inside_fraction(kept.box, ob.box) >= .6
                   for kept in lamps):
                continue
            color, shape, size = classify_lamp(img, ob.box, self.options, float(ob.score))
            conflicting_colour |= color in ('red', 'green')
            amber_board = shape == "board"
            if amber_board:
                shape = "unknown"
            if self.autoware_color is not None:
                # The official classifier is the configured backend. The
                # fallback mode only uses it when the existing ROI classifier
                # has no color, so existing safety behaviour remains stable
                # while the same interface can be switched to strict
                # Autoware HSV for an A/B run.
                aw = self.autoware_color.classify_box(img, ob.box)
                if (aw.color != "unknown" and aw.confidence >= self.autoware_min_confidence
                        and not (amber_board and aw.color == "yellow")
                        and (self.color_backend == "autoware_hsv" or color == "off")):
                    color = aw.color
                    conflicting_colour |= color in ('red', 'green')
            surface = False
            if (color in ('red', 'yellow') and (shape == 'unknown' or shape in TURN_SHAPES
                                                or (color == 'yellow' and shape == 'arrow_up'))
                    and _warm_print_without_lens(img, ob.box, ob.score, color, shape)):
                surface = color == 'yellow' and is_amber_surface(
                    img, ob.box, fallback=size == 0. and shape == 'unknown', score=ob.score)
                color, shape, size = 'off', 'unknown', 0.
            if color == 'red' and (
                    (shape == 'unknown' and (_printed_red_panel(img, ob.box)
                                             or repeated_red_trim(img, ob.box, ob.score)
                                             or repeating_facade(img, ob.box, ob.score)))
                    or _sim_red_texture(img, ob.box, shape, ob.score)):
                color, shape, size = 'off', 'unknown', 0.
            if color == "yellow" and shape == "unknown":
                color = _small_lens(img, ob.box) or color
            if color == "yellow" and (_reflected_amber_border(img, ob.box, ob.score, shape)
                                      or (shape == "unknown" and _unlit_amber_box(img, ob.box, ob.score))):
                color, shape, size = "off", "unknown", 0.
            if color == "yellow" and is_amber_surface(
                    img, ob.box, fallback=size == 0. and shape == "unknown", score=ob.score):
                surface = True
                color, shape, size = "off", "unknown", 0.
            u, bottom = (ob.box[0]+ob.box[2])/2, ob.box[3]
            # A housing cut by the image border shows part of its lamps: neither colour set nor shape is reliable.
            cut = self._cut_housing(ob.box)
            if ob.box[1] < 2 and ob.box[3]-ob.box[1] < ob.box[2]-ob.box[0]:
                # Partial horizontal sliver left as the head passes overhead.
                cut = True
            relevant = (not cut and abs(u-self.W/2) <= self.lateral*self.W and bottom <= self.max_bottom*self.H)
            lamps.append(TrafficLamp(tuple(ob.box), float(ob.score), color, shape, relevant, size,
                                     surface_verified=bool(surface and not cut and _current_detection(ob))))
            if _current_detection(ob):
                current_boxes.add(lamps[-1].box)
        # Never dismiss a conflicting colour or release an established stop.
        visible = [lamp for lamp in lamps if lamp.relevant and lamp.color != 'off']
        uncommitted = (img is not None and self.state == "none" and not self.sim_red_pending
                       and not self.stop_heads and not self.pair_votes)
        # Account for every input, including detections below the normal
        # score cutoff. A weak neighbour must match the second printed face.
        neighbour = None
        if len(lights) == 2 and len(lamps) == 1:
            weak = min(lights, key=lambda ob: ob.score)
            if 0. < weak.score < min(.20, self.min_conf) and _current_detection(weak):
                neighbour = weak.box
        fresh_single = (uncommitted and len(visible) == 1 and visible[0].box in current_boxes
                          and math.isfinite(t) and (previous_t is None or t > previous_t)
                          and self.first_red_pixel is None
                          and not (self.divided_votes or self.green_reference or self._lower_pair_guard
                                   or self.sim_red_heads or self.red_faces or self.red_lamps
                                   or self.stop_memory or self.stop_candidate or self._distant_candidate_lamp))
        # A new exposure after a gap can start a review, never inherit one.
        current_single = fresh_single and (previous_t is None or continuous)
        reference, self._print_reference = self._print_reference, None
        # An isolated candidate stays in the vote window while its fixed
        # panel is being reviewed. Only that exact exposure is eligible.
        review = self._amber_panel if continuous else None
        if (uncommitted and not conflicting_colour and not self.stop_votes and not self.single_red_votes
                and len(lamps) == 1 and lamps[0].box in current_boxes
                and (len(lights) == 1 or neighbour is not None)
                and all(color == 'none' or (review is not None and review.graphic_seen
                        and color == 'yellow' and when == review.stamp and len(lights) == 1)
                        for when, color, _, _ in self.history)):
            lamp = lamps[0]
            if (current_single and continuous and reference is not None
                    and reference.matches(img, lamp, t, _LAMP_PAD, neighbour)):
                lamp.color, lamp.shape, lamp.size_px = 'off', 'unknown', 0.
                visible = []
                self._print_reference = reference
            elif len(lights) == 1 and lamp.color == 'off':
                self._print_reference = PrintReference.refresh_unlit(
                    img, lamp, t, _LAMP_PAD, reference if continuous else None)
        current_amber = current_single and bool(visible) and not conflicting_colour and visible[0].color == 'yellow'
        isolated_amber = (current_amber and (len(lights) == 1 or neighbour is not None)
                          and all(entry[1] == 'none' for entry in self.history))
        clear_history = (uncommitted and not conflicting_colour and not weak_red
                         and not self.stop_votes and not self.single_red_votes
                         and all(row[1] == 'none' for row in self.history))
        if clear_history and not lamps and all(_current_detection(ob) for ob in lights):
            self._fixed_print = FixedPrint.observe(img, lights, t, _LAMP_PAD, fixed if continuous else None)
        elif (clear_history and isolated_amber and continuous and fixed is not None
              and len(lights) == len(lamps) == 1 and fixed.matches(img, visible[0], t, _LAMP_PAD)):
            visible[0].color, visible[0].shape, visible[0].size_px = 'off', 'unknown', 0.
            visible = []
            current_amber = isolated_amber = False
        # Save only independent classifications. Review the current vote
        # after the spatial searches so a competing aperture always wins.
        direct_print = corroborated = False
        single_panel = isolated_amber and len(lights) == len(lamps) == 1 and clear_history
        if single_panel:
            direct_print = extended_amber_print(img, visible[0], _LAMP_PAD)
            self._graphic_track, corroborated = GraphicTrack.observe(
                img, visible[0], _LAMP_PAD, track if continuous else None, direct_print)
        # A countdown alone casts no phase vote. Only allow a review of
        # the dimmer panel if both boxes are independently observed now.
        current_pair = (current_amber and len(lights) == len(lamps) == len(current_boxes) == 2
                        and all(lamp.relevant for lamp in lamps)
                        and all(color == 'none' or (color == 'unknown' and when == previous_t
                                and not positions and all(l.color == 'off' or l.shape == 'digits'
                                                          for l in self._last_lamp_objects))
                                for when, color, _, positions in self.history))
        if (uncommitted and visible and not self.single_red_votes and not self.stop_votes
                and all(l.color == 'yellow' for l in visible)
                and striped_pair(img, [l for l in lamps if l.relevant], _LAMP_PAD,
                                 isolated=isolated_amber, neighbour=neighbour, current_pair=current_pair)):
            for lamp in visible:
                lamp.color, lamp.size_px = "off", 0.
        elif (uncommitted and len(visible) == 1
                and (diffuse_side_print(img, visible[0]) or paired_printed_amber(img, visible[0], lamps)
                     or (not self.single_red_votes and not self.stop_votes
                         and (_paired_lower_flecks(img, visible[0])
                              or (fresh_single and not weak_red and pale_overhead_reflector(img, visible[0]))
                              or adjacent_ink_strips(
                                  img, visible[0], lamps,
                                  current_pair=(current_amber and not weak_red
                                                and len(lamps) == len(current_boxes)
                                                and sum(l.relevant for l in lamps) == 2
                                                and all(row[1] == 'none' for row in self.history)))
                              or narrow_cool_print(img, visible[0])
                              or bordered_amber_graphic(img, visible[0])
                              or direct_print or (not single_panel and extended_amber_print(img, visible[0], _LAMP_PAD))
                              or red_trim_above_box(img, visible[0], _LAMP_PAD)
                              or red_vertical_print(img, visible[0], _LAMP_PAD, lamps))))):
            visible[0].color, visible[0].size_px = "off", 0.
        if len(visible) == 1 and _oversized_amber_glare(img, visible[0]):
            visible[0].color, visible[0].size_px = 'off', 0.
        if (uncommitted and len(visible) == 1 and not self.single_red_votes and not self.stop_votes
                and not self.divided_votes):
            check_amber_aperture(img, visible[0], _LAMP_PAD, isolated=isolated_amber and neighbour is None)
        previous = self.sim_red_heads
        red_heads = None
        if previous:
            # The two-second limit is for finding the first matching pair.
            # At low frame rates, let a continuous vote already in progress
            # finish against those same fixed coordinates. Never refresh the
            # red timestamp or keep searching after a miss, conflict or turn.
            deadline = previous[0] + 2.
            if t <= deadline:
                red_heads = previous[1]
            elif self.sim_red_pending and self.compact_pair_recheck and self.pair_votes:
                first, color, _ = self.pair_votes[0]
                if (color == "green" and first <= deadline and t-first <= self.pair_window
                        and consecutive_signal_frames(t, self.pair_votes[-1][0])):
                    red_heads = previous[1]
        # Keep the last two verified positions across a short unresolved
        # phase. After the normal green tracking window they can ONLY seed
        # a search for current red cores. Never extend green permission.
        if self.green_reference and not 0. < t-self.green_reference[0] <= 4.:
            self.green_reference = None
        guarded = self._lower_pair_guard
        lower = tuple((cx, cy) for _, _, cx, cy in guarded)
        same_boxes = any(l.relevant and l.box[2]-l.box[0] <= l.box[3]-l.box[1]
                         and l.box[0] <= x <= l.box[2] and l.box[1] <= y <= l.box[3]
                         for x, y in lower for l in lamps)
        follow_green = (not red_heads and not self.sim_red_pending and self.state == "green"
                        and (not guarded or same_boxes)
                        and self.green_reference is not None and 0. < t-self.green_reference[0] <= .6)
        if follow_green:
            red_heads = self.green_reference[1]
        # Keep only the geometry of this previously confirmed switch. The
        # current image must pass independently, before the ordinary pair
        # classifier replaces the original detector colours and shapes.
        reviewed = (lower if same_boxes and img is not None
                    and _current_lower_pair(img, guarded, lamps, current_boxes) else ())
        # The spatial pair search can relabel or synthesize a lamp. Keep
        # the detector evidence separate until the phase vote is decided.
        phase_reference = self._signal_reference if not duplicate_frame else None
        observed = [replace(lamp) for lamp in lamps] if phase_reference is not None else []
        # A bright divider one row below the aperture can win a fresh
        # spatial search. First measure both original sockets in place.
        # This may only renew red. A failed registration changes nothing.
        paired = ()
        known_red = (self.compact_pair_recheck and red_heads and self.sim_red_pending
                     and self.state == 'red' and continuous and previous[0] == previous_t
                     and img is not None and sorted(red_heads) == [(x, y) for x, y, _ in self.red_faces])
        # After a measured green and an intervening amber the same fixed
        # faces may seed a *red* vote during the existing search window.
        # Do not extend the green reference or count any past vote.
        returning_red = (not red_heads and not self.sim_red_pending and self.state == 'yellow'
                         and self.compact_pair_recheck and self.green_reference and self.red_faces
                         and continuous and sorted(self.green_reference[1]) ==
                         [(x, y) for x, y, _ in self.red_faces])
        # Optical yaw may be unavailable before the lamp vote expires.
        # Only renew an already active restriction on a newly measured
        # pair in the same sockets. Never infer a turn rate or a green.
        if ((returning_red or (known_red and previous_t == self.seen_t)) and not duplicate_frame
                and (abs(yaw_rate_deg_s) <= self.turn_rate or (known_red and math.isnan(yaw_rate_deg_s)))
                and 0. < t-previous_t <= .4
                and all(_current_detection(ob) for ob in lights)):
            paired = reobserve_red_pair(img, self.red_faces, lamps, current_boxes)
        if not paired and (lamps or red_heads or weak_red):
            paired = _simulator_heads(
                img, lamps, red_heads, allow_new_green=not self.sim_red_pending, follow_green=follow_green,
                compact_pair_recheck=self.compact_pair_recheck, weak_red=weak_red, red_faces=self.red_faces,
                current_boxes=current_boxes, reviewed_lower=reviewed)
        if not paired and known_red:
            paired = _split_upper_pair(img, self.red_faces, lamps, lights)
        if (not paired and not red_heads and self.compact_pair_recheck and self.green_reference
                and not self.sim_red_pending and not any(l.relevant and l.color != 'off' for l in lamps)):
            paired = _simulator_heads(img, lamps, self.green_reference[1], red_only=True,
                                      compact_pair_recheck=True)
        if not paired and not red_heads and self.pair_votes:
            last, previous_color, positions = self.pair_votes[-1]
            if previous_color == "red" and consecutive_signal_frames(t, last):
                # A detector hit can seed a short search for two red cores
                # while acquiring the pair. Never seed green from a single
                # vote. A missed frame or a turn clears the votes below.
                paired = _simulator_heads(img, lamps, positions, red_only=True,
                                          compact_pair_recheck=self.compact_pair_recheck)
        if (not paired and not red_heads and self.compact_pair_recheck and not self.sim_red_pending
                and not self.stop_heads
                and img is not None and self.W >= 320 and self.H >= 240):
            sampled = _sampled_red_heads(img, lamps, lights)
            if sampled:
                paired = _simulator_heads(img, lamps, sampled, red_only=True, compact_pair_recheck=True)
        divided = None
        if not paired and self.compact_pair_recheck and img is not None and self.W >= 320 and self.H >= 240:
            reference = red_heads
            if not reference and self.divided_votes and consecutive_signal_frames(t, self.divided_votes[-1][0]):
                reference = self.divided_votes[-1][2]
            divided = _find_divided_red(img, lamps, lights, reference)
            if divided:
                # The companion lens is obscured. Keep just the visible
                # upper red, without supplying a second head or a range.
                cx, cy = max(divided, key=lambda p: img[int(p[1]), int(p[0]), 2])
                lamps.append(TrafficLamp((cx-1.5, cy-1., cx+1.5, cy+5.), 0., 'red', 'round', True, 0.))
                for lamp in lamps:
                    if _divided_anchor(lamp, divided):
                        lamp.color, lamp.size_px = 'off', 0.
        if not paired and not divided and len(lamps) >= 2:
            _paired_lenses(img, lamps)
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
        # A tracked red pair supplies a photometric baseline, never a
        # green vote. Require two fresh detections and both current lower
        # apertures. Keep the ordinary stop and consecutive-frame voting.
        rejected_switch = False
        if turning or divided or duplicate_frame or (not red_heads and not self.sim_red_pending):
            self._signal_reference = None
        elif phase_reference is not None and (self.sim_red_pending or follow_green):
            proposes_green = any(l.relevant and l.color == 'green' for l in lamps)
            if not paired or proposes_green:
                current = ()
                # An expired search can only reject an independently found
                # pair. It must not supply a position or a fresh vote.
                if img is not None and not any(classify_lamp(img, ob.box, self.options, ob.score)[0] == 'red'
                                                for ob in weak_red):
                    current = phase_reference.observe(img, red_heads or phase_reference.heads,
                                                      observed, current_boxes, following=follow_green)
                # The independent full-disc matcher measures both columns
                # of both lenses in this exposure. Preserve that stronger
                # measurement when the detector returned no boxes at all.
                registered = (not lights and red_heads and paired and proposes_green
                              and _registered_disc_pair(img, self.red_faces, paired))
                if current and red_heads:
                    paired, lamps = current, observed
                elif not current and proposes_green and not registered:
                    rejected_switch = True
        lit = [l for l in lamps if l.relevant and l.color in ("red", "yellow", "green")]
        # Check the whole group after the independent socket searches.
        # Never subtract just one colour from a conflict or unlock a stop.
        if (uncommitted and not turning and not paired and not divided and not weak_red
                and not (self.single_red_votes or self.stop_votes or self.divided_votes or self.stop_memory
                         or self.green_reference or self.stop_candidate or self._lower_pair_guard
                         or self.red_faces or self.red_lamps or self.sim_red_heads)
                and self._distant_candidate_lamp is None and self.first_red_pixel is None
                and math.isfinite(t) and (previous_t is None or t > previous_t)
                and self._review_history(lit)
                and all(_current_detection(ob) for ob in lights)):
            if (continuous and scene is not None and scene.shape == img.shape and lit
                    and lit == visible and all(l.box in current_boxes for l in lit)
                    and all(l.color == 'off' or l in lit for l in lamps)
                    and ((corroborated and len(lit) == 1 and lit[0].color == 'yellow'
                          and lit[0].shape == 'arrow') or self._graphic_set(scene, img, lights, lit)
                         or (single_panel and len(lit) == 1
                             and repeated_amber_strokes(scene, img, lit[0], _LAMP_PAD)))):
                for lamp in lit:
                    lamp.color, lamp.shape, lamp.size_px = 'off', 'unknown', 0.
                lit = []
            self._previous_scene = img.copy()
        else:
            self._graphic_track = None
        # Review the isolated raw vote only after every pair and conflict
        # check. Never change a verified phase or create a green vote.
        if (current_single and not turning and not paired and not divided and len(lit) == 1
                and lit[0] is visible[0]
                and not self.single_red_votes and not self.stop_votes
                and all(entry[1] == 'none' for entry in self.history)
                and all(l.color != 'green' for l in lamps)
                and sum(tuple(ob.box) == lit[0].box for ob in lights) == 1
                and ((not weak_red and all(_current_detection(ob) for ob in lights)
                      and len(lamps) == len(current_boxes)
                      and (paired_surface_vote(img, lit[0], lamps, _LAMP_PAD)
                           or (current_amber and (margin_amber_strip(img, lit[0], lamps, _LAMP_PAD)
                                                  or paired_caption(img, lit[0], lamps, _LAMP_PAD))))
                      and self._unlit_margin_neighbours(img, lights, lamps))
                     or (not weak_red and lit[0].color == 'red' and red_facade_end(img, lit[0], _LAMP_PAD, lights))
                     or (lit[0].color == 'red' and len(lamps) == 1
                         and all(_current_detection(ob) for ob in lights)
                         and split_print(img, lit[0], _LAMP_PAD)
                         and all(classify_lamp(img, ob.box, self.options, ob.score)[0] == 'off'
                                 and not _small_lens(img, ob.box) for ob in weak_red))
                     or (current_amber and all(_current_detection(ob) for ob in lights)
                         and ((not weak_red and repeated_margin_print(img, lit[0], _LAMP_PAD, lights))
                              or (not weak_red and adjacent_prints(img, lit[0], _LAMP_PAD, lights))
                              or (isolated_amber and unlit_capped_print(img, lit[0], _LAMP_PAD)
                                  and all(classify_lamp(img, ob.box, self.options, ob.score)[0] not in ('red', 'green')
                                          and not possible_lens(img, ob.box, _LAMP_PAD) for ob in lights
                                          if tuple(ob.box) != lit[0].box))
                              or (_repeated_amber_artwork(img, lit[0], lamps)
                                  and all(classify_lamp(img, ob.box, self.options, ob.score)[0] == 'off'
                                          and weak_facade_neighbour(img, ob.box, _LAMP_PAD, lights)
                                          for ob in weak_red)))))):
            lit[0].color, lit[0].size_px = 'off', 0.
            lit = []
        if (paired and self.compact_pair_recheck and self.state == "green"
                and not self.sim_red_pending and not self.stop_heads and not turning
                and self.seen_t is not None and 0. < t-self.seen_t <= 1.):
            _associate_enclosing_box(img, lit, paired, self.pair_votes, previous_t, t)
        previous_empty = self._empty_red_exposure
        self._empty_red_exposure = (t if continuous and not turning and self.state == "red"
                                    and not any(l.relevant and l.color != "off" for l in lamps)
                                    and previous_t == self.seen_t and self.sim_red_pending else None)
        previous_lamps = self._last_lamp_objects
        self._last_lamp_objects = tuple(lamps)
        # A detector crop spanning two disconnected painted rims does
        # not measure a bulb diameter. Keep the restrictive raw vote,
        # but let the existing isolated-amber review inspect later frames.
        if (img is not None and self.state == "none" and not self.sim_red_pending
                and not turning and not paired and len(lit) == 1
                and (separated_yellow_rims(img, lit[0]) or
                     (not self.stop_heads and not self.pair_votes and not self.stop_votes
                      and diffuse_amber_edge(img, lit[0])))):
            lit[0].size_px = 0.
        # Retain the first observation in the low-rate position vote.
        # A repeat must confirm on the same schedule as any round lamp.
        border = (img is not None and self.state == "none" and not self.sim_red_pending
                  and not turning and not paired and len(lit) == 1 and not self.stop_heads
                  and not self.pair_votes and not self.stop_votes and not self.single_red_votes
                  and unresolved_amber_border(img, lit[0], _LAMP_PAD))
        straight_colors = {l.color for l in lit if l.shape in STRAIGHT_SHAPES}
        if len(straight_colors) == 1 and any(l.shape in TURN_SHAPES and l.color not in straight_colors for l in lit):
            self.arrows_separate_t = t
        separate = self.arrows_separate_t is not None and t-self.arrows_separate_t <= self.arrow_memory
        raw, detail = frame_state(lamps, separate)
        # A conflict can outlast both tracking windows. Neither an ordinary
        # colour vote nor a newly acquired pair at the same positions may
        # bypass the current lens check. It can only veto a fresh result.
        measured = tuple(sorted(paired)) if paired else ()
        # A wider or narrower blob in the same aperture cannot evade the
        # veto. Only an exact match can supply a fresh green observation.
        same_lower = same_boxes or any(abs(x-cx) <= 1.5 and abs(y-cy) <= 1.
                                       for cx, cy in lower for x, y in measured)
        new_group = guarded and not same_lower and raw == 'green' and not turning and (
            paired or any(l.color == 'green' and l.shape in STRAIGHT_SHAPES and l.box in current_boxes
                          for l in lit))
        if new_group:
            # Independent lamps need their own votes, even inside the old
            # colour window and the eight-pixel tracking tolerance.
            self.history = deque(row for row in self.history if row[1] != 'green')
            self.pair_votes.clear()
            self.green_reference = None
        rejected_lower = (raw == 'green' and (rejected_switch or
                          (bool(guarded) and not new_group and not (reviewed and measured == lower))))
        if rejected_lower:
            raw, detail = 'unknown', '双灯当前灯孔或检测框未通过复核'
        # Red versus amber is also a conflict. Neither can support
        # straight-ahead travel, even if no green was seen on this frame.
        stop_lamps = [l for l in lit if l.color in ("red", "yellow") and l.shape != "digits"]
        conflict = rejected_lower or (not turning and raw == "unknown" and bool(stop_lamps) and (
            any(l.color == "green" for l in lit) or len({l.color for l in stop_lamps}) > 1))
        if conflict:
            self.history = deque(entry for entry in self.history if entry[1] != "green")
        # A propagated or occluded box cannot provide a fresh permission.
        # Opposing stop colours still count. A compact pair must itself be
        # visible in this image even if its location came from history.
        green_unverified = (raw == "green" and not paired and any(
            not any(tuple(ob.box) == lamp.box and _current_detection(ob) for ob in lights)
            for lamp in lit if lamp.color == "green"))
        if turning or green_unverified:
            # Mid-turn the lights in view mostly belong to other approaches.
            raw_used = "none"
        else:
            raw_used = raw
        # At long range a detector can expose one small, vertical red head
        # while the companion heads remain below threshold. Repeated current
        # red evidence is still a valid stop signal. Keep this narrow so a
        # diffuse panel or a large side signal cannot start the vote.
        single = lit[0] if not paired and raw_used == "red" and len(lit) == 1 else None
        tiny = (single is not None and single.shape == "unknown"
                and 2. <= single.box[2]-single.box[0] <= 6.
                and 6. <= single.box[3]-single.box[1] <= 12.)
        unresolved = (tiny and single.size_px == 0. and single.score < .30
                      and any(tuple(ob.box) == single.box and _current_detection(ob) for ob in lights))
        if (tiny and (.18 <= single.score <= .26 or unresolved) and single.box[3] <= .55*self.H
                and abs((single.box[0]+single.box[2]-self.W)*.5) <= .12*self.W):
            x1, y1, x2, y2 = single.box
            center = ((x1+x2)*.5, (y1+y2)*.5)
            if self.first_red_pixel is None:
                # At most once before a verified green. Missing an exposure
                # can interrupt a vote, never renew this exception.
                self.first_red_pixel = t if unresolved and continuous else -math.inf
            if self.single_red_votes:
                last, position = self.single_red_votes[-1]
                if not consecutive_signal_frames(t, last) or math.dist(center, position) > 4.:
                    self.single_red_votes.clear()
                    self.first_red_pixel = -math.inf
                    self.single_red_armed = False
            if not duplicate_frame:
                self.single_red_votes.append((t, center))
        else:
            self.single_red_votes.clear()
            if not duplicate_frame and self.first_red_pixel is not None:
                self.first_red_pixel = -math.inf
                self.single_red_armed = False
        single_red_confirmed = (not duplicate_frame and len(self.single_red_votes) == 3 and
                                (not self.compact_pair_recheck or self.single_red_armed
                                 or self.first_red_pixel == -math.inf) and
                                (single.score <= .26 or self.first_red_pixel != -math.inf))
        # A single head has its own consecutive vote. Counting it again
        # in ordinary history would refresh a stop on a missing exposure.
        history_state = "none" if tiny else raw_used
        # Neither roadside amber reflections nor unrelated green signals
        # can pool votes. Count each exposure once per current head.
        positions = [((x1+x2)*.5, (y1+y2)*.5) for lamp in lit
                     if history_state == lamp.color and history_state in ("yellow", "green")
                     and lamp.shape != "digits" and not (history_state == "green" and lamp.shape in TURN_SHAPES)
                     and not (separate and lamp.shape in ("arrow_left", "arrow_right"))
                     for x1, y1, x2, y2 in (lamp.box,)]
        if not duplicate_frame:
            self.history.append((t, history_state, detail, positions))
        while self.history and t-self.history[0][0] > self.window:
            self.history.popleft()
        colored = [(s, d) for _, s, d, _ in self.history if s in ("red", "yellow", "green")]
        confirmed = None
        if colored:
            for color in ("red", "yellow", "green"):
                n = sum(s == color for s, _ in colored)
                if color in ("yellow", "green") and color == history_state and n >= self.confirm:
                    n = max((sum(any(math.dist(center, prev) <= 8. for prev in heads)
                                 for _, phase, _, heads in self.history if phase == color)
                             for center in positions), default=0)
                if n >= self.confirm and n >= self.share*len(colored):
                    confirmed = color
                    break
        if single_red_confirmed:
            confirmed = "red"
        if not duplicate_frame and divided and raw_used == 'red':
            if self._vote_for_heads(self.divided_votes, t, 'red', divided, .4):
                confirmed = 'red'
                self.sim_red_pending = True
                self.sim_red_heads = (t, divided)
                self.red_faces = ()
        else:
            self.divided_votes.clear()
        # At 3 Hz four exposures exceed 750 ms. Use the same bounded
        # cadence as the pair tracker. For a previously resolved stop,
        # only the same head(s) can establish a new green, at any rate.
        resolved = False
        centers = []
        if new_group or raw_used in ('red', 'yellow') or (conflict and not self.sim_red_pending):
            self._signal_reference = None
        if not duplicate_frame and not paired and not turning and 1 <= len(lit) <= 2:
            resolved_heads = [head for head in lit if head.shape in STRAIGHT_SHAPES
                              and abs((head.box[0]+head.box[2]-self.W)*.5) < .12*self.W
                              and head.box in current_boxes]
            if conflict and not self.sim_red_pending and self.stop_heads is None:
                # The green already visible beside a stop lamp cannot grant
                # release just because the stop lamp drops out of detection.
                if stop_lamps and all(head in resolved_heads for head in stop_lamps):
                    self.stop_heads = sorted(((x+r)*.5, (y+b)*.5) for x, y, r, b in
                                             (head.box for head in stop_lamps))
            elif len(resolved_heads) == len(lit) and all(head.color == raw_used for head in lit):
                centers = [((x+r)*.5, (y+b)*.5) for x, y, r, b in (head.box for head in lit)]
                if raw_used == "green" and self.stop_heads is not None:
                    centers = _matching_stop_heads(self.stop_heads, centers)
        if centers:
            resolved = self._vote_for_heads(self.stop_votes, t, raw_used, centers, .4)
            if raw_used in ("red", "yellow") and not self.sim_red_pending:
                # One current stop candidate vetoes a start. Remember its
                # identity without shortening the stop vote. A previous
                # green majority cannot release it, even on a fast camera.
                # A border without an aperture still vetoes this start.
                # Register a resolved position only if it appears again.
                if resolved or (self.stop_heads is None and not border):
                    self.stop_heads = self.stop_votes[-1][2]
                if resolved:
                    confirmed = raw_used
            elif resolved and raw_used == self.state == "green" and self.stop_heads is None:
                confirmed = "green"
        else:
            self.stop_votes.clear()
        # Slow cameras can exceed the ordinary colour window. Count only
        # consecutive observations of the same two heads. A missed exposure,
        # turn, conflicting colour or excessive gap breaks the sequence.
        reacquired_red = False
        pair_confirmed = False
        if not duplicate_frame and paired and raw_used in ("red", "yellow", "green"):
            # Only tracked greens or stop colours get the jitter margin.
            steady = (len(self.pair_votes) >= self.confirm and not self.sim_red_pending
                      and self.state == self.pair_votes[-1][1] == raw_used == "green"
                      and self.seen_t == self.pair_votes[-1][0])
            max_gap = .40 if red_heads or steady or raw_used == "red" else .36
            pair_confirmed = self._vote_for_heads(self.pair_votes, t, raw_used, paired, max_gap)
            # Once red is established, a fresh view of those same two
            # red cores supports the restriction immediately. A single
            # empty exposure may interrupt the vote, never a colour
            # change. Do not add votes or shorten the green sequence.
            if (continuous and raw_used == self.state == 'red' and self.sim_red_pending
                    and previous and previous[0] == self.seen_t and 0. < t-self.seen_t <= .6
                    and len(paired) == len(previous[1]) == 2
                    and all(math.dist(a, b) <= 4. for a, b in zip(sorted(paired), sorted(previous[1])))
                    and previous_t in (self.seen_t, previous_empty)):
                # Scope the exclusion to this already restrictive frame. Keep
                # the original colour vote and all conflicts on any green.
                forward = [l for l in lit if l.color == 'red' and l.shape in STRAIGHT_SHAPES]
                if len(forward) == 2 and len(lit) == 3:
                    for lamp in lit:
                        if side_housing_strip(img, lamp, paired):
                            lamp.relevant = False
                            lit = forward
                            break
                if all(l.color == 'red' and l.shape in STRAIGHT_SHAPES for l in lit):
                    confirmed = 'red'
                    reacquired_red = previous_t == previous_empty
            if (confirmed is None or raw_used == 'yellow') and pair_confirmed:
                confirmed = raw_used
            elif (follow_green or same_lower) and raw_used == 'green' and not pair_confirmed:
                # After a miss or a conflict, pre-gap votes still in the
                # colour window must not make a returning pair fresh.
                confirmed = None
        else:
            self.pair_votes.clear()
        if self.stop_heads is not None and raw_used == "green":
            # Every green contributing to this vote matched the original
            # stop positions, even when another green appeared alongside.
            if resolved:
                confirmed = "green"
                self.stop_heads = None
            elif confirmed == "green":
                confirmed = None
        if not duplicate_frame and paired and raw_used == 'yellow':
            # The two upper apertures are dark and both middle apertures
            # are lit. A prior green cannot authorize travel during voting.
            self.sim_red_heads = (t, paired)
            self.sim_red_pending = True
            if confirmed != 'yellow' and self.state == 'green':
                self.state, self.detail = 'unknown', '双灯中部亮起，等待复核黄灯'
        if not duplicate_frame and ((paired and confirmed == raw_used == "red") or (single_red_confirmed and confirmed == "red")):
            self.sim_red_pending = True
            self.stop_heads = None
            if paired:
                self.sim_red_heads = (t, paired)
                self.red_faces = _red_faces(img, paired)
                if (self.compact_pair_recheck and self.red_faces and pair_confirmed
                        and not turning and not conflict):
                    self._signal_reference = SignalPairReference.capture(img, self.red_faces, lamps, current_boxes)
        if self.sim_red_pending:
            # Do not release a visually established red on a missed box or
            # a green billboard. Require positive evidence on this frame.
            if confirmed == raw_used == "green" and pair_confirmed:
                self._lower_pair_guard = _lower_pair_geometry(self.red_faces, paired)
                if self._lower_pair_guard:
                    self.red_faces = ()
                self.sim_red_pending = False
                self.sim_red_heads = None
            elif confirmed == "green":
                confirmed = None
        if self.sim_red_pending or new_group:
            self._lower_pair_guard = ()
        if (paired and raw_used == "green" and red_heads and not turning and not self.sim_red_pending
                and (confirmed == "green" or (self.state == "green" and confirmed is None))):
            # Renew positions from this image, without extending the colour
            # hold or adding a vote for a missing exposure.
            self.green_reference = (t, _upper_positions(paired, red_heads))
        elif turning or self.sim_red_pending:
            self.green_reference = None
        # A previous majority must not manufacture a fresh observation on
        # an image that no longer shows the same colour.
        if duplicate_frame:
            confirmed = None
        if confirmed != raw_used:
            confirmed = None
        if confirmed is not None:
            self.state, self.seen_t = confirmed, t
            if confirmed == 'green':
                self.first_red_pixel = None
            self.detail = detail if single_red_confirmed else next(d for s, d in reversed(colored) if s == confirmed)
        elif self.seen_t is None or t-self.seen_t > self.hold:
            self.state, self.detail = ("unknown", "等待重新确认放行信号") if self.sim_red_pending else ("none", "")
        distance = math.nan
        # Any lit lamp serves (arrows are drawn inside the same disc); glare makes lamps look larger, so
        # this is a rough figure used only to tell "still far away" from "at the junction".
        # Keep the largest recent size to account for a partly visible lens.
        # Once a physical pair has been confirmed, a previous unrelated
        # side housing cannot supply its range. Keep all current conflicts.
        if self.distance_memory is None:
            self.distance_memory = deque()
        # The colour window can confirm red before four consecutive
        # pair votes. Once two current exposures agree geometrically,
        # do not mix an earlier unrelated box into this pair's diameter.
        matched = confirmed == raw_used and (pair_confirmed or (
            confirmed == 'red' and paired and (len(self.pair_votes) >= 2 or reacquired_red)))
        for lamp in lit:
            if lamp.shape != "digits" and lamp.size_px > 0:
                # Keep every colour vote and green veto. Thin structures
                # cannot replace the diameter of two current red lamps.
                if matched and confirmed == "red" and (
                        _thin_amber_edge(img, lamp) or _vertical_amber_strip(img, lamp)
                        or _horizontal_red_trim(img, lamp) or _nested_housing(lamp, lit)
                        or (pair_confirmed and _spans_side_housing(lamp, paired))):
                    continue
                x1, y1, x2, y2 = lamp.box
                center = ((x1+x2)*.5, (y1+y2)*.5)
                if (paired and raw_used == "red" and lamp.color == "red"
                        and lamp.shape == "unknown" and lamp.score < .4
                        and min(abs(center[0]-x) for x, _ in paired) > abs(paired[0][0]-paired[1][0])
                        and sum(head.color == "red" and head.shape == "round" for head in lit) == 2):
                    continue
                # A diameter inferred from spacing belongs to the two
                # heads together. Keep measured sizes and confirmed ranges
                # independent of any subsequent change in pairing.
                provisional = (lamp.size_pair_px if raw_used == lamp.color == 'red'
                               and not self.sim_red_pending and confirmed is None
                               and len(self.pair_votes) == 1 else None)
                self.distance_memory.append((t, lamp.size_px, center, lamp.shape in STRAIGHT_SHAPES,
                                             provisional))
        while self.distance_memory and t-self.distance_memory[0][0] > self.hold:
            self.distance_memory.popleft()
        if self.distance_memory and math.isfinite(fx) and fx > 0:
            if paired and raw_used in ("red", "yellow", "green"):
                # Apply the pair's horizontal gate to history. Keep current
                # potential stop lenses even outside it. An unresolved, weak
                # third red blob cannot size two resolved forward reds.
                left, right = sorted(paired, key=lambda point: point[0])
                span = right[0] - left[0]
                # A side light can first pair with one of the forward
                # lights. After three matching red pairs, that shared head
                # cannot carry the earlier, unrelated spacing into this
                # pair. Keep every current observation and every real lens.
                stable_red = (matched and confirmed == 'red' and not turning
                              and len(self.pair_votes) >= 3 and span > 0.)
                sizes = []
                for stamp, size, center, resolved_head, prior in self.distance_memory:
                    if stamp != t:
                        if not resolved_head or not left[0]-span <= center[0] <= right[0]+span:
                            continue
                        if (stable_red and prior and prior[1][0]-prior[0][0] > 1.5*span
                                and (prior[0][0] < left[0]-span or prior[1][0] > right[0]+span)):
                            continue
                    sizes.append(size)
            else:
                sizes = [size for stamp, size, center, resolved_head, _ in self.distance_memory
                         if not matched or stamp == t or (resolved_head and any(
                             math.dist(center, head) <= 8. for head in paired))]
            if sizes:
                distance = fx*self.lamp_m/max(sizes)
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
        elif self.state == "unknown":
            note = self.detail
        elif raw == "unknown":
            note = detail
        # Do not turn an unassigned green arrow into an uncontrolled road
        # or release a stop on the strength of a different movement's green.
        arrow_only = (not turning and raw == "unknown" and any(l.color == "green" for l in lit)
                      and all(l.shape in TURN_SHAPES or l.shape == "digits" for l in lit))
        state = "unknown" if (arrow_only or conflict) and self.state in ("none", "green") else self.state
        # Keep the immediate stop vote. A padded component larger than
        # its entire housing is not a resolved lens diameter. Mark only
        # isolated weak candidates, never a phase or a colour conflict.
        unresolved_amber = False
        if (state == "none" and raw == "yellow" and not turning and len(lit) == 1
                and not self.sim_red_pending and self.stop_heads is None):
            lamp = lit[0]
            unresolved_amber = border
            if border:
                lamp.shape = "unknown"
            x, y, xmax, bottom = map(round, lamp.box)
            if (not unresolved_amber and lamp.shape == "unknown" and lamp.score < .35 and 4 <= xmax-x
                    and lamp.size_px >= bottom-y >= 1.5*(xmax-x)
                    and 0 <= x < xmax <= self.W and 0 <= y < bottom <= self.H
                    and not _distinct_amber_lens(img, lamp.box)):
                face = img[y:bottom, x:xmax]
                middle = face[len(face)//3:len(face)-len(face)//3, 1:-1]
                _, sat, value = cv2.split(cv2.cvtColor(middle, cv2.COLOR_BGR2HSV))
                unresolved_amber = bool(value.max() < 210 and not ((sat >= 150) & (value >= 110)).any())
        panel, self._amber_panel = self._amber_panel, None
        inspected = False
        if (uncommitted and state == 'none' and not turning and not paired and not divided
                and not conflicting_colour and not self.stop_heads and not self.sim_red_pending
                and not self.stop_memory and not self.green_reference and not self._lower_pair_guard
                and not self.single_red_votes and not weak_red and all(_current_detection(ob) for ob in lights)):
            if (raw == 'yellow' and fresh_single and len(lamps) == 1
                    and (len(lights) == 1 or (neighbour is not None and not possible_lens(img, neighbour, _LAMP_PAD)))
                    and all(when == t or (color in ('none', 'unknown') and not positions)
                            for when, color, _, positions in self.history)):
                self._amber_panel = AmberPanel.capture(img, lamps[0], t, _LAMP_PAD)
            elif raw == 'yellow' and current_pair and clear_history and continuous:
                self._amber_panel = PairedPrintReview.capture_pair(img, lamps, previous_lamps, t, _LAMP_PAD)
            elif (panel is not None and continuous and 0. < t-panel.stamp <= 20.
                  and (raw == 'none' or (raw == 'unknown' and len(lamps) == 1))):
                verified = panel.check(img, lamps, lights, _LAMP_PAD)
                if verified is not None:
                    self._amber_panel, inspected = panel, verified
        return TrafficSignal(enabled=True, state=state, raw_state=raw, lamps=lamps,
                             amber_panel_at=self._amber_panel.stamp if self._amber_panel else None,
                             amber_panel_verified=inspected,
                             unresolved_amber=unresolved_amber,
                             note=detail if (arrow_only or conflict) and state == "unknown" else note,
                             green_pair_frames=len(self.pair_votes) if self.state == raw_used == "green" else 0,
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

    def _cut_housing(self, box):
        return box[1] <= 1 or box[0] <= 1 or box[2] >= self.W-2

    def _review_history(self, lit):
        """Classify the present face independently of unconfirmed votes.

        A single missed match must not disable all later pixel checks for
        the entire voting window. Never remove old votes or review a new
        location against a different head, colour or confirmed phase.
        """
        prior = [(phase, points) for _, phase, _, points in self.history if phase != 'none']
        if not prior:
            return True
        if len(lit) != 1 or len(prior) > 2:
            return False
        lamp = lit[0]
        x, y, u, v = lamp.box
        center = ((x+u)/2, (y+v)/2)
        return (lamp.color == 'yellow' and lamp.shape == 'unknown' and 0. < lamp.score < .35
                and 3.5 <= u-x <= 5.5 and lamp.size_px >= v-y-1.5
                and all(phase == 'yellow' and len(points) == 1 and math.dist(points[0], center) <= 1.
                        for phase, points in prior))

    def _graphic_set(self, scene, image, detections, lit):
        """Require independent evidence for every vote, including weak neighbouring crops."""
        if len({tuple(ob.box) for ob in detections}) != len(detections):
            return False
        if not all(stable_graphic(scene, image, lamp, _LAMP_PAD) for lamp in lit):
            return False
        for ob in detections:
            if any(tuple(ob.box) == lamp.box for lamp in lit):
                continue
            if not possible_lens(image, ob.box, _LAMP_PAD):
                continue
            color, shape, size = classify_lamp(image, ob.box, self.options, ob.score)
            if (color == 'yellow' and shape == 'unknown' and is_amber_surface(
                    image, ob.box, fallback=size == 0., score=ob.score)):
                continue
            candidate = TrafficLamp(tuple(ob.box), float(ob.score), color, shape, True, size)
            if not stable_graphic(scene, image, candidate, _LAMP_PAD):
                return False
        return True

    def _unlit_margin_neighbours(self, image, detections, lamps):
        """Review subthreshold proposals overlapping the two surfaces as well."""
        for ob in detections:
            if any(tuple(ob.box) == lamp.box for lamp in lamps):
                continue
            color, shape, size = classify_lamp(image, ob.box, self.options, ob.score)
            if color in ('red', 'green'):
                return False
            if color == 'off' or self._cut_housing(ob.box) or not possible_lens(image, ob.box, _LAMP_PAD):
                continue
            if not (color == 'yellow' and is_amber_surface(
                    image, ob.box, fallback=size == 0. and shape == 'unknown', score=ob.score)):
                return False
        return True

    # ------------------------------------------------------------------ stop position
    def _distant_side_car(self, ob, cam, offset_m):
        """Check the whole ground contact before a weak range can seed the queue."""
        if (ob.cls != "car" or ob.in_corridor or ob.zone != "far" or ob.ttc_s != math.inf
                or ob.distance_status != "low" or ob.distance_limited or ob.distance_source == "track_predicted"
                or ob.detection_source != "detector" or ob.observation_age_s != 0.
                or ob.wiper_contact_occluded or ob.wiper_overlap != 0.
                or not abs(ob.distance_lateral_m) > self.vehicle_half_m
                or cam is None or not cam.calibrated or (cam.width, cam.height) != (self.W, self.H)
                or not 0. <= offset_m < math.inf):
            return False
        # At the far end of a wide-angle image, a tiny car's bottom corners
        # project several metres sideways even when its visible centre is in
        # the forward lane.  A current detector box near the optical centre,
        # with no explicit lane-outside/edge-flank evidence, is the queue car
        # shown by the camera and must not be discarded by that unstable
        # corner projection.
        centre_u = .5 * (float(ob.box[0]) + float(ob.box[2]))
        if (not ob.lane_outside and not ob.edge_flank
                and abs(centre_u - .5 * self.W) <= .10 * self.W
                and math.isfinite(ob.distance_forward_m)
                and ob.distance_forward_m <= float(self.stop_options.get("lead_max_m", 25.))):
            return False
        # A nearby reading from any current visual estimate takes precedence
        # over a more distant filtered range.
        ranges = (ob.distance_m, ob.distance_forward_m, ob.distance_ground_m, ob.distance_depth_m,
                  ob.distance_height_m, ob.distance_observation_m, ob.distance_unadjusted_m)
        if any(d <= self.protected_range_m for d in ranges):
            return False
        # A small box near the horizon can get a short, low-confidence
        # range. Require both bottom corners, including the unsmoothed
        # detection if available, beyond the queue range and on the same
        # side outside the entire lane. Keep a pixel for edge uncertainty.
        o = self.stop_options
        lane = max(float(o.get("lane_half_width_m", 1.75)), float(o.get("ahead_half_width_m", 1.3)))
        far = max(float(o.get("lead_max_m", 25.)), self.protected_range_m) + offset_m
        side = math.copysign(1., ob.distance_lateral_m)
        boxes = (ob.box,) if ob.detector_box is None else (ob.box, ob.detector_box)
        for left, top, right, bottom in boxes:
            if not (1. < left < right < self.W-2 and 0. < top < bottom < self.H-2
                    and (right-left)*far < cam.fx*lane and (bottom-top)*far < cam.fy*lane):
                return False
            depth, lateral = cam.image_to_ground([left-1., right+1.]*2,
                                                  [bottom-1., bottom-1., bottom+1., bottom+1.])
            if not (np.isfinite(depth).all() and np.isfinite(lateral).all()
                    and (depth > far).all() and (side*lateral > lane).all()):
                return False
        return True

    def _uncertain_queue_car(self, ob, cam):
        """A scaled depth estimate alone cannot place a side car in our lane."""
        if (cam is None or not cam.calibrated or ob.in_corridor or ob.zone != 'far'
                or ob.cls != 'car' or ob.track_id is None or ob.distance_status != 'low'
                or math.isfinite(ob.distance_ground_m) or ob.distance_source != 'metric3d'
                or not 0. < ob.distance_scale < 1. or not 0. < ob.distance_depth_m < math.inf):
            return False
        boxes = (ob.box,) if ob.detector_box is None else (ob.box, ob.detector_box)
        return all(b[2] < cam.cx for b in boxes) or all(b[0] > cam.cx for b in boxes)

    def locate_stop(self, signal: TrafficSignal, img, cam, obstacles: list[Obstacle], t: float,
                    vehicle_classes=(), offset_m: float = 0., scale: float = 1., road_mask=None,
                    outside_lane=(), *, visual_stop=None, visual_camera=None) -> None:
        """Fill signal.stop when the light requires stopping (red or yellow).

        `cam` projects the ground in metres from the camera's ground point (None = no metric
        camera: only a lead vehicle can be used). Markings measured with calibrated
        geometry are already metric. Leave the user scale on obstacle ranges and
        on estimates made without calibration.
        """
        supplied = signal.stop
        supplied_metric = signal.stop_measured
        signal.queue_guard = None
        signal.distant_stop_candidate = False
        fresh = math.isfinite(t) and (self.stop_timestamp is None or t > self.stop_timestamp)
        if fresh:
            self.stop_timestamp = t
        signal.stop_measured = False
        # Observe the road during a stop vote, but publish nothing until the
        # colour is confirmed. Otherwise the first confirmed stop has no bar
        # and starts a latched WAIT even after several clear measurements.
        priming = (fresh and signal.enabled and signal.state == "none" and signal.raw_state in ("red", "yellow")
                   and not signal.turning and signal.observation_age_s == 0.
                   and cam is not None and cam.calibrated)
        if not priming and (not signal.enabled or signal.state not in ("red", "yellow")):
            self.stop_memory = self.lead_memory = self.stop_candidate = self.reached_memory = None
            self.queue_limits.clear()
            self.nearest_marking = math.inf
            return
        o = self.stop_options
        half = float(o.get("ahead_half_width_m", 1.3))
        cleared_lead = False
        # A side vehicle can be identified one frame after it first entered
        # the queue calculation.  Do not keep the old lead target once the
        # same tracked vehicle has current, explicit outside-lane evidence.
        # A missing association still keeps the normal short memory below.
        if self.lead_memory is not None and outside_lane:
            remembered = self.lead_memory[1][1]
            outside_tracks = {
                ob.track_id for ob in obstacles
                if id(ob) in outside_lane and not ob.in_corridor
                and ob.track_id is not None
            }
            if (id(remembered) in outside_lane
                    or (remembered.track_id is not None
                        and remembered.track_id in outside_tracks)):
                self.lead_memory = None
                cleared_lead = True
        hold = float(o.get("hold_s", .6))
        lead_hold = float(o.get("lead_hold_s", max(1.5, hold)))
        gap = float(o.get("lead_gap_m", 2.0))
        # Keep an independent history for possible flank traffic. A weak
        # side range must never overwrite a missed, confirmed queue or bar.
        if fresh:
            self.queue_limits = {key: pair for key, pair in self.queue_limits.items()
                                 if 0. <= t-pair[0] <= lead_hold}
        lead = None
        for ob in obstacles:
            # Keep all boxes for masking the paint below, including a
            # positively separated car in the neighbouring queue.
            # Before colour confirmation the pipeline has already checked
            # the current lane, but the stop-specific set is not yet built.
            # Do not seed lead_memory with a verified side vehicle while
            # voting. A real lead missed in this frame retains its hold.
            separated = (priming and ob.lane_outside and ob.observation_age_s == 0.
                         and ob.detection_source == "detector")
            if not ob.in_corridor and (id(ob) in outside_lane or separated):
                if fresh:
                    self.queue_limits.pop(ob.track_id, None)
                continue
            # Do not seed a queue from a tiny, central car during the colour
            # vote itself. It must still be visible on a confirmed red/yellow
            # exposure before it can become the stopping position.
            if (priming and not ob.in_corridor and not ob.lane_outside and not ob.edge_flank
                    and abs(.5 * (float(ob.box[0]) + float(ob.box[2])) - .5 * self.W) <= .10 * self.W):
                continue
            if vehicle_classes and ob.cls not in vehicle_classes:
                continue
            # Do not use a partial or conflicting range as the stop point.
            # Keep uncertain lane membership conservative above, while a
            # malformed range cannot pull the queue target back to the bonnet.
            range_usable = (ob.distance_valid and not ob.distance_conflict and not ob.distance_borrowed
                            and ob.distance_status not in ("partial", "conflict"))
            if range_usable and math.isfinite(ob.distance_lateral_m) and math.isfinite(ob.distance_forward_m):
                if abs(ob.distance_lateral_m) <= half and ob.distance_forward_m > 0:
                    if fresh and not signal.turning and self._distant_side_car(ob, cam, offset_m):
                        continue
                    if (fresh and self._uncertain_queue_car(ob, cam)
                            and 0. <= ob.observation_age_s <= lead_hold
                            and sum(other.track_id == ob.track_id for other in obstacles) == 1):
                        self.queue_limits[ob.track_id] = (t-ob.observation_age_s, ob.distance_forward_m)
                        continue
                    if fresh and ob.observation_age_s == 0. and ob.detection_source == 'detector':
                        self.queue_limits.pop(ob.track_id, None)
                    if lead is None or ob.distance_forward_m < lead[0]:
                        lead = (float(ob.distance_forward_m), ob)
            elif ob.zone == "truncated" and ob.box[0] <= self.W/2 <= ob.box[2] and lead is None:
                lead = (0., ob)
        if self.queue_limits and not priming:
            # Combining the shortest gap with the oldest exposure bounds
            # every candidate at any non-negative feedback speed.
            stamps, distances = zip(*self.queue_limits.values())
            signal.queue_guard = StopTarget('lead_vehicle', max(0., min(distances)-gap),
                                           observation_age_s=t-min(stamps) if fresh else math.inf)
        # A queue car can be missed for several camera exposures while the
        # vehicle is braking. Keep its position long enough to avoid falling
        # back to a more distant crosswalk during that brief detector gap.
        lead_age = 0.
        if lead is not None:
            # A flow-propagated box is still useful for masking and braking,
            # but its last detector exposure is the origin of the hold.
            age = lead[1].observation_age_s
            lead_age = age if math.isfinite(age) and age >= 0. else math.inf
            if fresh and lead_age <= lead_hold:
                self.lead_memory = (t-lead_age, lead)
        elif self.lead_memory is not None and 0. <= t-self.lead_memory[0] <= lead_hold:
            lead_age = t-self.lead_memory[0]
            lead = self.lead_memory[1]          # one missed association must not move the stop position to the far crossing
        marking = found = None
        measured_line = measured_crossing = False
        repeated_line = False
        previous, self.stop_candidate = self.stop_candidate, None
        if cam is not None and o.get("markings", True):
            # When this instance also classified the lamps, verify that
            # the same forward head(s) were detected in adjacent frames.
            # Other callers provide an already confirmed sensor state.
            supported = (self.last_t is None and not priming) or (
                self.last_t == t and max(len(self.stop_votes), len(self.pair_votes)) >= 2)
            metric = (fresh and supported and cam.calibrated and not signal.turning and signal.observation_age_s == 0.
                      and (priming or signal.raw_state == signal.state) and 0. <= offset_m < math.inf)
            key = (signal.raw_state, offset_m) if metric else None
            adjacent = fresh and not priming and previous is not None and consecutive_signal_frames(t, previous[0])
            # Only a confirmed near edge may survive the appearance of a
            # thin parallel stripe. Compare in the camera's ground frame.
            tracked = (previous[1].distance_m + offset_m
                       if adjacent and metric and key == previous[2] and previous[3] and lead is None else None)
            # A tiny box near the calibrated horizon can contain only one
            # warm pixel. Keep it in the red vote. A start veto may be
            # deferred once, only after checking the current foreground.
            inspect = (priming and self._distant_candidate_lamp is None and signal.raw_state == 'red'
                       and self.first_red_pixel == self.last_t == t
                       and supplied is None and previous is None and not self.sim_red_pending
                       and self.stop_heads is None and lead is None and road_mask is not None
                       and img.shape == (cam.height, cam.width, 3) and len(self.single_red_votes) == 1
                       and any(lamp is current for current in self._last_lamp_objects
                               for lamp in signal.lamps if lamp.relevant and lamp.color == 'red'))
            scan = {} if inspect else None
            found = find_stop_marking(img, cam, [ob.box for ob in obstacles], o, road_mask=road_mask,
                                      tracked_line_m=tracked, debug=scan)
            if scan and found is None and self.stop_memory is None and self.reached_memory is None:
                lamp = next((l for l in signal.lamps if l.relevant and l.color == 'red'), None)
                if lamp is None:
                    lamp = None
                if lamp is not None:
                    x, y, u, v = map(round, lamp.box)
                else:
                    x = y = u = v = 0
                if lamp is not None:
                    b, g, r = cv2.split(img[y:v, x:u].astype(np.int16))
                    hot = (r >= 235) & (r-g >= 50) & (r-b >= 100)
                    near = scan['frac'][scan['xs'] <= 7.]
                    signal.distant_stop_candidate = bool(
                        0. < cam.horizon_v()-v < .1*cam.fy and v-y <= .03*cam.fy and u-x <= .02*cam.fx
                        and hot.sum() == 1 and len(near) >= 20 and np.isfinite(near).all()
                        and np.nanmax(scan['frac']) < .3)
                    if signal.distant_stop_candidate:
                        self.single_red_armed = True
                        self._distant_candidate_lamp = lamp
            if found is not None:
                raw = found.distance_m
                found.distance_m = max(0., raw-offset_m) * (1. if cam.calibrated else scale)
                # The second image must see the same marking again. A zebra
                # or a more distant stripe cannot confirm a nearer stop bar.
                if adjacent and previous[1].kind == found.kind:
                    delta = previous[1].distance_m-found.distance_m
                    agrees = abs(delta) <= float(o.get("agree_m", 3.))
                    repeated_line = (found.kind == "stop_line" and not previous[1].reached
                                     and agrees and -.5 <= delta <= 1.8)
                    measured_line = metric and key == previous[2] and repeated_line
                    # Only two current, calibrated observations of the same
                    # near edge can support a rolling approach to a zebra.
                    # Never advance the target to a crossing beyond a lost bar.
                    measured_crossing = (metric and key == previous[2] and found.kind == "crosswalk"
                                         and not previous[1].reached and agrees and -.25 <= delta <= 1.8
                                         and found.distance_m <= self.nearest_marking+.25
                                         and road_mask is not None and lead is None and supplied is None)
                    if measured_line or measured_crossing or (agrees and t-previous[0] <= .3):
                        found.band_px = _band(cam, raw, o, self.W, self.H)
                        if metric and key == previous[2] and not found.reached:
                            self.nearest_marking = min(self.nearest_marking, found.distance_m)
                        self.stop_memory = (t, found)
                        marking = found
                if fresh:
                    confirmed = measured_line and not found.reached and lead is None and supplied is None
                    self.stop_candidate = (t, found, key, confirmed)
            if marking is None and self.stop_memory is not None and t-self.stop_memory[0] <= hold:
                marking = self.stop_memory[1]
            # Once the marking has reached the bonnet, anything found further on (the crossing on the far
            # side of the junction) is beyond the stop position: keep "reached" for a while.
            if marking is not None and marking.reached:
                self.reached_memory = (t, marking)
            elif self.reached_memory is not None and t-self.reached_memory[0] <= float(o.get("reached_hold_s", 4.)):
                marking = self.reached_memory[1]
        if priming:
            return
        # A current range accompanying the exposure is independent of paint.
        # Do not erase it on a miss or displace a closer stop or queue.
        if cleared_lead and supplied is not None and supplied.kind == "lead_vehicle":
            # The previous queue target was produced by the same vehicle that
            # is now explicitly outside the lane. It must not be re-used as a
            # supplied stop after the live association has been rejected.
            supplied = None
            signal.stop_measured = False
        if supplied is not None and supplied.kind != "none":
            if (marking is None or (not marking.reached and (supplied.reached
                    or not math.isfinite(supplied.distance_m) or supplied.distance_m < marking.distance_m))):
                marking = supplied
        if lead is not None and marking is None and lead[0] > float(o.get("lead_max_m", 25.)):
            lead = None         # a vehicle far ahead may be beyond the junction: it does not mark where to stop
        lead_margin = float(o.get("lead_margin_m", 1.))
        same_lane_queue = bool(lead is not None and (
            getattr(lead[1], "in_corridor", False)
            or (not getattr(lead[1], "lane_outside", False)
                and not getattr(lead[1], "edge_flank", False)
                and getattr(lead[1], "detection_source", "detector") == "detector"
                and float(getattr(lead[1], "observation_age_s", 0.)) == 0.
                and float(getattr(lead[1], "score", 0.)) >= .20
                and math.isfinite(getattr(lead[1], "distance_lateral_m", math.nan))
                and abs(lead[1].distance_lateral_m) <= half
                and not self._distant_side_car(lead[1], cam, offset_m))))
        queue_extension = float(o.get("queue_extension_m", 6.))
        # A rough crossing estimate can overlap the queue. Never extend a
        # stop past a visible boundary, or revive a gap once it was reached.
        overlaps_estimated_crossing = bool(
            same_lane_queue and marking is not None and marking.kind == "crosswalk"
            and marking.segment_px is None and not (marking is supplied and supplied_metric)
            and math.isfinite(marking.distance_m)
            and 0. <= lead[0]-marking.distance_m <= queue_extension)
        # Compare *stopping positions* in the bumper frame. A vehicle just
        # beyond a measured bar can still require stopping before the bar.
        # Do not turn an unconfirmed stripe into rolling queue permission.
        measured_boundary = bool(marking is not None and not marking.reached and fresh
                                 and math.isfinite(marking.distance_m) and marking.distance_m > 0.
                                 and ((marking is supplied and supplied_metric and marking.kind == 'stop_line')
                                      or (marking is found and (measured_line or measured_crossing))))
        distance = max(0., lead[0]-gap) if lead is not None else math.inf
        if lead is not None and (marking is None or (not marking.reached and (
                lead[0] <= marking.distance_m + min(lead_margin, gap) or overlaps_estimated_crossing
                or (measured_boundary and distance < marking.distance_m)))):
            name = f"#{lead[1].track_id}" if lead[1].track_id is not None else ""
            band = _band(cam, distance/max(scale, 1e-6)+offset_m, o, self.W, self.H) if cam is not None else None
            signal.stop = StopTarget("lead_vehicle", distance, note=(
                f"前车{name}约 {lead[0]:.1f} m，留 {gap:g} m 间距" if lead[0] > 0 else f"前车{name}贴近车头"),
                band_px=band, observation_age_s=lead_age,
                stop_bar_m=(marking.distance_m if marking is not None and marking.kind in ('stop_line', 'crosswalk')
                            and (marking.kind == 'stop_line' or marking.segment_px is not None)
                            and math.isfinite(marking.distance_m) else math.inf))
        elif marking is not None:
            signal.stop = marking
            signal.stop_measured = measured_boundary
        else:
            signal.stop = StopTarget("none", math.nan, note="未识别到停止线或人行横道")
        if visual_stop is not None:
            # Keep the lane tracker's own calibration. A replacement carries
            # its own approach evidence, never the previous target's range flag.
            camera = visual_camera if visual_camera is not None else cam
            # A colour confirmed by the normal vote window may lack a separate
            # pair vote. A repeated, current grid edge can still corroborate
            # an independently tracked bar. It cannot initiate an approach.
            corroborates = (repeated_line and found is not None and signal.stop is found
                            and found.segment_px is not None and not found.reached
                            and lead is None and supplied is None and road_mask is not None
                            and visual_stop.kind == "stop_line" and visual_stop.approach
                            and visual_stop.segment_px is not None and cam.calibrated
                            and self.last_t == t and signal.state == signal.raw_state and not signal.turning
                            and signal.state in ('red', 'yellow')
                            and any(l.relevant and l.color == signal.state for l in signal.lamps)
                            and signal.observation_age_s == 0. and math.isfinite(visual_stop.distance_m)
                            and not any(l.relevant and l.color == 'green' for l in signal.lamps))
            selected = visual_stop.reconcile(signal.stop, camera, offset_m,
                                             measured=camera is not None and (signal.stop_measured or corroborates))
            if selected is not signal.stop:
                signal.stop, signal.stop_measured = selected, False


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


def _nanpercentile_rows(values: np.ndarray, percentile: float) -> np.ndarray:
    """Linear NaN-aware percentiles along rows without sorting every sample."""
    count = np.count_nonzero(~np.isnan(values), axis=1)
    rank = (count-1)*(float(percentile)/100.)
    low = np.floor(np.maximum(rank, 0.)).astype(np.intp)
    high = np.ceil(np.maximum(rank, 0.)).astype(np.intp)

    # A NaN sorts last; replacing it with +inf leaves the valid prefix and all real infinities intact.
    ordered = np.partition(np.where(np.isnan(values), np.inf, values), np.unique(np.r_[low, high]), axis=1)
    row = np.arange(len(count))
    a, b = ordered[row, low], ordered[row, high]
    fraction = rank-low

    with np.errstate(invalid="ignore"):
        delta = b-a
        result = np.add(a, delta*fraction)
        # Match NumPy's linear-quantile rounding on the upper interpolation half.
        np.subtract(b, delta*(1-fraction), out=result, where=fraction >= .5,
                    casting="unsafe", dtype=type(result.dtype))
    result[count == 0] = np.nan
    return result

def find_stop_marking(img: np.ndarray, cam, boxes, options: dict | None = None, debug: dict | None = None,
                      road_mask: np.ndarray | None = None, *, tracked_line_m: float | None = None) -> StopTarget | None:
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
        dark = _nanpercentile_rows(masked, 30.)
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
            # A thin parallel edge beyond a previously measured bar can
            # flicker across the white threshold as it moves between rows.
            # Keep only the first full-width stripe, visible now, with a
            # clear gap to a distinctly thinner or dimmer line behind it.
            if (tracked_line_m is None or index or len(full_runs) != 2
                    or not 0. <= tracked_line_m-xs[a] <= 1.8 or length > .65
                    or white[a:b].any(axis=0).mean() < .85):
                continue
            c, d = full_runs[1]
            if (not 1.45 <= xs[c]-xs[a] <= 2.85 or (d-c)*step > .31
                    or not np.mean(frac[b:c]) <= .30):
                continue
            # Use the lower quantile across the lane. The white fingers
            # of a zebra can overlap just part of the rear stripe's row.
            if b-a < 1.5*(d-c) and dark[a:b].max() < dark[c:d].max()+20.:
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
