"""叠加显示：当前道路引导、独立运动预测、障碍物与转向建议。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..planning.advisory import CLS_TEXT, STATE_TEXT
from ..types import FrameResult, straight_motion_warning, turn_label, motion_evidence_warning
from .text import TextPainter

C_ROAD, C_EDGE, C_CORR = (60, 200, 60), (0, 190, 255), (255, 160, 60)
C_CENTER = (255, 255, 0)
WHITE, GRAY = (235, 235, 235), (170, 170, 170)
STATE_COLOR = {"CRUISE": (80, 220, 80), "SLOW": (0, 200, 255), "STOP": (70, 70, 255), "LOST": (70, 70, 255),
               "WAIT": (70, 70, 255), "PASS": (0, 200, 255)}
LAMP_COLOR = {"red": (60, 60, 255), "yellow": (0, 215, 255), "green": (90, 230, 90), "off": (170, 170, 170)}
STATUS_COLOR = {"ok": (80, 220, 80), "low": (0, 200, 255), "hold": (0, 200, 255), "fail": (70, 70, 255)}
DIR_COLOR = {"left": (255, 200, 0), "right": (255, 200, 0), "straight": (80, 220, 80), "unknown": GRAY}
# "centerline" is the recognised road centre (midway between this frame's road edges), off by default.
# It is not the removed "center"/"reference" pair: nothing is steered towards it and no reference path is drawn.
LAYERS = {"mask": "路面", "edges": "边界", "centerline": "中线识别", "corridor": "行驶走廊",
          "obstacles": "障碍物", "motion": "运动跟踪", "hud": "信息面板", "bev": "转向示意"}
DEFAULT_LAYERS = {"mask": True, "edges": True, "centerline": False, "corridor": True,
                  "obstacles": True, "motion": False, "hud": True, "bev": False}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def fmt(v, unit: str = "°", nd: int = 2) -> str:
    return "—" if v is None or not math.isfinite(v) else f"{v:+.{nd}f}{unit}"


def _polyline(img, pts, color, th):
    if pts is None:
        return
    valid = np.flatnonzero(np.isfinite(pts).all(1))
    for ids in np.split(valid,np.flatnonzero(np.diff(valid)>1)+1):
        if len(ids)<2:
            continue
        poly = pts[ids].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [poly], False, (35,35,35), th+2, cv2.LINE_AA)
        cv2.polylines(img, [poly], False, color, th, cv2.LINE_AA)


class Renderer:
    def __init__(self, cfg: dict, cam=None):
        self.tp = TextPainter(cfg["render"]["fonts"])
        self.alpha = float(cfg["render"]["mask_alpha"])
        self.cam = cam
        self._tint = None

    def draw(self, img: np.ndarray, r: FrameResult, layers: dict | None = None, total_ms: float | None = None) -> np.ndarray:
        L = {**DEFAULT_LAYERS, **(layers or {})}
        out = img.copy()
        H, W = out.shape[:2]
        g = r.road
        if L["mask"] and r.road_mask is not None:
            m = cv2.resize(r.road_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            if self._tint is None or self._tint.shape != out.shape:
                self._tint = np.empty_like(out)
                self._tint[:] = C_ROAD
            tint = cv2.addWeighted(out, 1 - self.alpha, self._tint, self.alpha, 0)
            cv2.copyTo(tint, m, out)
        corridor = r.displayed_corridor_px
        spatial_preview = r.displayed_corridor_source == "low_speed_curvature_preview"
        road_guidance = r.displayed_corridor_source in ("visible_road_guidance", "pavement_supported_motion_preview", "wiper_road_guidance", "motion_trend_guidance")
        if (L["corridor"] and corridor is not None and len(corridor) >= 4
                and np.isfinite(corridor).all()):
            ov = out.copy()
            corridor_color = (230, 190, 80) if spatial_preview else C_CORR
            if road_guidance and getattr(r.road_guidance, "pavement_unverified", False):
                corridor_color = (0, 170, 255)      # amber: band not confirmed on this frame's pavement
            cv2.fillPoly(ov, [corridor.astype(np.int32)], corridor_color)
            corridor_view = cv2.addWeighted(ov, 0.14, out, 0.86, 0)
            # Near-plane and image clipping can add or remove vertices;
            # the resulting polygon is no longer two equal-sized sides.
            outline = np.rint(corridor).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(corridor_view, [outline], True, (35, 35, 35), 3, cv2.LINE_AA)
            cv2.polylines(corridor_view, [outline], True, corridor_color, 1, cv2.LINE_AA)
            # Road guidance already carries current pavement support. Legacy
            # motion envelopes retain their separate geometry; detected
            # foreground objects remain unobscured for every source.
            visible = np.full((H, W), 255, np.uint8)
            for obstacle in r.obstacles:
                if all(math.isfinite(v) for v in obstacle.box):
                    x1, y1, x2, y2 = np.rint(obstacle.box).astype(int)
                    cv2.rectangle(visible, (x1, y1), (x2, y2), 0, -1)
            cv2.copyTo(corridor_view, visible, out)
            if road_guidance or spatial_preview:
                kind = ("雨刷短时道路推算" if r.displayed_corridor_source == "wiper_road_guidance" else
                        "路面约束运动预览" if r.displayed_corridor_source == "pavement_supported_motion_preview" else
                        "实测运动趋势指引" if r.displayed_corridor_source == "motion_trend_guidance" else "可见道路引导")
                label = (f"{kind} {r.road_guidance.distance_m:.1f} m · 非3秒位移"
                         if road_guidance else
                         f"低速曲率预览 {r.prediction.corridor_preview_distance_m:.1f} m"
                         f" · 非{r.prediction.horizon_s:g}秒位移")
                if road_guidance and r.road_guidance.partially_visible:
                    label += " · 部分可见"
                if road_guidance and getattr(r.road_guidance, "pavement_unverified", False):
                    label += " · 路面未确认"
                self.tp.panel(out, (8, H-38, min(W-8, 490), H-8),
                              [(16, H-35, label, 17, (80, 220, 255))], alpha=.65)
        if L["corridor"]:
            self._stop_position(out, r)
        if L["edges"]:
            if g.visible_edge_px is not None:_polyline(out,g.visible_edge_px,C_EDGE,2)
            elif g.rows_v is not None:self._edges(out,g)
        if L["centerline"]:
            self._centerline(out, g)
        if L["motion"] and r.motion.valid:
            self._motion(out,r)
        hidden = getattr(r, "wiper_mask", None)
        if hidden is not None:
            # Do not paint inferred pavement or predicted envelopes onto the
            # foreground blade as if its hidden scene had been observed.
            selected = cv2.resize((hidden > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            cv2.copyTo(img, selected, out)
        if L["bev"]:
            bev = self.draw_bev(r, (220, 250))
            bh, bw = bev.shape[:2]
            x0, y0 = W - bw - 8, 125
            out[y0:y0 + bh, x0:x0 + bw] = cv2.addWeighted(bev, 0.85, out[y0:y0 + bh, x0:x0 + bw], 0.15, 0)
        if L["hud"]:
            self._hud(out, r, total_ms)
        else:
            turn = r.vehicle_turn
            y = H - 64
            text = f"{turn_label(r)} {fmt(turn.angle_deg)}  {turn.direction_text}"
            self.tp.panel(out, (16, y, 660, y + 34), [(26, y + 4, text, 20, DIR_COLOR[turn.direction])], alpha=.75)
        self._banner(out, r)
        # 目标标签最后绘制，防止距离被信息面板或转向示意遮住。
        if L["obstacles"]:
            self._obstacles(out, r)
            self._signal(out, r)
            self._bypass(out, r)
        return out

    def _stop_position(self, out, r):
        """Where to stop for a red / yellow light: a band from the bonnet to the stop position and a bar across it."""
        signal = getattr(r, "signal", None)
        stop = getattr(signal, "stop", None) if signal is not None else None
        if stop is None or signal.state not in ("red", "yellow"):
            return
        H, W = out.shape[:2]
        color = LAMP_COLOR[signal.state]
        bar = None
        if stop.band_px is not None and len(stop.band_px) >= 4 and np.isfinite(stop.band_px).all():
            band = np.rint(stop.band_px).astype(np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [band], color)
            view = cv2.addWeighted(overlay, .22, out, .78, 0)
            visible = np.full((H, W), 255, np.uint8)
            for obstacle in r.obstacles:
                if all(math.isfinite(v) for v in obstacle.box):
                    x1, y1, x2, y2 = np.rint(obstacle.box).astype(int)
                    cv2.rectangle(visible, (x1, y1), (x2, y2), 0, -1)
            cv2.copyTo(view, visible, out)
            n = len(band)//2
            bar = (tuple(band[n-1]), tuple(band[n]))
        if stop.segment_px is not None and all(math.isfinite(v) for v in stop.segment_px):
            u1, v1, u2, v2 = (int(round(v)) for v in stop.segment_px)
            bar = ((u1, v1), (u2, v2))
        if bar is not None:
            cv2.line(out, bar[0], bar[1], (35, 35, 35), 7, cv2.LINE_AA)
            cv2.line(out, bar[0], bar[1], color, 4, cv2.LINE_AA)
            from ..planning.advisory import stop_place_text
            text = "停车位置：" + stop_place_text(stop)
            tw = self.tp.text_width(text, 18)+16
            x = int(np.clip((bar[0][0]+bar[1][0])/2-tw/2, 4, W-tw-4))
            y = int(np.clip(min(bar[0][1], bar[1][1])-34, 4, H-70))
            self.tp.panel(out, (x, y, x+tw, y+28), [(x+8, y+3, text, 18, WHITE)], alpha=.72)

    def _bypass(self, out, r):
        """Free road beside a standing object straight ahead: the band a vehicle needs, and its measured width."""
        space = getattr(r, "bypass", None)
        if space is None or not space.confirmed or r.advisory.state not in ("PASS", "WAIT", "SLOW"):
            return
        blocker = next((o for o in r.obstacles if o.track_id == space.track_id), None)
        hazard = blocker is not None and blocker.cls in ("rock", "debris", "object")
        if r.advisory.state == "SLOW" and not (hazard and blocker.clear_kind == "small"):
            return
        H, W = out.shape[:2]
        color = (0, 200, 255)
        if space.band_px is not None and np.isfinite(space.band_px).all():
            band = np.rint(np.clip(space.band_px, -4*W, 4*W)).astype(np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [band], color)
            view = cv2.addWeighted(overlay, .25, out, .75, 0)
            visible = np.full((H, W), 255, np.uint8)
            for obstacle in r.obstacles:
                if all(math.isfinite(v) for v in obstacle.box):
                    x1, y1, x2, y2 = np.rint(obstacle.box).astype(int)
                    cv2.rectangle(visible, (x1, y1), (x2, y2), 0, -1)
            cv2.copyTo(view, visible, out)
            cv2.polylines(out, [band], True, color, 2, cv2.LINE_AA)
        if blocker is None:
            return
        side = "左" if space.side == "left" else "右"
        # Under a red light the free lane is only a place to queue in, not a way out.
        text = f"{side}侧空闲约 {space.width_m:.1f} m" + ("，可绕行" if r.advisory.state == "PASS" else "")
        if hazard:
            text = f"{side}侧空闲约 {space.width_m:.1f} m，" + ("减速绕行" if blocker.clear_kind == "bypass" else "稍作避让")
        tw = self.tp.text_width(text, 18)+16
        x1, y1, x2, y2 = blocker.box
        x = int(np.clip(x1-tw-10 if space.side == "left" else x2+10, 4, W-tw-4))
        y = int(np.clip(y2-80, 4, H-70))
        self.tp.panel(out, (x, y, x+tw, y+28), [(x+8, y+3, text, 18, color)], alpha=.72)

    def _signal(self, out, r):
        signal = getattr(r, "signal", None)
        if signal is None or not signal.enabled:
            return
        from ..perception.traffic_light import COLOR_TEXT
        for lamp in signal.lamps:
            if lamp.color == "off" and not lamp.relevant:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in lamp.box)
            color = LAMP_COLOR.get(lamp.color, GRAY) if lamp.relevant else GRAY
            cv2.rectangle(out, (x1-2, y1-2), (x2+2, y2+2), (35, 35, 35), 3)
            cv2.rectangle(out, (x1-2, y1-2), (x2+2, y2+2), color, 2 if lamp.relevant else 1)
        if signal.state in ("red", "yellow", "green") or signal.note:
            relevant = [l for l in signal.lamps if l.relevant and l.color != "off"] or signal.lamps
            if not relevant:
                return
            W = out.shape[1]
            x1 = min(l.box[0] for l in relevant)
            y2 = max(l.box[3] for l in relevant)
            text = "信号灯：" + (signal.note or COLOR_TEXT[signal.state])
            tw = min(W-8, self.tp.text_width(text, 17)+16)
            x = int(np.clip(x1, 4, W-tw-4))
            y = int(y2+8)
            self.tp.panel(out, (x, y, x+tw, y+27), [(x+8, y+3, text, 17, LAMP_COLOR.get(signal.state, WHITE))], alpha=.75)

    def _motion(self,out,r):
        m = r.motion
        if m.points_px is not None and m.flow_px is not None:
            step = max(1,len(m.points_px)//24)
            for p,d in zip(m.points_px[::step],m.flow_px[::step]):
                a = tuple(np.rint(p).astype(int))
                b = tuple(np.rint(p-np.clip(d*3,-25,25)).astype(int))
                cv2.arrowedLine(out,b,a,(100,240,150),1,cv2.LINE_AA,tipLength=.3)

    def _centerline(self, out, g):
        """Recognised road centre line: solid when fitted to this frame, dashed while carried over from earlier frames."""
        if g.center_px is None or g.status not in ("ok", "low", "hold"):
            return
        pts = np.asarray(g.display_center_px if g.display_center_px is not None else g.center_px, float).reshape(-1, 2)
        H, W = out.shape[:2]
        seen = np.isfinite(pts).all(1)
        seen[seen] = ((pts[seen, 0] >= 0) & (pts[seen, 0] <= W-1) & (pts[seen, 1] >= 0) & (pts[seen, 1] <= H-1))
        if g.status != "hold":
            _polyline(out, np.where(seen[:, None], pts, np.nan), C_CENTER, 2)
            return
        ids = np.flatnonzero(seen)
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1)+1):
            if len(run) < 2:
                continue
            part = pts[run]
            along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(part, axis=0), axis=1))]
            for start in np.arange(0., along[-1], 28.):
                at = np.linspace(start, min(start+16., along[-1]), 5)
                _polyline(out, np.column_stack([np.interp(at, along, part[:, k]) for k in range(2)]), C_CENTER, 2)

    def _edges(self, out, g):
        used = g.row_w > 0
        for us, oks in ((g.left_u, g.left_ok), (g.right_u, g.right_ok)):
            idx = np.flatnonzero(used & np.isfinite(us))
            for a, b in zip(idx[:-1], idx[1:]):
                p, q = (int(us[a]), int(g.rows_v[a])), (int(us[b]), int(g.rows_v[b]))
                if oks[a] and oks[b]:
                    cv2.line(out, p, q, C_EDGE, 3, cv2.LINE_AA)
                else:                                   # 由路宽模型推算的边界画成点
                    cv2.circle(out, ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2), 2, C_EDGE, -1)

    def _obstacles(self, out, r):
        H, W = out.shape[:2]
        occupied = []
        boxes = [o.box for o in r.obstacles if all(math.isfinite(v) for v in o.box)]

        def overlap(a, b):
            return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

        for ob in r.obstacles:
            if not all(math.isfinite(v) for v in ob.box):
                continue
            x1, y1, x2, y2 = (int(v) for v in ob.box)
            col = (70, 70, 255) if ob.in_corridor else (0, 200, 255) if ob.zone in ("near", "truncated") else GRAY
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            lab = f"{CLS_TEXT.get(ob.cls, ob.cls)} #{ob.track_id if ob.track_id is not None else '-'}  {ob.score:.2f}"
            if ob.detection_source == "optical_flow":
                lab += "  遮挡跟踪"
            if math.isfinite(ob.ttc_s) and ob.ttc_s < 10:
                lab += f"  TTC {ob.ttc_s:.1f}s"
            distance = ob.distance_display_text
            width = min(W, max(self.tp.text_width(lab, 16), self.tp.text_width(distance, 21)) + 14)
            candidates = [(x1, y1 - 60), (x1, y2 + 4), (x2 + 6, y1 - 60), (x1 - width - 6, y1 - 60)]
            candidates += [(x1, y1 - 60 - n * 60) for n in range(1, len(occupied) + 2)]
            rects = [(max(0, min(x, W - width)), max(0, min(y, H - 56))) for x, y in candidates]

            def cost(pos):
                x, y = pos
                rect = (x, y, x + width, y + 56)
                label_overlap = sum(overlap(rect, (a - 3, b - 3, c + 3, d + 3)) for a, b, c, d in occupied)
                box_overlap = sum(overlap(rect, box) for box in boxes)
                return label_overlap * 10000 + box_overlap * 5 + abs(x - x1) + abs(y - (y1 - 60))

            lx, ly = min(rects, key=cost)
            occupied.append((lx, ly, lx + width, ly + 56))
            anchor = (max(0, min(W - 1, (x1 + x2) // 2)), max(0, min(H - 1, y2 if ly >= y2 else y1)))
            edge = (max(lx, min(lx + width, anchor[0])), max(ly, min(ly + 56, anchor[1])))
            cv2.line(out, anchor, edge, col, 1, cv2.LINE_AA)
            self.tp.panel(out, (lx, ly, lx + width, ly + 56),
                          [(lx + 7, ly + 2, lab, 16, col), (lx + 7, ly + 25, distance, 21, WHITE)], alpha=.78)

    def _hud(self, out, r: FrameResult, total_ms):
        turn, a = r.vehicle_turn, r.advisory
        x0, y0, pw, ph = 8, 68, 462, 152
        ms = f"{total_ms:.0f}" if total_ms is not None else f"{r.timing_ms.get('pipeline', 0):.0f}"
        if turn.source.startswith("steering_wheel_"):
            road_guidance = getattr(turn, "corridor_source", "") in ("visible_road_guidance", "wiper_road_guidance")
            supported_motion = getattr(turn, "corridor_source", "") == "pavement_supported_motion_preview"
            motion_trend = getattr(turn, "corridor_source", "") == "motion_trend_guidance"
            low_speed_road = (road_guidance and (turn.status == "low_speed_road_tracking"
                              or math.isfinite(turn.speed_mps) and turn.speed_mps <= 2.))
            status = (("雨刷短时道路推算" if turn.corridor_source == "wiper_road_guidance" else
                       "低速道路确认 · 平稳建议" if low_speed_road else
                       "可见道路引导建议" if road_guidance else
                       "路面约束运动预览" if supported_motion else
                       "实测运动趋势指引" if motion_trend else
                       "雨刷遮挡 · 短时预测" if (turn.source == "steering_wheel_corridor"
                       and r.prediction.source == "wiper_short_motion_prediction") else
                       "低速多帧确认 · 平稳建议" if turn.status == "low_speed_tracking" else
                       "雨刷遮挡/恢复 · 平稳跟踪" if turn.status == "occlusion_guarded" else
                       "走廊引导建议" if turn.source == "steering_wheel_corridor" else
                       "传感器观测" if turn.measurement_kind == "measured" else "车辆运动模型估计")
                      if turn.valid else turn.note)
        elif turn.source == "road_preview_heading":
            status = (("道路参考 · 低置信度" if turn.status == "low" or turn.confidence < .5 else "道路参考")
                      if turn.valid else "等待道路参考")
        else:
            status = "跟踪中" if turn.valid else turn.note
        items = [
            (x0 + 96, y0 + 6, turn.direction_text, 28, DIR_COLOR[turn.direction]),
            (x0 + 96, y0 + 44, f"{turn_label(r)} {fmt(turn.angle_deg)}", 20, WHITE),
            (x0 + 96, y0 + 78, status, 17, WHITE),
            (x0 + 10, y0 + 106, f"建议：{STATE_TEXT[a.state]}", 18, STATE_COLOR[a.state]),
            (x0 + 10, y0 + 130, f"帧 {r.frame_idx}  t={r.t_s:.2f}s  处理 {ms} ms  左正右负", 15, GRAY),
        ]
        self.tp.panel(out, (x0, y0, x0 + pw, y0 + ph), items)
        cx, cy, radius = x0 + 46, y0 + 48, 34
        cv2.circle(out, (cx, cy), radius, (90, 90, 90), 2, cv2.LINE_AA)
        if turn.valid:
            angle = math.radians(math.remainder(turn.angle_deg, 360.0))
            tip = (int(cx - radius * math.sin(angle)), int(cy - radius * math.cos(angle)))
            cv2.arrowedLine(out, (cx, cy + radius // 2), tip, DIR_COLOR[turn.direction], 5,
                            cv2.LINE_AA, tipLength=.35)

    def _banner(self, out, r: FrameResult):
        turn = r.vehicle_turn
        if turn.valid and turn.confidence >= .5:
            return
        txt = (("道路转向参考置信度较低" if turn.source == "road_preview_heading" else "转向跟踪置信度较低")
               if turn.valid else f"转向角度暂不可用：{turn.note}")
        txt = straight_motion_warning(turn) or motion_evidence_warning(r) or txt
        if turn.valid and turn.confidence_reason:
            txt = f"单侧路缘建议置信度较低：{turn.confidence_reason}"
        if not turn.valid and r.advisory.state == "WAIT":
            txt = "停车等待中，暂不提供方向盘建议"      # standing still on purpose is not a fault
        elif not turn.valid and r.advisory.state == "PASS":
            txt = "障碍物旁有路：减速绕行" if "绕行起步" not in r.advisory.reason else "前车未动，旁侧有路：可绕行起步"
        tw = self.tp.text_width(txt, 22) + 24
        x0 = min(480, max(8, out.shape[1] - tw - 8))
        self.tp.panel(out, (x0, 70, x0 + tw, 106), [(x0 + 12, 74, txt, 22, (0, 200, 255))], alpha=.7)

    def draw_bev(self, r: FrameResult, size=(220, 250)) -> np.ndarray:
        """Render the same angle and definition as the main panel and CSV."""
        bw, bh = size
        img = np.full((bh, bw, 3), 32, np.uint8)
        turn = r.vehicle_turn
        cx, cy = bw // 2, bh // 2
        radius = max(20, min(bw, bh) // 3)
        cv2.circle(img, (cx, cy), radius, (65, 65, 65), 1, cv2.LINE_AA)
        cv2.arrowedLine(img, (cx, cy), (cx, cy - radius), (90, 90, 90), 2, cv2.LINE_AA, tipLength=.2)
        if turn.valid:
            angle = math.radians(math.remainder(turn.angle_deg, 360.0))
            arc = np.linspace(0., angle, 60)
            pts = np.c_[cx - radius*np.sin(arc), cy - radius*np.cos(arc)]
            _polyline(img, pts, DIR_COLOR[turn.direction], 2)
            tip = tuple(np.rint(pts[-1]).astype(int))
            cv2.arrowedLine(img, (cx, cy), tip, DIR_COLOR[turn.direction], 4, cv2.LINE_AA, tipLength=.25)
        meaning = ("传感器观测，左正右负" if turn.source == "steering_wheel_sensor" else
                   "雨刷短时道路推算，左正右负" if getattr(turn, "corridor_source", "") == "wiper_road_guidance" else
                   "道路引导建议，左正右负" if getattr(turn, "corridor_source", "") == "visible_road_guidance" else
                   "走廊转角建议，左正右负" if turn.source == "steering_wheel_corridor" else
                   "模型估计，左正右负" if turn.source == "steering_wheel_kinematic" else
                   "道路参考，非前轮角" if turn.source == "road_preview_heading" else "左正右负，直行归零")
        self.tp.panel(img, (0, 0, bw, 26), [(6, 3, turn_label(r), 16, WHITE)], alpha=0.)
        self.tp.panel(img, (0, bh-52, bw, bh), [(6, bh-49, f"{fmt(turn.angle_deg)}  {turn.direction_text}", 17, WHITE),
                      (6, bh-25, meaning, 13, GRAY)], alpha=0.)
        return img
