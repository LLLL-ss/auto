"""右侧信息栏：统一车辆转向角度、跟踪质量与障碍物提示。"""
from __future__ import annotations

import math

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QVBoxLayout,
                             QWidget)

from ..planning.advisory import CLS_TEXT, STATE_TEXT
from ..planning.corridor_display import display_group, group_text
from ..planning.turn_wording import GRADE_HINT
from ..types import DISTANCE_ORIGIN_TEXT, DISTANCE_SOURCE_TEXT, turn_label, straight_motion_warning, motion_evidence_warning
from . import theme
from .widgets import DirectionDial, VideoView

DIR_QCOLOR = {"left": QColor(0, 200, 255), "right": QColor(0, 200, 255), "straight": QColor(80, 220, 80),
              "unknown": QColor(150, 150, 150)}
STATE_CSS = {"CRUISE": theme.OK, "SLOW": theme.CAUTION, "STOP": theme.DANGER,
             "LOST": theme.DANGER, "WAIT": theme.DANGER, "PASS": theme.CAUTION}
SECTIONS = (("转向", ("turn", "status")), ("行驶走廊", ("path", "displacement")),
            ("行驶建议", ("advice", "reason", "signal", "stop")),
            ("周边目标", ("obst", "distances", "range_scale")), ("运行", ("timing",)))


def _card(name: str = "card") -> QFrame:
    frame = QFrame()
    frame.setObjectName(name)
    frame.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
    return frame


def turn_color(turn) -> QColor:
    """Colour of the turn wording: by grade when graded (v0.33.0), else by direction."""
    grade = getattr(turn, "grade", "")
    if grade and turn.valid and grade in theme.GRADE_COLOR:
        return QColor(theme.GRADE_COLOR[grade])
    return DIR_QCOLOR[turn.direction]
SIGNAL_CSS = {"red": theme.DANGER, "yellow": theme.CAUTION, "green": theme.OK, "none": theme.MUTED}


def fmt(v, unit="°", nd=2):
    return "—" if v is None or not math.isfinite(v) else f"{v:+.{nd}f}{unit}"


class InfoPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("informationPanel")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.setStyleSheet(theme.PANEL_QSS)
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(10)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("padding:6px; font-size:14px; font-weight:bold;")
        self.banner.setVisible(False)
        v.addWidget(self.banner)
        # Hero card: dial, graded turn wording and a one-line explanation.
        hero = _card()
        top = QHBoxLayout(hero)
        top.setContentsMargins(12, 10, 12, 10)
        self.dial = DirectionDial()
        top.addWidget(self.dial)
        words = QVBoxLayout()
        words.setSpacing(2)
        self.dir_label = QLabel("—")
        self.dir_label.setObjectName("dirLabel")
        self.dir_label.setFont(QFont(theme.FONT, 24, QFont.Bold))
        words.addStretch(1)
        words.addWidget(self.dir_label)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("hint")
        self.hint_label.setWordWrap(True)
        words.addWidget(self.hint_label)
        words.addStretch(1)
        top.addLayout(words, 1)
        v.addWidget(hero)
        # Driving tip card: what to do now, coloured by urgency.
        self.tip_card = _card("tipCard")
        tip_row = QHBoxLayout(self.tip_card)
        tip_row.setContentsMargins(8, 8, 12, 8)
        tip_row.setSpacing(10)
        self.tip_strip = QFrame()
        self.tip_strip.setFixedWidth(5)
        self.tip_strip.setStyleSheet(f"background:{theme.OK}; border:0; border-radius:2px;")
        tip_row.addWidget(self.tip_strip)
        tip = QVBoxLayout()
        tip.setSpacing(2)
        tip_row.addLayout(tip, 1)
        self.tip_label = QLabel("—")
        self.tip_label.setObjectName("tipHeadline")
        self.tip_label.setWordWrap(True)
        self.tip_detail = QLabel("")
        self.tip_detail.setObjectName("tipDetail")
        self.tip_detail.setWordWrap(True)
        tip.addWidget(self.tip_label)
        tip.addWidget(self.tip_detail)
        v.addWidget(self.tip_card)
        self.vals = {}
        self.labels = {}
        names = {"turn": "方向盘转角估计", "status": "转向依据", "path": "走廊预测", "displacement": "未来位移",
                 "advice": "行为建议", "reason": "原因", "signal": "信号灯", "stop": "停车位置",
                 "obst": "障碍物", "distances": "目标距离", "range_scale": "参考比例", "timing": "处理耗时"}
        for title, keys in SECTIONS:
            card = _card()
            box = QVBoxLayout(card)
            box.setContentsMargins(12, 8, 12, 10)
            box.setSpacing(6)
            heading = QLabel(title)
            heading.setObjectName("sectionTitle")
            box.addWidget(heading)
            g = QGridLayout()
            g.setColumnStretch(1, 1)
            g.setHorizontalSpacing(10)
            g.setVerticalSpacing(6)
            for i, k in enumerate(keys):
                self.labels[k] = QLabel(names[k])
                self.labels[k].setObjectName("fieldLabel")
                self.labels[k].setWordWrap(True)
                self.labels[k].setFixedWidth(78)      # same value column in every card
                g.addWidget(self.labels[k], i, 0, Qt.AlignTop)
                lab = QLabel("—")
                lab.setWordWrap(True)
                lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
                lab.setMinimumHeight(lab.fontMetrics().height() + 4)
                g.addWidget(lab, i, 1)
                self.vals[k] = lab
            if title == "转向":
                self.labels["confidence"] = QLabel("置信度")
                self.labels["confidence"].setObjectName("fieldLabel")
                self.labels["confidence"].setFixedWidth(78)
                g.addWidget(self.labels["confidence"], len(keys), 0)
                self.conf = QProgressBar()
                self.conf.setRange(0, 100)
                self.conf.setFormat("%v%")
                self.conf.setMaximumHeight(16)
                g.addWidget(self.conf, len(keys), 1)
            box.addLayout(g)
            v.addWidget(card)
        self.vals["turn"].setObjectName("turnValue")
        self.vals["turn"].setFont(QFont(theme.FONT, 22, QFont.Bold))
        self.dial.setToolTip("方向盘建议转角；左正右负。道路引导建议不是实测角，导入转角日志后显示传感器观测。")
        self.vals["turn"].setToolTip(self.dial.toolTip())
        self.conf.setToolTip("方向盘建议转角的置信度：近1秒各帧证据分的中位数，低于50%时顶部显示提示。\n"
                             "每帧证据分取两项中较高者：道路目标观测得怎样；显示角与车辆当前实测转向是否一致。\n"
                             "启发式分级，不是概率，也不是经真值验证的精度。")
        self.labels["confidence"].setToolTip(self.conf.toolTip())
        self.bev = VideoView()
        self.bev.setMinimumSize(100, 100)
        self.bev.setFixedHeight(230)
        self.bev.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.bev.setText("车辆转向示意")
        v.addWidget(self.bev)
        self.calib = QLabel("")
        self.calib.setWordWrap(True)
        self.calib.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.calib.setStyleSheet(f"color:{theme.MUTED}; font-size:12px;")
        v.addWidget(self.calib)
        v.addStretch(1)

    def reset_for_loading(self) -> None:
        self.banner.hide()
        self.dial.set(math.nan, DIR_QCOLOR["unknown"])
        self.dir_label.setText("—")
        self.dir_label.setStyleSheet(f"color:{theme.MUTED};")
        self.hint_label.setText("")
        self.tip_label.setText("—")
        self.tip_label.setStyleSheet(f"color:{theme.MUTED};")
        self.tip_detail.setText("")
        self.tip_detail.setVisible(False)
        for label in self.vals.values():
            label.setText("—")
            label.setToolTip("")
        self.vals["status"].setText("正在加载视频")
        self.conf.setValue(0)
        self.calib.clear()
        self.bev._img = None
        self.bev.clear()
        self.bev.setText("等待视频加载")

    def set_info(self, info: dict) -> None:
        displayed = info.get("displayed_turn") or {}
        steering = displayed.get("effective_parameters") or displayed.get("config") or {}
        wheelbase = steering.get("wheelbase_m")
        ratio = steering.get("steering_ratio")
        parameters = (f"轴距{float(wheelbase):g}米、转向比{float(ratio):g}:1"
                      if wheelbase is not None and ratio is not None
                      and math.isfinite(float(wheelbase)) and math.isfinite(float(ratio))
                      else "未提供完整车辆参数")
        parameter_kind = "参考参数，未经本车实测" if steering.get("parameters_estimated", True) else "用户提供参数"
        mode = displayed.get("selected_mode", "corridor")
        primary_note = ("主读数为方向盘传感器观测，缺样不回退建议。" if mode == "sensor" else
                        "主读数为方向盘运动学估计，使用兼容模式。" if mode == "kinematic" else
                        "主读数为方向盘建议转角；无转角日志时，根据当前可见道路引导计算。")
        txt = (f"{primary_note}左正右负。<br>"
               f"{parameters}；{parameter_kind}，可在设置中修改。两位小数仅为显示分辨率。<br>"
               "行驶走廊表示当前可见道路引导；未来位移单独按车速和运动趋势预测。")
        refine = f"；困难帧复核：{info['refiner']}" if info.get("refiner") else ""
        ranging = info.get("obstacle_distance") or {}
        scale = float(ranging.get("reference_scale", 1.))
        self.vals["range_scale"].setText(f"{scale:.2%}（人工校正）" if scale != 1. else "100%（原始估算）")
        distance_info = ""
        if ranging:
            origin = ranging.get("origin_text", "相机地面投影点")
            mode = ranging.get("source_text", "无法测距") if ranging.get("available") else "距离未知"
            if info.get("metric_depth", {}).get("available"):
                mode += " + Metric3D 深度融合"
            distance_info = f"<br>距离：{mode}；起点为{origin}，显示水平直线距离。“约”为未经实测验证的估计值。"
            if scale != 1.:
                distance_info += f"当前按人工比例{scale:.2%}调整；设置 → 参考距离比例可修改，原始估算保留在CSV中。"
        self.calib.setText(f"{txt}{distance_info}<br>分割：{info['segmenter']}{refine}；设备：{info['device']}；车型档案：{info['profile']}")

    def update_result(self, d: dict) -> None:
        r = d["result"]
        a, turn = r.advisory, r.vehicle_turn
        color = turn_color(turn)
        self.dial.set(turn.angle_deg, color)
        self.dir_label.setText(turn.direction_text)
        self.dir_label.setStyleSheet(f"color:{color.name()};")
        grade = getattr(turn, "grade", "") if turn.valid else ""
        carla = turn.source == 'carla_front_wheel'
        self.hint_label.setText(turn.note if carla else GRADE_HINT.get(grade, ""))
        if turn.status == "side_opening":
            self.hint_label.setText("转弯路径未确认，请人工接管")
        self.conf.setVisible(not carla)
        self.labels['confidence'].setVisible(not carla)
        headline = getattr(a, "tip", "") or STATE_TEXT[a.state]
        level = getattr(a, "tip_level", "") or ("ok" if a.state == "CRUISE" else
                                                 "caution" if a.state in ("SLOW", "PASS") else "stop")
        edge = theme.LEVEL_COLOR.get(level, theme.OK)
        self.tip_label.setText(headline)
        self.tip_label.setStyleSheet(f"color:{edge};")
        self.tip_detail.setText(getattr(a, "tip_detail", ""))
        self.tip_detail.setVisible(bool(getattr(a, "tip_detail", "")))
        self.tip_strip.setStyleSheet(f"background:{edge}; border:0; border-radius:2px;")
        self.tip_card.setToolTip(a.reason)
        self.labels["turn"].setText(turn_label(r))
        self.vals["turn"].setText(fmt(turn.angle_deg))
        coverage = min(r.motion.local_turn_window_s, r.motion.local_turn_horizon_s)
        road_reference = turn.source == "road_preview_heading"
        steering_wheel = turn.source in ("steering_wheel_kinematic", "steering_wheel_sensor", "steering_wheel_corridor")
        road_guidance_turn = (turn.source == "steering_wheel_corridor"
                              and getattr(turn, "corridor_source", "") in ("painted_lane", "visible_road_guidance", "pavement_supported_motion_preview", "wiper_road_guidance", "motion_trend_guidance"))
        shown_turn_group = getattr(r, "shown_turn_corridor_group", display_group(getattr(turn, "corridor_source", "")))
        pavement_group = shown_turn_group == "pavement"
        motion_trend = shown_turn_group == "motion"
        low = turn.status == "low" or turn.confidence < .5 or (steering_wheel and turn.status == "filtered")
        if carla:
            status = turn.note
            self.vals['turn'].setToolTip('CARLA 实测前轮转角，左正右负。航向与横偏相对于车道中心线。')
        elif steering_wheel:
            sensor_source = turn.source == "steering_wheel_sensor"
            corridor_source = turn.source == "steering_wheel_corridor"
            tooltip = ("根据本帧可见道路引导的预瞄点和曲率计算方向盘建议转角；车辆参数与原点偏移未标定。"
                       "建议不是方向盘实测或车辆执行指令。" if road_guidance_turn else
                       "根据同帧预测走廊的预瞄点和曲率计算方向盘建议转角；车辆参数与原点偏移未标定。"
                       "建议不是方向盘实测或车辆执行指令。" if corridor_source else
                       "方向盘传感器通道；按视频时间读取当前或此前有效转角日志，缺样不回退模型。" if sensor_source else
                       "根据当前偏航角速度、观测车速、轴距和转向比估计方向盘转角；"
                       "模型假设低侧滑，参考参数未经本车实测。")
            tooltip += f"{turn.note}；两位小数仅为显示分辨率。"
            road_bridge = getattr(turn, "corridor_source", "") == "wiper_road_guidance"
            bridged = road_bridge or (corridor_source and not road_guidance_turn
                       and getattr(r.prediction, "source", "") == "wiper_short_motion_prediction")
            if bridged:
                tooltip += ("雨刷遮挡期间用当前有效地面运动输运近期道路，非当帧完整道路观测。" if road_bridge else
                            "雨刷遮挡期间沿近期运动模型短时预测，非当帧光流观测。")
            if math.isfinite(getattr(turn, "uncertainty_deg", math.nan)):
                tooltip += f"参考噪声σ≈{turn.uncertainty_deg:.2f}°，不是经真值验证的精度。"
            self.vals["turn"].setToolTip(tooltip)
            if turn.valid:
                if sensor_source:
                    status = "传感器观测"
                else:
                    parameter_kind = "家用车参考参数" if "家用车参考参数" in turn.note else "车辆参数"
                    status = f"{'实测运动趋势指引' if motion_trend else '路面确认走廊' if pavement_group else '道路引导建议' if road_guidance_turn else '走廊引导建议' if corridor_source else '运动估计'} · {parameter_kind}"
                    if road_guidance_turn and r.road_guidance is not None and r.road_guidance.observation_age_s > 0.:
                        status += f" · 沿用{r.road_guidance.observation_age_s:.2f}秒前走廊"
                    if turn.confidence_reason:
                        status += " · 单侧路缘推算"
                    if bridged:
                        status += " · 遮挡短时预测"
                if road_guidance_turn and (turn.status == "low_speed_road_tracking"
                                           or math.isfinite(turn.speed_mps) and turn.speed_mps <= 2.):
                    status += " · 低速道路确认"
                elif turn.status == "low_speed_tracking":
                    status += " · 低速多帧确认"
                elif turn.status == "filtered":
                    status += " · 突变待确认"
                elif turn.status == "occlusion_guarded":
                    status += " · 雨刷恢复保护"
                elif turn.status == "stabilized":
                    status += " · 平滑约束中"
                elif turn.status == "returning":
                    status += " · 回正中"
                elif turn.status == "straight_zero":
                    status += " · 直行零位"
                elif low:
                    status += " · 低置信度"
                if (not sensor_source and math.isfinite(turn.wheelbase_m)
                        and math.isfinite(turn.steering_ratio)):
                    status += f"<br>轴距 {turn.wheelbase_m:g} m · 转向比 {turn.steering_ratio:g}:1"
            else:
                status = ("等待方向盘传感器观测" if sensor_source else
                          "走廊转角建议暂不可用" if corridor_source else "方向盘角暂不可用")
                if turn.note:
                    status += f" · {turn.note}"
        elif road_reference:
            self.vals["turn"].setToolTip(
                f"前方可见路径目标切线相对当前车头的夹角；{turn.note}。"
                "道路参考值；两位小数是显示分辨率，不是方向盘或前轮转角。")
            status = ("道路参考 · 低置信度" if low else "道路参考") if turn.valid else "等待道路参考"
            if not turn.valid and turn.note:
                status += f" · {turn.note}"
        else:
            self.vals["turn"].setToolTip(
                f"最近{r.motion.local_turn_horizon_s:g}秒内连续画面测得的车头偏转；"
                f"当前有效窗口{coverage:.2f}秒，窗口未满时仅显示已观测部分；"
                "两位小数为显示分辨率，不是方向盘或前轮转角。")
            status = "跟踪中" if turn.valid else turn.note
            if turn.valid and coverage + 1e-6 < r.motion.local_turn_horizon_s:
                status += f" · 窗口 {coverage:.2f}/{r.motion.local_turn_horizon_s:g}秒"
        self.dial.setToolTip(self.vals["turn"].toolTip())
        self.vals["status"].setToolTip(self.vals["turn"].toolTip())
        color = "#50dc50" if turn.valid and not low else "#ffc800"
        self.vals["status"].setText(f"<span style='color:{color}'>{status}</span>")
        prediction = getattr(r, "prediction", None)
        prediction_valid = bool(prediction is not None and prediction.valid)
        guidance = getattr(r, "road_guidance", None)
        guidance_enabled = guidance is not None and guidance.enabled
        guidance_valid = bool(guidance_enabled and guidance.valid)
        self.labels["path"].setText("行驶走廊" if guidance_enabled else "走廊预测")
        if prediction_valid:
            path_text = f"未来 {prediction.horizon_s:.2f} 秒"
            if r.displayed_corridor_source == "low_speed_curvature_preview":
                path_text += f"<br>另显示低速曲率预览 {prediction.corridor_preview_distance_m:.1f} m"
                path_text += f"<br>预览带非{prediction.horizon_s:g}秒位移"
            path_color = "#50dc50" if prediction.confidence >= .5 else "#ffc800"
            lateral = prediction.displacement_left_m
            side = "左向" if lateral >= 0 else "右向"
            self.vals["displacement"].setText(
                f"前向约 {prediction.displacement_forward_m:.2f} m\n{side}约 {abs(lateral):.2f} m")
            self.vals["displacement"].setToolTip(
                f"以当前车头方向为基准，预测{prediction.horizon_s:.2f}秒后的位移；"
                f"参考速度{prediction.speed_mps * 3.6:.2f} km/h，"
                f"预测航向变化{prediction.heading_change_deg:+.2f}°。{prediction.reason}")
        else:
            path_text, path_color = "暂不可用", "#ffc800"
            self.vals["displacement"].setText("—")
            self.vals["displacement"].setToolTip("")
        prediction_reason = prediction.reason if prediction is not None else "等待连续运动与速度观测"
        if prediction_valid and r.displayed_corridor_source == "low_speed_curvature_preview":
            prediction_reason += f"；{prediction.corridor_preview_reason}"
        if guidance_enabled and guidance.source == 'carla_route':
            self.labels['path'].setText('导航路线')
            path_text = (f'CARLA 地图路线<br>预览 {guidance.distance_m:.1f} m'
                         if guidance_valid else 'CARLA 地图路线暂不可用')
            path_color = theme.OK if guidance_valid else theme.CAUTION
            path_tooltip = ('CARLA 地图路线投影到本帧相机画面。预览长度沿路线计算，未来位移单独显示。'
                            if guidance_valid else guidance.reason)
        elif guidance_enabled:
            kind = group_text(getattr(guidance, "shown_group", display_group(guidance.source))) or "道路引导"
            path_text = (f"{kind} {guidance.distance_m:.1f} m<br>空间预览 · 非3秒位移"
                         if guidance_valid else "道路引导暂不可用")
            if guidance_valid and getattr(guidance, "vehicle_anchored", False):
                path_text += "<br>底部固定于车头中线"
            if guidance_valid and getattr(guidance, "shown_unverified", getattr(guidance, "pavement_unverified", False)):
                path_text += ("<br>短时保持上一走廊 · 路面未确认" if guidance.observation_age_s > 0.
                              else "<br>按实测运动趋势 · 路面未确认")
            if guidance_valid and guidance.partially_visible:
                path_text += "<br>侧缘出画 · 部分可见"
            if guidance_valid and guidance.near_connected:
                path_text += "<br>当前路面复核的路口近段连接"
            path_color = "#50dc50" if guidance_valid and guidance.confidence >= .5 else "#ffc800"
            path_tooltip = (f"{guidance.reason}；当前道路观测置信度 {guidance.confidence:.0%}；"
                            "仅表示本帧可见道路范围，未来位移在下方单独显示。")
            if guidance.source == "wiper_road_guidance":
                path_tooltip = (f"{guidance.reason}；道路观测年龄 {guidance.observation_age_s:.3f} 秒；"
                                "遮挡内为有限时效的运动补偿推算，未来位移单独显示。")
        else:
            path_tooltip = (f"{prediction_reason}；当前运动观测置信度 {prediction.confidence:.0%}，不是未来位移预测准确率"
                            if prediction_valid else prediction_reason)
        self.vals["path"].setText(f"<span style='color:{path_color}'>{path_text}</span>")
        self.vals["path"].setToolTip(path_tooltip)
        self.labels['advice'].setText('视觉建议' if carla else '行为建议')
        self.vals["advice"].setText(f"<span style='color:{STATE_CSS[a.state]}'>{STATE_TEXT[a.state]}</span>")
        # Source and vehicle parameters are already visible under the angle.
        # Keep the long model/evidence explanation in tooltips.
        primary_reason = guidance.reason if guidance_enabled else prediction_reason
        detailed_reason = f"{turn.note}；{primary_reason}"
        if guidance_enabled:
            detailed_reason += f"；位移预测：{prediction_reason}"
        reason = (primary_reason if turn.valid else turn.note) if steering_wheel else detailed_reason
        if steering_wheel and turn.status == "filtered":
            reason = "方向盘角突变，等待连续观测确认"
        if a.state in ("STOP", "SLOW", "LOST", "WAIT", "PASS") and a.reason:
            # The advice comes first: while waiting or stopping it is what the driver needs to read.
            reason = f"{a.reason}；{reason}" if a.state in ("STOP", "WAIT", "PASS") else f"{reason}；{a.reason}"
            detailed_reason += f"；{a.reason}"
        if getattr(a, "crosswalk", False) and "斑马线" not in reason:
            reason += "；前方斑马线，注意行人"
            detailed_reason += "；前方斑马线，注意行人"
        self.vals["reason"].setText(reason)
        self.vals["reason"].setToolTip(detailed_reason)
        signal = getattr(r, "signal", None)
        if signal is None or not signal.enabled:
            self.vals["signal"].setText("未启用")
            self.vals["stop"].setText("—")
        else:
            from ..perception.traffic_light import COLOR_TEXT, SHAPE_TEXT
            from ..planning.advisory import stop_place_text
            text = signal.note or ("未检测到" if not signal.lamps else "未判定")
            self.vals["signal"].setText(f"<span style='color:{SIGNAL_CSS.get(signal.state, '#999')}'>{text}</span>")
            lamps = [f"{COLOR_TEXT[l.color]} {SHAPE_TEXT[l.shape]}  检测 {l.score:.2f}"
                     f"{'' if l.relevant else '（不在本车前方范围，未参与判断）'}" for l in signal.lamps]
            tip = "按直行判断，多帧确认；灯箱位置来自通用检测器，灯色和灯形由框内发光区域判定。"
            if math.isfinite(signal.light_distance_m):
                tip += f"\n信号灯约 {signal.light_distance_m:.0f} m（按圆灯直径 0.3 m 估算，未实测）。"
            self.vals["signal"].setToolTip(tip + ("\n" + "\n".join(lamps) if lamps else ""))
            if signal.state in ("red", "yellow") and signal.stop is not None:
                self.vals["stop"].setText(stop_place_text(signal.stop))
                from ..planning.visual_stop import VisualStop
                self.vals["stop"].setToolTip(signal.stop.note if isinstance(signal.stop, VisualStop) else
                                             f"{signal.stop.note}。距离由地面投影估算，起点与目标距离相同，未经实测验证。")
            else:
                self.vals["stop"].setText("—")
                self.vals["stop"].setToolTip("")
        n_in = sum(o.in_corridor for o in r.obstacles)
        self.vals["obst"].setText(f"{len(r.obstacles)} 个，走廊内 {n_in} 个")
        # A cropped near vehicle must stay visible even with many numeric
        # targets; an unknown distance is not an infinite safe separation.
        ordered = sorted(r.obstacles, key=lambda o: (
            0 if o.distance_status in ("near", "partial") else 1 if o.distance_valid else 2,
            o.distance_m if o.distance_valid else math.inf))
        lines, details = [], []
        for ob in ordered:
            name = f"{CLS_TEXT.get(ob.cls, ob.cls)} #{ob.track_id if ob.track_id is not None else '-'}"
            line = f"{name}  {ob.distance_display_text}"
            lines.append(line)
            hints = [h for h in (ob.distance_caveat, "遮挡跟踪" if ob.detection_source == "optical_flow" else "") if h]
            detail_line = " · ".join([line, *hints])
            details.append(f"{detail_line}\n{DISTANCE_SOURCE_TEXT.get(ob.distance_source, ob.distance_source)}；"
                           f"起点：{DISTANCE_ORIGIN_TEXT.get(ob.distance_origin, ob.distance_origin)}；"
                           f"{'走廊内' if ob.in_corridor else '走廊外'}；{ob.distance_note}")
            if ob.distance_valid and math.isfinite(ob.distance_observation_m):
                details[-1] += f"\n本帧滤波前参考（含当前人工比例）：{ob.distance_observation_m * ob.distance_scale:.1f} m"
            if math.isfinite(ob.distance_std_m):
                details[-1] += (f"\n参考不确定度 σ≈{ob.distance_std_m:.1f} m；"
                                f"启发式可靠度 {ob.distance_confidence:.0%}（未经真值校准）")
            if ob.classification_note:
                details[-1] += "\n" + ob.classification_note
        shown = lines[:4]
        if len(lines) > 4:
            shown.append(f"另有 {len(lines) - 4} 个，鼠标悬停查看全部")
        self.vals["distances"].setText("\n".join(shown) if shown else "未检测到目标")
        self.vals["distances"].setToolTip("\n\n".join(details))
        if "total_ms" in d and d.get("live"):
            # 实时画面没有“倍速”：给出分析帧率与相机帧率，以及画面延迟
            latency = d.get("live_latency_ms", float("nan"))
            if 'live_queue_ms' in d and 'live_analysis_ms' in d:
                # Camera wait and asynchronous drawing are separate from analysis.
                duration = f"分析 {d['live_analysis_ms']:.0f} ms · 界面排队 {d['live_queue_ms']:.0f} ms"
            else:
                duration = f"{d['total_ms']:.0f} ms/帧（含绘制）"
            self.vals["timing"].setText(f"{duration}\n"
                                      f"分析 {d['fps']:.1f} 帧/秒 · 相机 {d.get('live_capture_fps', 0.):.0f} 帧/秒"
                                      + (f" · 延迟 {latency:.0f} ms" if latency == latency else ""))
        elif "total_ms" in d:
            self.vals["timing"].setText(f"{d['total_ms']:.0f} ms/帧（含绘制）\n"
                                      f"{d['fps']:.1f} 帧/秒 · 实际 {d['playback_ratio']:.2f}×")
        else:
            self.vals["timing"].setText(f"{d['proc_ms']:.0f} ms/帧，显示 {d['fps']:.1f} 帧/秒")
        self.conf.setValue(int(round(100 * turn.confidence)))
        if turn.valid and not low:
            self.banner.setText("")
            self.banner.setVisible(False)
            self.banner.setStyleSheet("padding:6px;")
        else:
            col = theme.CAUTION
            self.banner.setText(("方向盘角突变待确认" if steering_wheel and turn.status == "filtered" else
                                 "方向盘转角观测置信度较低" if steering_wheel and turn.source == "steering_wheel_sensor" else
                                 (straight_motion_warning(turn) or motion_evidence_warning(r) or "走廊转角建议置信度较低" + (f"：{turn.confidence_reason}" if turn.confidence_reason else ""))
                                 if steering_wheel and turn.source == "steering_wheel_corridor" else
                                 "方向盘转角估计置信度较低" if steering_wheel else
                                 "道路转向参考置信度较低" if road_reference else "转向跟踪置信度较低")
                                if turn.valid else f"{turn_label(r)}暂不可用：{turn.note}")
            if carla:
                self.banner.setText(turn.note)
            elif not turn.valid and a.state == "WAIT":
                col = theme.DANGER
                self.banner.setText(f"停车等待：{a.reason}")
            elif not turn.valid and a.state == "PASS":
                self.banner.setText(f"可绕行：{a.reason}")
            self.banner.setVisible(True)
            self.banner.setStyleSheet(
                f"padding:6px; font-size:14px; font-weight:bold; color:#ffffff; background:{col};")
        self.bev.set_image(d["bev"])
