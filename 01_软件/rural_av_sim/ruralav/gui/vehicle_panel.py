"""车辆接入窗口：链路设置、连接、自动输出开关、急停、已发指令状态与记录。

窗口本身不做网络收发：指令由 VehicleLink 的后台线程发送，这里定时读取快照刷新显示。
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

from PyQt5.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QKeySequence
from PyQt5.QtWidgets import (QAction, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                             QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                             QMessageBox, QPlainTextEdit, QPushButton,
                             QScrollArea, QSizePolicy,
                             QShortcut, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..config import carla_live_vehicle, load_vehicle_history, record_vehicle_endpoint, resolve_path, save_vehicle_history
from ..types import FrameResult, VehicleTurn
from ..vehicle import protocol
from ..vehicle.carla_status import MAX_LANE_STATUS_AGE_S, MAX_REPLY_AGE_S, CarlaStatus, parse_carla_status
from ..vehicle.link import VehicleLink
from ..vehicle.server_update import ServerUpdater
from ..vehicle.transport import KIND_TEXT, ServerControlApi, describe_link
from . import theme

GEAR_TEXT = {"?": "未知", "N": "空挡", "D": "前进挡", "R": "倒挡"}
MOTION_TEXT = {"unknown": "未知", "stopped": "停止驱动", "braked": "刹车", "rolling": "行驶", "estop": "刹车"}
BLOCK_TEXT = {"red": "红灯", "yellow": "黄灯", "obstacle": "障碍物", "offroad": "偏离可行驶区域",
              "collision": "碰撞锁止", "nav": "导航中断"}


class FileTransferSignals(QObject):
    progress = pyqtSignal(int)
    finished = pyqtSignal(bool, str)
    listed = pyqtSignal(list)


class FileTransferJob(QRunnable):
    def __init__(self, api, path=None, *, download=None):
        super().__init__()
        self.api, self.path, self.download = api, path, download
        self.signals = FileTransferSignals()
        self.percent = -1

    def report_progress(self, sent, total):
        percent = sent * 100 // total
        if self.percent != percent:
            self.percent = percent
            self.signals.progress.emit(percent)

    def run(self):
        try:
            if self.download:
                path = self.api.download_server_file(self.download["name"], resolve_path("../../测试&运行缓存/运行数据/server_received"),
                                                     self.report_progress, source=self.download["source"])
            elif self.path:
                path = self.api.upload_path(self.path, progress=self.report_progress)["path"]
            else:
                self.signals.listed.emit(self.api.list_server_files())
                return
        except Exception as exc:  # 避免后台任务异常穿过 Qt 的 run() 回调
            self.signals.finished.emit(False, str(exc))
        else:
            self.signals.finished.emit(True, str(path))


class UpdateSignals(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)


class ServerUpdateJob(QRunnable):
    def __init__(self, api):
        super().__init__()
        self.api = api
        self.signals = UpdateSignals()

    def run(self):
        try:
            updater = ServerUpdater(self.api.host, self.api.port)
            message = updater.push(self.signals.progress.emit)
        except Exception as exc:
            self.signals.finished.emit(False, str(exc))
        else:
            self.signals.finished.emit(True, message)


def _motion_text(snapshot: dict) -> str:
    if snapshot.get("carla_local_lane") or snapshot.get("carla_navigation"):
        status, _, expired = _fresh_carla_status(snapshot)
        if expired or status is None or status.speed_kmh is None:
            return "车速未知"
        movement = "行驶" if status.speed_kmh >= .1 else "静止"
        return movement + (" · 制动中" if status.brake else "")
    if (snapshot["motion"] == "rolling" and not snapshot["dry_run"]
            and not snapshot.get("carla_navigation") and not snapshot.get("carla_local_lane")
            and parse_carla_status(snapshot.get("last_reply", "")) is None):
        return "驱动指令已发，车速未知"
    return MOTION_TEXT[snapshot["motion"]]


def _camera_feedback(snapshot: dict, status: CarlaStatus | None) -> bool:
    """The route launcher also negotiates camera control. Old NAV=1 is telemetry only."""
    return bool(snapshot.get('carla_local_lane') or (status and status.local_lane and status.vision_tl14))


def _fresh_carla_status(snapshot: dict) -> tuple[CarlaStatus | None, float | None, bool]:
    status = parse_carla_status(snapshot.get("last_reply", ""))
    if status is None:
        return None, None, False
    # Repeated status replies must not renew a frozen camera measurement.
    local = _camera_feedback(snapshot, status)
    try:
        age = float(snapshot.get('lane_status_age_s' if local else 'reply_age_s'))
    except (TypeError, ValueError):
        age = math.inf
    limit = MAX_LANE_STATUS_AGE_S if local else MAX_REPLY_AGE_S
    fresh = snapshot.get('usable', False) and math.isfinite(age) and 0. <= age <= limit
    return (status if fresh else None), age if math.isfinite(age) else None, not fresh


def _deviation(status: CarlaStatus, vision=False) -> str:
    if status.local_lane:
        return '无导航 · 实时画面视觉' if vision or status.vision_tl14 else '无导航 · 本车道相机跟线'
    heading, lateral = status.heading_deg, status.lateral_m
    parts = []
    if heading is not None:
        side = '右偏' if heading > 0 else '左偏' if heading < 0 else ''
        parts.append(f"航向{side} {abs(heading):.1f}°")
    if lateral is not None:
        side = '右' if lateral > 0 else '左' if lateral < 0 else ''
        parts.append(f"横偏{side} {abs(lateral):.2f} m")
    return ' · '.join(parts) or '车道偏差未知'


def _wheel_text(status: CarlaStatus) -> str:
    angle = status.wheel_deg
    if angle is None:
        return '前轮角未知'
    if angle == 0.:
        return '前轮 0°'
    return f"前轮{'右' if angle > 0 else '左'} {abs(angle):.1f}°"


def carla_display_result(result: FrameResult, snapshot: dict) -> FrameResult:
    """Provide one display-only observation for the video, dial and plot. The link receives the original frame."""
    status, _, expired = _fresh_carla_status(snapshot)
    note = 'CARLA 实测已过期' if expired else '等待 CARLA 实测'
    angle = None
    if status is not None:
        angle = status.wheel_deg
        note = _deviation(status)
        if angle is None:
            note = '前轮角未知 · ' + note
    # CARLA reports right positive. The existing dial and graph both use left positive.
    direction, display_angle = 'unknown', math.nan
    if angle is not None:
        display_angle = -angle if angle else 0.
        direction = 'right' if angle > 0 else 'left' if angle < 0 else 'straight'
    turn = VehicleTurn(valid=angle is not None, angle_deg=display_angle,
                       direction=direction, source='carla_front_wheel', note=note,
                       # Keep the simulator speed in the explicit display
                       # field below.  The turn object is consumed by the
                       # wheel dial and must not masquerade as a camera speed
                       # prediction.
                       speed_mps=math.nan,
                       measurement_kind='measured' if angle is not None else 'unavailable',
                       confidence=float(angle is not None))
    speed = f' · {status.speed_kmh:.1f} km/h' if status and status.speed_kmh is not None else ''
    tip = '等待 CARLA 路线'
    level = 'caution'
    if snapshot.get('collision_latched') or (status and status.hits):
        tip, level = '碰撞锁止', 'stop'
    elif snapshot.get('estop_latched'):
        tip, level = '急停锁定', 'stop'
    elif status is None and carla_live_vehicle(snapshot):
        tip, level = note, 'stop'
    elif status and status.block:
        tip, level = BLOCK_TEXT.get(status.block, '路线阻断'), 'stop'
    elif status and not snapshot.get('engaged'):
        tip = '遥控中' if snapshot.get('remote') else '自动输出关闭'
    elif _camera_feedback(snapshot, status):
        tip = result.advisory.reason if status and status.local_lane_ready else '等待无导航仿真车端'
        level = result.advisory.tip_level if status and status.local_lane_ready else 'stop'
    elif snapshot.get('carla_navigation') and snapshot.get('engaged'):
        tip, level = snapshot.get('reason') or '等待相机控制回报', 'stop'
    elif status and status.route_valid:
        tip = snapshot.get('mode_text', '路线有效')
        level = 'ok' if snapshot.get('mode') == 'cruise' else 'caution'
    advice = replace(result.advisory, tip=tip + speed, tip_detail='', tip_level=level)
    return replace(result, steering_wheel_turn=turn,
                   carla_speed_kmh=(status.speed_kmh if status and status.speed_kmh is not None else math.nan),
                   advisory=advice)


def carla_measurement_text(snapshot: dict) -> str:
    status, age, expired = _fresh_carla_status(snapshot)
    if expired:
        return "CARLA 实测已过期"
    if status is None:
        return "—"

    parts = [_wheel_text(status), _deviation(status, snapshot.get('carla_live_vision'))]
    if status.yaw_deg is not None:
        parts.append(f"世界航向 {status.yaw_deg:.1f}°")
    if status.speed_kmh is not None:
        parts.append(f"车速 {status.speed_kmh:.1f} km/h")
    if status.frame is not None:
        parts.append(f"帧 {status.frame}")
    if status.block:
        parts.append(f"路线阻断：{BLOCK_TEXT.get(status.block, '其他')}")
    if status.hits is not None and status.hits > 0:
        parts.insert(0, f"碰撞锁止 · 累计 {status.hits} 次 · 重启 CARLA 车辆")
    if age is not None:
        parts.append(f"回传 {age:.1f}s")
    return "CARLA 实测 · " + " · ".join(parts)


def _sent_steer_text(units: int | None, snapshot: dict) -> str:
    status, _, expired = _fresh_carla_status(snapshot)
    if not status and not expired and not snapshot.get('carla_navigation'):
        if units is None:
            return '—'
        return '回正' if units == 0 else f"向{'左' if units > 0 else '右'} {abs(units)}"
    if snapshot.get("carla_local_lane") or snapshot.get("carla_navigation"):
        if expired:
            return "服务端回报过期"
        if status is not None:
            if status.protocol_steer is None:
                return "服务端转向未知"
            return f"服务端回报 {protocol.steer(status.protocol_steer).text}（协议指令）"
    if units is None:
        sent = "客户端记录未知"
    else:
        sent = protocol.steer(units).text
    if status is not None and status.protocol_steer is not None:
        server = protocol.steer(status.protocol_steer).text
        return f"{sent} · 服务端回报 {server}（协议指令）"
    if expired:
        return f"{sent} · 服务端回报过期"
    return sent


def carla_route_text(snapshot: dict, *, show_command: bool = True) -> str:
    status, _, expired = _fresh_carla_status(snapshot)
    if expired:
        return "CARLA 路线状态已过期"
    if status is None:
        return "—"
    if status.hits is not None and status.hits > 0:
        return f"碰撞锁止 · 累计 {status.hits} 次 · 重启 CARLA 车辆"

    if _camera_feedback(snapshot, status):
        label = '实时画面视觉' if status.vision_tl14 or snapshot.get('carla_live_vision') else '本车道相机跟线'
        if snapshot.get('remote'):
            return label + ' · 遥控中，自动输出已暂停'
        if status.vision_tl14:
            label += ' · TL14 仿真标尺'
        if not status.local_lane_ready:
            return label + '暂停 · 等待无导航仿真车端'
        if not snapshot.get('engaged'):
            return label + ' · 自动输出关闭'
        return label + ' · ' + (snapshot.get('reason') or snapshot.get('mode_text') or '等待连续画面')
    if snapshot.get("engaged") and snapshot.get('carla_navigation'):
        return '相机控制暂停 · ' + (snapshot.get('reason') or '等待相机控制回报')
    text = "CARLA 路线有效" if status.route_valid else "CARLA 路线不可用"
    if show_command and status.steer_at is not None:
        text += f" · 路线指令 {protocol.steer(status.steer_at).text}"
    if status.block:
        text += f" · 阻断：{BLOCK_TEXT.get(status.block, '其他')}"
    return text


def _visual_suggestion_text(snapshot: dict) -> str:
    angle = snapshot.get("steer_wheel_deg")
    if angle is None:
        return "视觉转向建议不可用"
    if angle == 0.:
        return "视觉建议回中 0°"
    return f"视觉建议向{'左' if angle > 0 else '右'} {abs(angle):.1f}°"


def steer_detail(s: dict) -> str:
    """“画面目标”里的转向（v0.34.0）：连续期望值，取整后的目标与已发出的数值，换算前的方向盘角。
    例：+2.37 → 目标 +2 / 已发 +2（差 +0.37）；方向盘 +35.6°。窗口里单独一行“转向数值”，“画面目标”的文字不变。
    snapshot 里没有这些字段时只写连续期望值。"""
    wanted = s["steer_target"]
    text = f"{wanted:+.2f}"
    goal, sent, limit = s.get("steer_goal"), s.get("sent_steer", s.get("steer")), s.get("steer_limit")
    if goal is None:
        return text
    limited = wanted if limit is None else max(-limit, min(limit, wanted))
    text += f" → 目标 {goal:+d}" + ("" if sent is None else f" / 已发 {sent:+d}")
    if sent is not None:
        text += f"（差 {limited - sent:+.2f}）"
    angle = s.get("steer_wheel_deg")
    return text + ("" if angle is None else f"；方向盘 {angle:+.1f}°")
CONNECTION_CSS = {"online": theme.OK, "sent": theme.CAUTION, "dry_run": theme.CAUTION,
                  "checking": theme.ACCENT, "idle": theme.MUTED, "no_vehicle": theme.DANGER,
                  "unreachable": theme.DANGER, "lost": theme.DANGER}
CLOSE_TIMEOUT_S = 4.
# 实测（2026-12-02）：yunweb.exe 装有全局键盘钩子，方向键和小键盘在任何窗口里按下都会被它发给编号 255 的车辆。
RELAY_CAUTION = ("注意：yunweb.exe 会监听整台电脑的键盘。车辆在中继注册后，在运行 yunweb.exe 的电脑上按方向键或小键盘，"
                 "它会自己向车辆发转向、油门指令（与本软件无关，本软件的 ←/→ 跳转键也会触发）。连接期间请用鼠标操作。")


class ThrottleDialog(QDialog):
    """Edit only the three activity limits. Never connect or issue driving commands."""

    def __init__(self, options: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle('最低油门')
        self.setMinimumWidth(368)
        self.gas = options['throttle'].copy()
        mode = ('CARLA · 路线导航' if options.get('carla_navigation') else
                'CARLA · 实时画面视觉' if options.get('carla_live_vision') else
                'CARLA · 无导航' if options.get('carla_local_lane') else
                '普通车辆 · 实时画面' if options.get('live_camera') else '普通车辆 · 通用设置')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        title = QLabel(mode)
        title.setStyleSheet(f'color:{theme.ACCENT};font-weight:bold;font-size:14px;')
        layout.addWidget(title)
        layout.addWidget(QLabel('油门数值越小，驱动力越强。254 表示松油门。'))
        if options.get('live_camera'):
            hint = QLabel('首次默认 170。低于 170 仅用于前进起步后的自动输出，未经实车标定。')
            hint.setWordWrap(True)
            hint.setStyleSheet(f'color:{theme.CAUTION};')
            layout.addWidget(hint)
        row = QHBoxLayout()
        self.floor = QSpinBox()
        self.floor.setAccessibleName('最低油门')
        self.floor.setRange(self.gas['active_min'], protocol.THROTTLE_START)
        self.floor.setValue(self.gas['floor'])
        self.floor.setMinimumWidth(88)
        self.floor.setStyleSheet('font-size:16px;font-weight:bold;')
        row.addWidget(QLabel('最低油门'))
        row.addWidget(self.floor)
        bounds = QLabel(f'可调范围 {self.floor.minimum()}–{self.floor.maximum()}')
        bounds.setStyleSheet(f'color:{theme.MUTED};')
        row.addWidget(bounds)
        row.addStretch()
        layout.addLayout(row)
        self.follow = QCheckBox('巡航和减速油门随下限一起调整')
        self.follow.setChecked(True)
        self.follow.setToolTip('取消勾选可保留原目标。低于新下限的目标会自动提高到下限。')
        layout.addWidget(self.follow)
        self.preview = QLabel()
        self.preview.setStyleSheet(f'background:{theme.INFO_BG};padding:10px;border-radius:5px;')
        layout.addWidget(self.preview)
        self.floor.valueChanged.connect(self._preview)
        self.follow.toggled.connect(self._preview)
        self._preview()
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText('保存并应用')
        buttons.button(QDialogButtonBox.Save).setObjectName('primaryButton')
        buttons.button(QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.floor.setFocus()
        self.floor.selectAll()

    def values(self):
        floor = self.floor.value()
        delta = floor - self.gas['floor'] if self.follow.isChecked() else 0
        return {'floor': floor, **{key: min(protocol.THROTTLE_ACTIVE_MAX, max(floor, self.gas[key] + delta))
                                  for key in ('cruise', 'slow')}}

    def _preview(self):
        target = self.values()
        self.preview.setText(f"巡航  {self.gas['cruise']} → {target['cruise']}      "
                             f"减速  {self.gas['slow']} → {target['slow']}")


class VehicleSettingsDialog(QDialog):
    def __init__(self, options: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("车辆接入设置")
        link, steering, gas = options["transport"], options["steering"], options["throttle"]
        form = QFormLayout(self)
        note = QLabel("指令按《自动驾驶实验车控制协议》发送。油门、刹车数值和转向换算都未经实车标定，"
                      "首次接入请先用演练模式或模拟车辆核对指令。")
        note.setWordWrap(True)
        form.addRow(note)
        self.kind = QComboBox()
        for kind in ("http_relay", "udp", "tcp"):
            self.kind.addItem(KIND_TEXT[kind], kind)
        self.kind.setCurrentIndex(max(0, self.kind.findData(link["kind"])))
        self.host = QLineEdit(str(link["host"]))
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(int(link["port"]))
        self.control_api_host = QLineEdit(str(link.get("control_api_host", "")))
        self.control_api_host.setPlaceholderText("直连时默认使用上面的主机")
        self.control_api_port = QSpinBox()
        self.control_api_port.setRange(1, 65535)
        self.control_api_port.setValue(int(link.get("control_api_port", 8090)))
        self.control_api_host.setToolTip("文件传输和手动遥控使用此地址。中继模式下填写车载服务端 IP")
        self.had_api_override = bool(self.control_api_host.text()) or self.control_api_port.value() != 8090
        self.control_api_port.setToolTip("车载服务端 config.ini 的 web_port，默认 8090")
        self.auto_id = QLineEdit(str(link["auto_id"]))
        self.auto_id.setToolTip("yunweb 中继里车辆注册的编号，对应地址中的 /AutoID:编号/")
        self.history = QComboBox()
        self.history.setMinimumContentsLength(24)
        self.history_entries = load_vehicle_history()
        for endpoint in self.history_entries:
            label = f"{KIND_TEXT[endpoint['kind']]}  {endpoint['host']}:{endpoint['port']}"
            self.history.addItem(label, endpoint)
        self.delete_history = QPushButton("删除所选")
        self.delete_history.setEnabled(bool(self.history_entries))
        self.history.activated.connect(self._select_history)
        self.delete_history.clicked.connect(self._delete_history)
        history_row = QWidget()
        history_layout = QHBoxLayout(history_row)
        history_layout.setContentsMargins(0, 0, 0, 0)
        history_layout.addWidget(self.history, 1)
        history_layout.addWidget(self.delete_history)
        self.dry_run = QCheckBox("演练模式：只记录指令，不向网络发送")
        self.dry_run.setChecked(bool(link["dry_run"]))
        form.addRow("发送方式", self.kind)
        form.addRow("历史地址", history_row)
        form.addRow("主机", self.host)
        form.addRow("端口", self.port)
        form.addRow("服务端接口主机", self.control_api_host)
        form.addRow("服务端接口端口", self.control_api_port)
        form.addRow("车辆编号 AutoID", self.auto_id)
        form.addRow(self.dry_run)
        self.units = QDoubleSpinBox()
        self.units.setRange(.01, 30.)
        self.units.setDecimals(6)
        self.units.setValue(float(steering["units_per_front_wheel_deg"]))
        self.units.setToolTip("协议转向数值 = 方向盘建议转角 ÷ 转向比 × 该换算值；假设值，未经实车标定")
        self.max_units = QSpinBox()
        self.max_units.setRange(1, 30)
        self.max_units.setValue(int(steering["max_units"]))
        self.invert = QCheckBox("左右取反")
        self.invert.setChecked(bool(steering["invert"]))
        form.addRow("转向数值 / 前轮 1°", self.units)
        form.addRow("转向数值上限", self.max_units)
        form.addRow(self.invert)
        active_min = int(gas["active_min"])
        self.floor = QSpinBox()
        self.floor.setRange(active_min, protocol.THROTTLE_START)
        self.floor.setValue(int(gas["floor"]))
        self.floor.setToolTip(f"自动输出活动油门下限；本配置允许的最低值为 {active_min}，254 专用于松油门")
        form.addRow("最低油门（越小越快）", self.floor)
        self.cruise, self.slow = QSpinBox(), QSpinBox()
        for box, key in ((self.cruise, "cruise"), (self.slow, "slow")):
            box.setRange(int(gas["floor"]), protocol.THROTTLE_ACTIVE_MAX)
            box.setValue(int(gas[key]))
            box.setToolTip("活动油门值越小驱动力越大；范围受当前配置的自动油门下限约束")
        self.floor.valueChanged.connect(self._sync_throttle_ranges)
        self.cruise.valueChanged.connect(self._sync_throttle_ranges)
        self._sync_throttle_ranges()
        form.addRow("“正常”油门数值", self.cruise)
        form.addRow("“减速”油门数值", self.slow)
        self.status_interval = QDoubleSpinBox()
        self.status_interval.setRange(0., 60.)
        self.status_interval.setDecimals(1)
        self.status_interval.setSingleStep(.5)
        self.status_interval.setSuffix(" s")
        self.status_interval.setSpecialValueText("不检查")
        self.status_interval.setValue(float(options["timing"]["status_interval_s"]))
        self.status_interval.setToolTip("没有别的指令要发时，按这个间隔发一条 AT+STA，用来发现链路中断；"
                                        "对端（例如 yunweb 的日志窗口）会每隔这么久看到一条 AT+STA。0 为不检查")
        form.addRow("链路检查间隔", self.status_interval)
        self.show_on_start = QCheckBox("启动软件时显示本窗口")
        self.show_on_start.setChecked(bool(options["enabled"]))
        form.addRow(self.show_on_start)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.kind.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync_throttle_ranges(self) -> None:
        floor = self.floor.value()
        self.cruise.setMinimum(floor)
        self.slow.setMinimum(max(floor, self.cruise.value()))

    def _select_history(self, index: int) -> None:
        endpoint = self.history.itemData(index)
        if not endpoint:
            return
        self.kind.setCurrentIndex(self.kind.findData(endpoint["kind"]))
        self.host.setText(endpoint["host"])
        self.port.setValue(endpoint["port"])
        self.auto_id.setText(str(endpoint["auto_id"]))

    def _delete_history(self) -> None:
        index = self.history.currentIndex()
        if index < 0:
            return
        self.history_entries.pop(index)
        try:
            save_vehicle_history(self.history_entries)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存车辆地址历史失败", str(exc))
            self.history_entries.insert(index, self.history.itemData(index))
            return
        self.history.removeItem(index)
        self.delete_history.setEnabled(bool(self.history_entries))

    def _sync(self) -> None:
        self.auto_id.setEnabled(self.kind.currentData() == "http_relay")

    def values(self) -> dict:
        auto_id = self.auto_id.text().strip()
        transport = {"kind": self.kind.currentData(), "host": self.host.text().strip(),
                     "port": self.port.value(), "auto_id": int(auto_id) if auto_id.isdigit() else auto_id,
                     "dry_run": self.dry_run.isChecked()}
        api_host = self.control_api_host.text().strip()
        api_port = self.control_api_port.value()
        if api_host or api_port != 8090 or self.had_api_override:
            transport.update(control_api_host=api_host, control_api_port=api_port)
        return {"enabled": self.show_on_start.isChecked(),
                "transport": transport,
                "steering": {"units_per_front_wheel_deg": self.units.value(), "max_units": self.max_units.value(),
                             "invert": self.invert.isChecked()},
                "throttle": {"floor": self.floor.value(), "cruise": self.cruise.value(), "slow": self.slow.value()},
                "timing": {"status_interval_s": round(self.status_interval.value(), 1)}}


class VehicleWindow(QWidget):
    """独立工具窗口；主窗口把每帧结果交给 on_frame()（并说明是否正在播放），关闭软件时调用 shutdown()。"""
    status_text = pyqtSignal(str)

    def __init__(self, cfg: dict, save_settings=None, parent=None):
        super().__init__(parent, Qt.Window)
        self.setStyleSheet(theme.WINDOW_QSS)
        self.setWindowTitle("车辆接入（AT 协议）")
        self.cfg, self.save_settings = cfg, save_settings
        self.check_auto_source = None
        self.link: VehicleLink | None = None
        self._shown_events = 0
        self._closing_deadline: float | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.content_scroll = QScrollArea(self)
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(8, 8, 8, 8)
        row = QHBoxLayout()
        self.link_label = QLabel()
        self.link_label.setWordWrap(True)
        self.link_label.setMinimumHeight(42)
        self.link_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.settings_button = QPushButton("设置…")
        self.settings_button.clicked.connect(self.choose_settings)
        self.throttle_action = QAction(self)
        self.throttle_action.triggered.connect(self.choose_throttle)
        self.throttle_button = QToolButton()
        self.throttle_button.setDefaultAction(self.throttle_action)
        self.calibration = None
        self.calibration_check = None
        self.calibration_action = QAction('实车标定', self)
        self.calibration_action.triggered.connect(self.show_calibration)
        self.calibration_button = QToolButton()
        self.calibration_button.setDefaultAction(self.calibration_action)
        row.addWidget(self.link_label, 1)
        row.addWidget(self.calibration_button)
        row.addWidget(self.throttle_button)
        row.addWidget(self.settings_button)
        root.addLayout(row)
        self.relay_caution = QLabel(RELAY_CAUTION)
        self.relay_caution.setWordWrap(True)
        self.relay_caution.setMinimumHeight(56)
        self.relay_caution.setStyleSheet("background:#fff4d6;color:#694600;border:1px solid #d2a94e;padding:8px;")
        root.addWidget(self.relay_caution)
        row = QHBoxLayout()
        self.connect_button = QPushButton("连接")
        self.connect_button.clicked.connect(self.connect_link)
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.clicked.connect(self.disconnect_link)
        self.state_label = QLabel("未连接")
        self.state_label.setWordWrap(True)
        self.state_label.setMinimumHeight(42)
        self.state_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        row.addWidget(self.state_label, 1)
        root.addLayout(row)
        transfer_row = QHBoxLayout()
        self.send_file_button = QPushButton("发送文件…")
        self.send_file_button.setToolTip("通过车载服务端 API，将文件直接保存到车载服务端接收目录")
        self.send_file_button.clicked.connect(self.choose_transfer_file)
        self.send_folder_button = QPushButton("发送文件夹…")
        self.send_folder_button.setToolTip("保持目录结构和文件名，将整个文件夹发送到车载服务端接收目录")
        self.send_folder_button.clicked.connect(self.choose_transfer_folder)
        self.receive_button = QPushButton("接收文件…")
        self.receive_button.setToolTip("接收车载电脑选中的文件或诊断日志，保存到项目根目录 测试&运行缓存/运行数据/server_received")
        self.receive_button.clicked.connect(self.choose_server_file)
        self.transfer_status = QLabel("接收目录为项目根目录 测试&运行缓存/运行数据/server_received")
        self.transfer_status.setTextFormat(Qt.PlainText)
        self.transfer_status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.transfer_status.setMinimumHeight(34)
        self.transfer_status.setWordWrap(True)
        transfer_row.addWidget(self.send_file_button)
        transfer_row.addWidget(self.send_folder_button)
        transfer_row.addWidget(self.receive_button)
        self.update_button = QPushButton("更新服务端…")
        self.update_button.setToolTip("停车并断开后，将本项目中的车载服务端程序推送到已配对的车载电脑")
        self.update_button.clicked.connect(self.push_server_update)
        self._update_job = None
        transfer_row.addWidget(self.update_button)
        transfer_row.addWidget(self.transfer_status, 1)
        root.addLayout(transfer_row)
        self._transfer_job = None
        row = QHBoxLayout()
        self.auto_button = QPushButton("开启自动输出")
        self.auto_button.setObjectName("primaryButton")
        self.auto_button.setCheckable(True)
        self.auto_tip = '使用与车辆匹配的实时画面自动输出。录像可在演练模式下测试，切换画面后需重新开启。'
        self.auto_button.setToolTip(self.auto_tip)
        self.auto_button.clicked.connect(self._toggle_auto)
        self.stop_button = QPushButton("急停 AT+B1 (Esc)")
        self.stop_button.setObjectName("emergencyButton")
        self.stop_button.clicked.connect(self.emergency_stop)
        self.reset_button = QPushButton("解除急停")
        self.reset_button.clicked.connect(self._reset_emergency)
        for widget in (self.auto_button, self.stop_button, self.reset_button):
            row.addWidget(widget)
        root.addLayout(row)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.vals = {}
        for i, (key, name) in enumerate((("gear", "挡位指令"), ("motion", "状态"),
                                         ("throttle", "油门指令"), ("brake", "刹车指令"),
                                         ("steer", "转向指令"), ("target", "画面目标"),
                                         ("precision", "视觉转向数值"), ("carla_route", "CARLA 路线"),
                                         ("carla_measurement", "CARLA 最新回包"),
                                         ("note", "当前动作"), ("reply", "车辆回传"), ("count", "指令计数"))):
            grid.addWidget(QLabel(name), i, 0, Qt.AlignTop)
            value = QLabel("—")
            value.setTextFormat(Qt.PlainText)
            value.setWordWrap(True)
            value.setMinimumHeight(30)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
            grid.addWidget(value, i, 1)
            self.vals[key] = value
        root.addLayout(grid)
        root.addWidget(self._build_remote())
        caption = QLabel("挡位、油门、刹车和已发转向是协议指令状态。CARLA 实测与视觉建议分开展示。")
        caption.setWordWrap(True)
        caption.setMinimumHeight(22)
        caption.setStyleSheet(f"color:{theme.MUTED};")
        root.addWidget(caption)
        log_row = QHBoxLayout()
        self.auto_scroll = QCheckBox("命令输出自动滚动")
        self.auto_scroll.setChecked(True)
        self.auto_scroll.setToolTip("默认跟随最新命令；取消勾选后保留当前查看位置")
        log_row.addWidget(self.auto_scroll)
        log_row.addStretch(1)
        root.addLayout(log_row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setMinimumHeight(90)
        root.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.manual = QLineEdit()
        self.manual.setPlaceholderText("人工指令，如 STA、TL5、AT+Y200（自动输出关闭时可用）")
        self.manual.returnPressed.connect(self._send_manual)
        self.manual_button = QPushButton("发送")
        self.manual_button.clicked.connect(self._send_manual)
        self.status_button = QPushButton("查询状态")
        self.status_button.clicked.connect(lambda: self.link and self.link.query_status())
        for widget in (self.manual, self.manual_button, self.status_button):
            row.addWidget(widget, 1 if widget is self.manual else 0)
        root.addLayout(row)
        self.content_scroll.setWidget(content)
        outer.addWidget(self.content_scroll)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.emergency_stop)
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.refresh)
        self.setMinimumSize(500, 520)
        self.resize(560, 720)
        self.refresh()

    # ------------------------------------------------------------------ 遥控器
    REMOTE_BUTTONS = (
        (("drive", "前进挡 D"), ("neutral", "空挡 N"), ("reverse", "倒挡 R"), ("start", "起步 C200")),
        (("faster", "加油 ▲"), ("slower", "减油 ▼"), ("release", "松油门"), ("brake", "刹车"),
         ("unbrake", "取消刹车"), ("tap", "点刹")),
        (("left", "◀ 向左"), ("center", "回正"), ("right", "向右 ▶"), ("status", "查询状态")),
    )
    REMOTE_TIPS = {"drive": "挂前进挡（不在空挡时先回空挡，间隔 0.6 秒）", "reverse": "挂倒挡（先回空挡）",
                   "neutral": "挂空挡", "start": "实车由服务端发送 AT+C200，起步前确认挡位",
                   "faster": "活动油门数值减 10（数值越小驱动力越大，不低于设定的最低油门）",
                   "slower": "活动油门数值加 10（数值越大驱动力越小，不超过 253）",
                   "release": "松开油门 AT+Y254", "brake": "实车由服务端立即发送刹车指令 AT+B1",
                   "unbrake": "发送 AT+C200 松刹车，同时将油门设为 200",
                   "tap": "减速点刹 AT+B250", "left": "向左调整一级，右转时逐级减到回正，再点才向左",
                   "right": "向右调整一级，左转时逐级减到回正，再点才向右", "center": "方向回正", "status": "发 AT+STA 读取车辆状态"}

    def _build_remote(self) -> QWidget:
        """本机遥控器：鼠标点击控制车辆。除查询外先暂停自动输出（不走停车序列，车辆保持当前状态）。
        不设键盘快捷键：yunweb.exe 会全局截获方向键，而且误触键盘不该让车动。"""
        box = QWidget()
        box.setObjectName("remoteBox")
        box.setStyleSheet(f"#remoteBox{{background:{theme.CARD};border:1px solid {theme.CARD_EDGE};border-radius:5px;}}")
        layout = QVBoxLayout(box)
        head = QHBoxLayout()
        title = QLabel("遥控器")
        title.setStyleSheet("font-weight:bold;font-size:13px;")
        self.remote_state = QLabel("连接后可用")
        self.remote_state.setWordWrap(True)
        self.remote_state.setMinimumHeight(34)
        self.remote_state.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        head.addWidget(title)
        head.addWidget(self.remote_state, 1)
        layout.addLayout(head)
        self.remote_buttons = {}
        for row in self.REMOTE_BUTTONS:
            line = QHBoxLayout()
            for action, text in row:
                button = QPushButton(text)
                tip = "。不改变控制权或自动输出。" if action == "status" else "。点击即暂停自动输出、改由遥控。"
                button.setToolTip(self.REMOTE_TIPS[action] + tip)
                button.setFocusPolicy(Qt.NoFocus)        # 不留焦点：空格 / 回车不会重复触发
                button.clicked.connect(lambda _=False, a=action: self.remote_action(a))
                line.addWidget(button)
                self.remote_buttons[action] = button
            layout.addLayout(line)
        hint = QLabel("除查询外，遥控会暂停自动输出并保留上位机权限。要恢复自动驾驶，点“开启自动输出”，"
                      "车辆会先刹车、重新挂挡起步。急停用上面的红色按钮或 Esc。")
        hint.setWordWrap(True)
        hint.setMinimumHeight(42)
        hint.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        hint.setStyleSheet(f"color:{theme.MUTED};")
        layout.addWidget(hint)
        return box

    def remote_action(self, action: str) -> None:
        if self.link is None or self._closing_deadline is not None:
            return
        try:
            self.link.remote(action)
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "遥控器", str(exc))
        self.refresh()

    # ------------------------------------------------------------------ 主窗口接口
    @property
    def options(self) -> dict:
        return self.cfg["vehicle"]

    def set_config(self, cfg: dict) -> None:
        """Never feed the new profile's observations to the previous vehicle."""
        if self.link is not None and self.link.options != cfg['vehicle']:
            self.stop_source_output('车辆配置已更换', disconnect=True)
        self.cfg = cfg
        self.refresh()

    def stop_source_output(self, reason: str, *, disconnect=False) -> None:
        """Revoke automatic output before closing a camera or replacing its settings."""
        link = self.link
        if link is None or self._closing_deadline is not None:
            return
        if disconnect or link.snapshot()['engaged']:
            self.disconnect_link(reason=reason)

    def _auto_source_error(self, snapshot: dict) -> str:
        if snapshot['dry_run']:
            return ''
        if self.check_auto_source is None:
            return '' if self.options['transport']['dry_run'] else '等待实时画面'
        if not carla_live_vehicle(self.link.options) and parse_carla_status(snapshot['last_reply']):
            return '检测到仿真车端，请使用对应的 CARLA 配置。'
        return self.check_auto_source(self.link)

    def calibration_available(self):
        return self.options.get('live_camera') is True and not carla_live_vehicle(self.options)

    def show_calibration(self):
        if not self.calibration_available():
            return
        if self.calibration is None:
            from .live_calibration import CalibrationWindow
            self.calibration = CalibrationWindow(self)
        if not self.calibration.isVisible():
            self.calibration.reload()
        self.calibration.showNormal()
        self.refresh()
        self.calibration.raise_()
        self.calibration.activateWindow()

    def on_frame(self, result, live: bool = True) -> None:
        """live=False：这一帧是暂停时显示的（逐帧移动、跳转后停住），车辆刹车等待。"""
        if self.link is None or self._closing_deadline is not None:
            return
        state = self.link.snapshot()
        reason = self._auto_source_error(state)
        if reason:
            if state['engaged']:
                self.stop_source_output(reason)
            return
        if live and self.check_auto_source and not state['dry_run'] and result.advisory.state != 'STOP':
            captured = getattr(result, 'lane_capture_time', None)
            if type(captured) not in (int, float) or not math.isfinite(captured):
                self.link.hold('等待有采集时刻的实时画面')
                return
        self.link.update(result, live)

    def hold(self, reason: str) -> None:
        """暂停播放、开始拖动进度条：车辆立即刹车等待，不等看门狗。"""
        if self.link is not None and self._closing_deadline is None:
            self.link.hold(reason)

    def emergency_stop(self) -> None:
        if self.link is not None:
            try:
                self.link.emergency_stop()
            except RuntimeError as exc:
                self.status_text.emit(f"服务端刹车失败：{exc}")
            self.refresh()

    def stop_after_error(self) -> bool:
        """软件内部出错时调用，可在任何线程：自动输出开着就关闭它，车辆停车并挂空挡。返回是否关闭了。"""
        link = self.link
        if link is None or not link.snapshot()["engaged"]:
            return False
        link.set_auto(False, "软件内部出错")
        return True

    def shutdown(self) -> bool:
        """关闭软件时调用：停车、挂空挡并断开，最多等待 CLOSE_TIMEOUT_S。"""
        self.timer.stop()
        if self.link is not None:
            self.link.close(CLOSE_TIMEOUT_S)
            self.link = None
        self._closing_deadline = None
        if self.calibration is not None and not self.calibration.close():
            self.calibration.showNormal()
            self.calibration.raise_()
            self.refresh()
            return False
        return True

    # ------------------------------------------------------------------ 操作
    def choose_throttle(self) -> None:
        if not self.throttle_action.isEnabled():
            return
        active = self.link
        dialog = ThrottleDialog(self.options, QApplication.activeWindow() or self)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            if self.link is not active or self._closing_deadline is not None:
                raise RuntimeError('连接状态已经改变，请重新调整最低油门。')
            self.save_settings({'throttle': dialog.values()})
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, '保存最低油门失败', str(exc))
        finally:
            dialog.deleteLater()
        self.refresh()

    def choose_settings(self) -> None:
        if self.link is not None:
            QMessageBox.information(self, "车辆接入设置", "请先断开，再修改接入设置。")
            return
        dialog = VehicleSettingsDialog(self.options, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        try:
            if self.save_settings is not None:
                self.save_settings(dialog.values())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存车辆接入设置失败", str(exc))
        self.refresh()

    def push_server_update(self):
        if self.link is not None or self._update_job or self._transfer_job:
            return
        api = ServerControlApi(self.options["transport"])
        if not api.configured:
            QMessageBox.warning(self, "更新服务端", "请在车辆接入设置中填写车载服务端接口主机。")
            return
        message = (f"将本项目的车载服务端推送至 {api.host}:{api.port}。\n"
                   "程序更新会短暂中断车辆接口。请现场确认车辆已停稳、挂空挡并可靠固定。\n"
                   "已确认安全并开始更新？")
        if QMessageBox.question(self, "更新服务端", message, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        if self.link is not None or self._update_job or self._transfer_job:
            return
        job = self._update_job = ServerUpdateJob(api)
        job.signals.progress.connect(self.transfer_status.setText)
        job.signals.finished.connect(self._update_finished)
        self.transfer_status.setToolTip("")
        self.refresh()
        QThreadPool.globalInstance().start(job)

    def _update_finished(self, ok, message):
        self._update_job = None
        self.transfer_status.setText(message)
        self.transfer_status.setToolTip(message)
        self.refresh()
        notify = QMessageBox.information if ok else QMessageBox.warning
        notify(self, "服务端更新完成" if ok else "服务端更新未完成", message)

    def choose_transfer_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择发送到车载电脑的文件", "", "所有文件 (*)")
        if path:
            self._start_file_transfer(path)

    def choose_transfer_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择发送到车载电脑的文件夹", "",
                                                QFileDialog.ShowDirsOnly)
        if path:
            self._start_file_transfer(path)

    def _start_file_transfer(self, path: str) -> None:
        self._run_transfer(FileTransferJob(ServerControlApi(self.options["transport"]), path), "正在整理文件清单…")

    def choose_server_file(self) -> None:
        self._run_transfer(FileTransferJob(ServerControlApi(self.options["transport"])), "正在读取车载文件列表…")

    def _run_transfer(self, job, status):
        for button in (self.send_file_button, self.send_folder_button, self.receive_button):
            button.setEnabled(False)
        self.transfer_status.setToolTip("")
        self.transfer_status.setText(status)
        job.signals.progress.connect(self._file_transfer_progress)
        job.signals.finished.connect(self._file_transfer_finished)
        job.signals.listed.connect(self._select_server_file)
        self._transfer_job = job
        self.update_button.setEnabled(False)
        QThreadPool.globalInstance().start(job)

    def _select_server_file(self, files):
        api = self._transfer_job.api
        if not files:
            self._file_transfer_finished(False, "服务端没有可接收的文件或日志")
            return
        labels = []
        for entry in files:
            kind = "日志" if entry["source"] == "log" else "文件"
            labels.append(f"{kind}  {entry['name']}  ({entry['size']:,} 字节)")
        label, accepted = QInputDialog.getItem(self, "接收车载文件", "选择文件或历史日志", labels, 0, False)
        if not accepted:
            self._end_transfer()
            self.transfer_status.setText("已取消接收")
            return
        self._run_transfer(FileTransferJob(api, download=files[labels.index(label)]), "正在接收…")

    def _end_transfer(self):
        self._transfer_job = None
        self.update_button.setEnabled(self.link is None and not self._update_job)
        for button in (self.send_file_button, self.send_folder_button, self.receive_button):
            button.setEnabled(True)

    def _file_transfer_progress(self, percent: int) -> None:
        action = "发送" if self._transfer_job.path else "接收"
        self.transfer_status.setText(f"正在{action} {percent}%")

    def _file_transfer_finished(self, success: bool, detail: str) -> None:
        action = "发送" if self._transfer_job.path else "接收"
        self._end_transfer()
        self.transfer_status.setToolTip(detail)
        self.transfer_status.setText(f"已保存到 {detail}" if success else f"{action}失败，{detail}")
        if success:
            QMessageBox.information(self, f"{action}完成", f"文件已保存到\n{detail}")
        else:
            QMessageBox.warning(self, f"{action}失败", detail or "未知错误")

    def connect_link(self) -> None:
        if self._update_job or self._closing_deadline is not None:
            return
        if self.link is None:
            try:
                self.link = VehicleLink(self.cfg, log_dir=resolve_path(self.options["log"]["dir"]))
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "车辆接入", str(exc))
                return
            self._shown_events = 0
        try:
            entries = record_vehicle_endpoint(self.options)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "车辆地址历史", f"连接仍会继续，但地址历史保存失败：{exc}")
        else:
            self.link_label.setToolTip(f"最近使用地址已保存，共 {len(entries)} 条")
        self._closing_deadline = None
        self.link.connect()
        self.timer.start()
        self.refresh()

    def disconnect_link(self, *, reason='正在停车并断开') -> None:
        """先让状态机停车并挂空挡，完成或超时后由 refresh() 断开；不阻塞界面。"""
        if self.link is None or self._closing_deadline is not None:
            return
        self._closing_deadline = time.monotonic() + CLOSE_TIMEOUT_S
        if self.link.snapshot()['engaged']:
            self.link.hold(reason)
        try:
            self.link.set_auto(False)
        except RuntimeError as exc:
            self.log.appendPlainText(f'断开时未确认停车，请检查车辆状态：{exc}')
        self.refresh()

    def _toggle_auto(self, checked: bool) -> None:
        self._auto_error = None
        if self.link is None:
            self.auto_button.setChecked(False)
            return
        try:
            if checked:
                reason = ('正在停车并断开' if self._closing_deadline is not None
                          else self._auto_source_error(self.link.snapshot()))
                if reason:
                    raise RuntimeError(reason)
            self.link.set_auto(checked)
        except RuntimeError as exc:
            self.auto_button.setChecked(False)
            # A rejected start must not block the stop button or nest an
            # event loop while the transport continues to deliver frames.
            message = f"自动输出切换失败：{exc}"
            self._auto_error = (self.link, time.monotonic()+5., message)
            self.log.appendPlainText(message)
        self.refresh()

    def _reset_emergency(self) -> None:
        if self.link is not None:
            self.link.reset_emergency()
            self.refresh()

    def _send_manual(self) -> None:
        text = self.manual.text().strip()
        if not text or self.link is None:
            return
        try:
            self.link.send_manual(text)
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "人工指令", str(exc))
            return
        self.manual.clear()

    # ------------------------------------------------------------------ 显示
    def refresh(self) -> None:
        available = self.calibration_available()
        self.calibration_action.setVisible(available)
        self.calibration_button.setVisible(available)
        panel = self.calibration
        if panel is not None and not available and (not panel.isVisible() or
                (panel.discard.isHidden() and panel.close())):
            panel.deleteLater()
            self.calibration = panel = None
        free = self._update_job is None and self._transfer_job is None
        self.update_button.setEnabled(free and self.link is None)
        for button in (self.send_file_button, self.send_folder_button, self.receive_button):
            button.setEnabled(free)
        active = self.options if self.link is None else self.link.options
        gas = active['throttle']
        self.throttle_action.setText(f"最低油门 {gas['floor']}…")
        tip = f"数值越小驱动力越强。巡航 {gas['cruise']}，减速 {gas['slow']}，254 松油门。"
        self.throttle_action.setToolTip(tip)
        self.relay_caution.setVisible(active["transport"]["kind"] == "http_relay")
        if self.link is None:
            if panel is not None and panel.isVisible():
                panel.update_snapshot(None)
            self.throttle_action.setEnabled(self.save_settings is not None)
            self.link_label.setText(describe_link(self.options["transport"]))
            self._set_state("未连接", "idle")
            for key in self.vals:
                self._set_value(key, "—")
            self.auto_button.setText("开启自动输出")
            for widget in (self.disconnect_button, self.auto_button, self.stop_button, self.reset_button,
                           self.manual, self.manual_button, self.status_button):
                widget.setEnabled(False)
            self.connect_button.setEnabled(self._update_job is None)
            self.settings_button.setEnabled(self._update_job is None)
            self.auto_button.setChecked(False)
            for button in self.remote_buttons.values():
                button.setEnabled(False)
            self.remote_state.setText("连接后可用")
            self.remote_state.setStyleSheet(f"color:{theme.MUTED};")
            self.status_text.emit("")
            return
        s = self.link.snapshot()
        if panel is not None and panel.isVisible():
            panel.update_snapshot(s)
        closing = self._closing_deadline is not None
        adjustable = (not closing and s['can_adjust_throttle'] and self.save_settings is not None
                      and self.options == active)
        self.throttle_action.setEnabled(adjustable)
        if not adjustable:
            self.throttle_action.setToolTip(tip + '请先关闭自动输出并等车挂空挡，或断开连接后调整。')
        # 链路不通时不必等停车指令；还没送达的人工急停仍在重试，等到送达或超时。
        unreachable = not s["usable"] and not s["estop_pending"]
        if closing and (not s["busy"] or unreachable or time.monotonic() >= self._closing_deadline):
            self._append_events(s)
            self.link.close(0.)
            self._append_events(self.link.snapshot())
            self.link, self._closing_deadline = None, None
            self.timer.stop()
            self.refresh()
            return
        self.link_label.setText(s["transport"])
        self.link_label.setToolTip(s["transport"])
        text = s["connection_text"] + (f"：{s['error']}" if s["error"] and not s["usable"] else "")
        if s["usable"] and not s["can_control"]:
            text = s["server_control_reason"]
        self._set_state("正在停车并断开…" if closing else text,
                        "no_vehicle" if s["usable"] and not s["can_control"] else s["connection"])
        self.settings_button.setEnabled(False)
        self.connect_button.setEnabled(not closing and not s["usable"] and s["connection"] != "checking")
        self.disconnect_button.setEnabled(not closing)
        blocked = self._auto_source_error(s) if not s['engaged'] else ''
        self.auto_button.setEnabled(not closing and not blocked and s["can_control"] and not s["estop_latched"])
        self.auto_button.setToolTip(blocked or self.auto_tip)
        self.auto_button.setChecked(s["engaged"])
        self.auto_button.setText("自动输出中（点击关闭）" if s["engaged"] else
                                 "开启自动输出（结束遥控）" if s.get("remote") else "开启自动输出")
        remote_ok = not closing and s["can_remote"]
        for button in self.remote_buttons.values():
            button.setEnabled(remote_ok)
        if not s["usable"]:
            self.remote_state.setText("连接后可用")
        elif s.get("report_stale"):
            self.remote_state.setText("状态回报已过期")
        elif s.get("human_takeover"):
            self.remote_state.setText("驾驶员人工接管中")
        elif not remote_ok:
            queued = f"，待完成 {s['queued']} 条" if s.get("queued") else ""
            self.remote_state.setText((s["server_control_reason"] or "遥控不可用") + queued)
        elif s.get("remote"):
            queued = f"，待完成 {s['queued']} 条" if s.get("queued") else ""
            self.remote_state.setText(f"遥控中：自动输出已暂停{queued}")
            self.remote_state.setStyleSheet(f"color:{theme.CAUTION};font-weight:bold;")
        else:
            self.remote_state.setText("自动输出中，操车会暂停自动输出" if s["engaged"] else "就绪：点击即可遥控")
            self.remote_state.setStyleSheet(f"color:{theme.MUTED};")
        # 链路中断时车辆可能仍按最后一条指令行驶：急停在任何链路状态下都能按，送不出去就一直重试。
        self.stop_button.setEnabled(True)
        self.reset_button.setEnabled(s["estop_latched"])
        manual = not closing and s["can_control"] and not s["engaged"] and not s["busy"]
        for widget in (self.manual, self.manual_button):
            widget.setEnabled(manual)
        self.status_button.setEnabled(not closing and s["usable"])
        steer = s["steer"]
        self._set_value("gear", GEAR_TEXT[s["gear"]])
        # 链路正常时急停在按下后几十毫秒内发出，这期间只说“正在发送”；“尚未送达”留给链路不通的时候。
        pending = "（正在发送急停）" if s["usable"] else "（急停尚未送达）"
        motion = _motion_text(s)
        if s.get("report_stale"):
            motion = "状态回报已过期"
        elif s.get("reported_age_s") is not None:
            motion += f"（服务端回报 {s['reported_age_s']:.1f} 秒前收到）"
        self._set_value("motion", motion + (pending if s["estop_pending"] else
                                          "（急停锁定）" if s["estop_latched"] else ""))
        self._set_value("throttle", "—" if s["throttle"] is None else str(s["throttle"]))
        brake = "—" if s["brake"] is None else str(s["brake"])
        if s.get("reported_age_s") is not None:
            if s["motion"] == "estop":
                brake = "刹车 B1"
            elif s["brake"] == 0:
                brake = "已松开（0）"
        self._set_value("brake", brake)
        steering = _sent_steer_text(steer, s)
        if s.get("pending_steer") is not None:
            steering += " · 待写入 " + _sent_steer_text(s["pending_steer"], s)
        self._set_value("steer", steering)
        wanted = s["steer_target"]
        absent = "—（没有转向建议，刹车等待）" if s["steer_missing"] else "—（保持上一指令）"
        mode = s["mode_text"]
        reason = s["reason"] or ("视觉建议有效" if s.get("carla_live_vision") and wanted is not None else "—")
        self._set_value("target",
            f"{reason} → {mode}；转向 " + (absent if wanted is None else f"{wanted:+.2f}")
            if s["engaged"] else "—")
        if s['carla_navigation']:
            self._set_value('precision', _visual_suggestion_text(s))
        else:
            self._set_value("precision", steer_detail(s) if s["engaged"] and wanted is not None else "—")
        self._set_value("carla_route", carla_route_text(s))
        self._set_value("carla_measurement", carla_measurement_text(s))
        error = getattr(self, "_auto_error", None)
        if error and error[0] is self.link and time.monotonic() < error[1] and not s["estop_latched"]:
            s = dict(s, note=error[2])
        else:
            self._auto_error = None
        self._set_value("note", s["server_control_reason"] if s["usable"] and not s["can_control"] else s["note"])
        reply = s["last_reply"] if s["usable"] and not s.get("report_stale") and s["last_reply"] else "—"
        if s["usable"] and s.get("brake_pressure_raw") is not None:
            reply += f"\n刹车压力原始值 {s['brake_pressure_raw']}（{s['brake_pressure_age_s']:.1f} 秒前收到）"
        self._set_value("reply", reply)
        self._set_value("count", f"已发 {s['sent']}，失败 {s['failed']}" +
                        (f"；记录：{s['log_path']}" if s["log_path"] else ""))
        self._append_events(s)
        self.status_text.emit(self._summary(s))

    def _set_state(self, text: str, connection: str) -> None:
        self.state_label.setText(text)
        self.state_label.setToolTip(text)
        self.state_label.setStyleSheet(f"color:{CONNECTION_CSS[connection]};font-weight:bold;")

    def _set_value(self, key: str, text: str) -> None:
        self.vals[key].setText(text)
        self.vals[key].setToolTip(text)

    def _append_events(self, snapshot: dict) -> None:
        total, events = snapshot["event_total"], snapshot["events"]
        fresh = min(total - self._shown_events, len(events))
        bar = self.log.verticalScrollBar()
        previous_scroll = bar.value()
        for stamp, kind, command, label, detail in events[len(events) - fresh:] if fresh > 0 else ():
            self.log.appendPlainText("  ".join(part for part in (stamp, f"{kind:4s}", command, label, detail) if part))
        if fresh > 0:
            bar.setValue(bar.maximum() if self.auto_scroll.isChecked() else previous_scroll)
        self._shown_events = total

    @staticmethod
    def _summary(s: dict, *, frame_status: str = '') -> str:
        status, _, expired = _fresh_carla_status(s)

        def with_carla(text: str) -> str:
            if expired:
                return text + " · CARLA 实测过期"
            if status is None:
                return text + (' · 等待 CARLA 实测' if s.get('carla_navigation') else '')
            if frame_status:
                if status.hits or status.block or not status.route_valid or (s.get('carla_navigation') and s['engaged']):
                    text += ' · 最新回包 ' + carla_route_text(s, show_command=False)
                return f'{text} · {frame_status}'
            parts = [text, 'CARLA 实测 ' + _wheel_text(status), _deviation(status, s.get('carla_live_vision'))]
            if status.speed_kmh is not None:
                parts.append(f'{status.speed_kmh:.1f} km/h')
            if status.hits or status.block or s['engaged']:
                parts.append(carla_route_text(s, show_command=False))
            if s['engaged']:
                parts.append(_visual_suggestion_text(s))
            return ' · '.join(parts)

        if not s["usable"]:
            return with_carla(f"车辆：{s['connection_text']}" +
                              ("，急停尚未送达" if s["estop_pending"] else ""))
        mode = "演练" if s["dry_run"] else "实发"
        if s["estop_pending"]:
            return with_carla(f"车辆（{mode}）：正在发送急停")
        if s["estop_latched"]:
            return with_carla(f"车辆（{mode}）：急停锁定")
        if not s["can_control"] or (not s["engaged"] and not s.get('remote')):
            label = s["server_control_reason"] if not s["can_control"] else "已连接，自动输出关闭"
            if s.get("reported_age_s") is None:
                return with_carla(f"车辆（{mode}）：{label}")
            if s.get("human_takeover"):
                action = "人工接管"
            elif s.get("server_upper_enabled") is False:
                action = "车载服务端未开启上位机控制权限"
            else:
                action = "本机遥控" if not s["can_control"] else "已连接，自动输出关闭"
        else:
            action = '自动输出' if s['engaged'] else '遥控中，自动输出已暂停'
        if s.get("report_stale"):
            return f"车辆（{mode}）{action}：状态回报已过期"
        steer = s["steer"]
        motion = "刹车 B1" if s["motion"] == "estop" and s.get("reported_age_s") is not None else _motion_text(s)
        parts = [GEAR_TEXT[s["gear"]], motion]
        if s["throttle"] is not None:
            parts.append(f"Y{s['throttle']}")
        if steer is not None and status is None and not expired and not s.get('carla_navigation'):
            parts.append("回正" if steer == 0 else f"{'左' if steer > 0 else '右'}{abs(steer)}")
        if s["motion"] != "estop" and s["brake"] is not None and s.get("reported_age_s") is not None:
            parts.append("松刹车" if s["brake"] == 0 else f"刹车 {s['brake']}")
        return with_carla(f"车辆（{mode}）{action}：" + " · ".join(parts))
