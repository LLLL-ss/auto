"""车辆接入窗口：链路设置、连接、自动输出开关、急停、已发指令状态与记录。

窗口本身不做网络收发：指令由 VehicleLink 的后台线程发送，这里定时读取快照刷新显示。
"""
from __future__ import annotations

import time

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QKeySequence
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                             QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                             QShortcut, QSpinBox, QVBoxLayout, QWidget)

from ..config import resolve_path
from ..vehicle.link import VehicleLink
from ..vehicle.transport import KIND_TEXT, describe_link

GEAR_TEXT = {"?": "未知", "N": "空挡", "D": "前进挡", "R": "倒挡"}
MOTION_TEXT = {"unknown": "未知", "braked": "刹车", "rolling": "行驶", "estop": "急刹停车"}


def steer_detail(s: dict) -> str:
    """“画面目标”里的转向（v0.34.0）：连续期望值，取整后的目标与已发出的数值，换算前的方向盘角。
    例：+2.37 → 目标 +2 / 已发 +2（差 +0.37）；方向盘 +35.6°。窗口里单独一行“转向数值”，“画面目标”的文字不变。
    snapshot 里没有这些字段时只写连续期望值。"""
    wanted = s["steer_target"]
    text = f"{wanted:+.2f}"
    goal, sent, limit = s.get("steer_goal"), s.get("steer"), s.get("steer_limit")
    if goal is None:
        return text
    limited = wanted if limit is None else max(-limit, min(limit, wanted))
    text += f" → 目标 {goal:+d}" + ("" if sent is None else f" / 已发 {sent:+d}")
    if sent is not None:
        text += f"（差 {limited - sent:+.2f}）"
    angle = s.get("steer_wheel_deg")
    return text + ("" if angle is None else f"；方向盘 {angle:+.1f}°")
CONNECTION_CSS = {"online": "#1a7f37", "sent": "#1a7f37", "dry_run": "#9a6700", "checking": "#57606a",
                  "idle": "#57606a", "no_vehicle": "#cf222e", "unreachable": "#cf222e", "lost": "#cf222e"}
CLOSE_TIMEOUT_S = 4.
# 实测（2026-12-02）：yunweb.exe 装有全局键盘钩子，方向键和小键盘在任何窗口里按下都会被它发给编号 255 的车辆。
RELAY_CAUTION = ("注意：yunweb.exe 会监听整台电脑的键盘。车辆在中继注册后，在运行 yunweb.exe 的电脑上按方向键或小键盘，"
                 "它会自己向车辆发转向、油门指令（与本软件无关，本软件的 ←/→ 跳转键也会触发）。连接期间请用鼠标操作。")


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
        self.auto_id = QLineEdit(str(link["auto_id"]))
        self.auto_id.setToolTip("yunweb 中继里车辆注册的编号，对应地址中的 /AutoID:编号/")
        self.dry_run = QCheckBox("演练模式：只记录指令，不向网络发送")
        self.dry_run.setChecked(bool(link["dry_run"]))
        form.addRow("发送方式", self.kind)
        form.addRow("主机", self.host)
        form.addRow("端口", self.port)
        form.addRow("车辆编号 AutoID", self.auto_id)
        form.addRow(self.dry_run)
        self.units = QDoubleSpinBox()
        self.units.setRange(.01, 30.)
        self.units.setDecimals(2)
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
        self.cruise, self.slow = QSpinBox(), QSpinBox()
        for box, key in ((self.cruise, "cruise"), (self.slow, "slow")):
            box.setRange(int(gas["floor"]), int(gas["released"]))
            box.setValue(int(gas[key]))
            box.setToolTip("AT+Yn 的数值：越小油门越大")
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

    def _sync(self) -> None:
        self.auto_id.setEnabled(self.kind.currentData() == "http_relay")

    def values(self) -> dict:
        auto_id = self.auto_id.text().strip()
        return {"enabled": self.show_on_start.isChecked(),
                "transport": {"kind": self.kind.currentData(), "host": self.host.text().strip(),
                              "port": self.port.value(), "auto_id": int(auto_id) if auto_id.isdigit() else auto_id,
                              "dry_run": self.dry_run.isChecked()},
                "steering": {"units_per_front_wheel_deg": self.units.value(), "max_units": self.max_units.value(),
                             "invert": self.invert.isChecked()},
                "throttle": {"cruise": self.cruise.value(), "slow": self.slow.value()},
                "timing": {"status_interval_s": round(self.status_interval.value(), 1)}}


class VehicleWindow(QWidget):
    """独立工具窗口；主窗口把每帧结果交给 on_frame()（并说明是否正在播放），关闭软件时调用 shutdown()。"""
    status_text = pyqtSignal(str)

    def __init__(self, cfg: dict, save_settings=None, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("车辆接入（AT 协议）")
        self.cfg, self.save_settings = cfg, save_settings
        self.link: VehicleLink | None = None
        self._shown_events = 0
        self._closing_deadline: float | None = None
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        self.link_label = QLabel()
        self.link_label.setWordWrap(True)
        self.settings_button = QPushButton("设置…")
        self.settings_button.clicked.connect(self.choose_settings)
        row.addWidget(self.link_label, 1)
        row.addWidget(self.settings_button)
        root.addLayout(row)
        self.relay_caution = QLabel(RELAY_CAUTION)
        self.relay_caution.setWordWrap(True)
        self.relay_caution.setStyleSheet("background:#fff8c5;color:#3d2e00;border:1px solid #d4a72c;padding:6px;")
        root.addWidget(self.relay_caution)
        row = QHBoxLayout()
        self.connect_button = QPushButton("连接")
        self.connect_button.clicked.connect(self.connect_link)
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.clicked.connect(self.disconnect_link)
        self.state_label = QLabel("未连接")
        self.state_label.setWordWrap(True)
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        row.addWidget(self.state_label, 1)
        root.addLayout(row)
        row = QHBoxLayout()
        self.auto_button = QPushButton("开启自动输出")
        self.auto_button.setCheckable(True)
        self.auto_button.setToolTip("开启后按画面的方向盘建议转角和行驶建议向车辆发指令；"
                                    "暂停、播放结束或画面没有转向建议 1 秒后自动刹车，画面车速为 0 时立即刹车")
        self.auto_button.clicked.connect(self._toggle_auto)
        self.stop_button = QPushButton("急停 AT+B1 (Esc)")
        self.stop_button.setStyleSheet("QPushButton{background:#cf222e;color:white;font-weight:bold;padding:6px 12px;}"
                                       "QPushButton:disabled{background:#d0a0a3;}")
        self.stop_button.clicked.connect(self.emergency_stop)
        self.reset_button = QPushButton("解除急停")
        self.reset_button.clicked.connect(self._reset_emergency)
        for widget in (self.auto_button, self.stop_button, self.reset_button):
            row.addWidget(widget)
        root.addLayout(row)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.vals = {}
        for i, (key, name) in enumerate((("gear", "挡位"), ("motion", "状态"), ("throttle", "油门 AT+Y"),
                                         ("brake", "刹车 AT+X"), ("steer", "转向"), ("target", "画面目标"),
                                         ("precision", "转向数值"),
                                         ("note", "当前动作"), ("reply", "车辆回传"), ("count", "指令计数"))):
            grid.addWidget(QLabel(name), i, 0, Qt.AlignTop)
            value = QLabel("—")
            value.setWordWrap(True)
            grid.addWidget(value, i, 1)
            self.vals[key] = value
        root.addLayout(grid)
        root.addWidget(self._build_remote())
        caption = QLabel("以上挡位、油门、刹车、转向是已发出指令对应的状态，不是车辆实测。")
        caption.setWordWrap(True)
        caption.setStyleSheet("color:#57606a;")
        root.addWidget(caption)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFont(QFont("Consolas", 9))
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
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.emergency_stop)
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.refresh)
        self.resize(480, 760)
        self.refresh()

    # ------------------------------------------------------------------ 遥控器
    REMOTE_BUTTONS = (
        (("drive", "前进挡 D"), ("neutral", "空挡 N"), ("reverse", "倒挡 R"), ("start", "起步 C200")),
        (("faster", "加油 ▲"), ("slower", "减油 ▼"), ("release", "松油门"), ("brake", "刹车"), ("tap", "点刹")),
        (("left", "◀ 向左"), ("center", "回正"), ("right", "向右 ▶"), ("status", "查询状态")),
    )
    REMOTE_TIPS = {"drive": "挂前进挡（不在空挡时先回空挡，间隔 0.6 秒）", "reverse": "挂倒挡（先回空挡）",
                   "neutral": "挂空挡", "start": "起步：松刹车，油门 200（先挂好挡）",
                   "faster": "油门数值减 10（数值越小油门越大，不低于配置的 floor）", "slower": "油门数值加 10",
                   "release": "松开油门 AT+Y254", "brake": "松油门并刹车（刹车数值同“停车等待”）",
                   "tap": "减速点刹 AT+B250", "left": "向左多打一级（每级同自动输出的 step_units）",
                   "right": "向右多打一级", "center": "方向回正", "status": "发 AT+STA 读取车辆状态"}

    def _build_remote(self) -> QWidget:
        """本机遥控器：鼠标点击控制车辆。点任何一个按钮都先暂停自动输出（不走停车序列，车辆保持当前状态）。
        不设键盘快捷键：yunweb.exe 会全局截获方向键，而且误触键盘不该让车动。"""
        box = QWidget()
        box.setObjectName("remoteBox")
        box.setStyleSheet("#remoteBox{border:1px solid #8c959f;border-radius:4px;}")
        layout = QVBoxLayout(box)
        head = QHBoxLayout()
        title = QLabel("遥控器")
        title.setStyleSheet("font-weight:bold;")
        self.remote_state = QLabel("连接后可用")
        self.remote_state.setWordWrap(True)
        head.addWidget(title)
        head.addWidget(self.remote_state, 1)
        layout.addLayout(head)
        self.remote_buttons = {}
        for row in self.REMOTE_BUTTONS:
            line = QHBoxLayout()
            for action, text in row:
                button = QPushButton(text)
                button.setToolTip(self.REMOTE_TIPS[action] + "。点击即暂停自动输出、改由遥控。")
                button.setFocusPolicy(Qt.NoFocus)        # 不留焦点：空格 / 回车不会重复触发
                button.clicked.connect(lambda _=False, a=action: self.remote_action(a))
                line.addWidget(button)
                self.remote_buttons[action] = button
            layout.addLayout(line)
        hint = QLabel("点击任一按钮即暂停自动输出（车辆不停车，按你点的指令走）；要恢复自动驾驶，点“开启自动输出”，"
                      "车辆会先刹车、重新挂挡起步。急停用上面的红色按钮或 Esc。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#57606a;")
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
        """新配置只在下次连接时生效；已连接的链路保持原设置。"""
        self.cfg = cfg
        self.refresh()

    def on_frame(self, result, live: bool = True) -> None:
        """live=False：这一帧是暂停时显示的（逐帧移动、跳转后停住），车辆刹车等待。"""
        if self.link is not None and self._closing_deadline is None:
            self.link.update(result, live)

    def hold(self, reason: str) -> None:
        """暂停播放、开始拖动进度条：车辆立即刹车等待，不等看门狗。"""
        if self.link is not None and self._closing_deadline is None:
            self.link.hold(reason)

    def emergency_stop(self) -> None:
        if self.link is not None:
            self.link.emergency_stop()
            self.refresh()

    def stop_after_error(self) -> bool:
        """软件内部出错时调用，可在任何线程：自动输出开着就关闭它，车辆停车并挂空挡。返回是否关闭了。"""
        link = self.link
        if link is None or not link.snapshot()["engaged"]:
            return False
        link.set_auto(False, "软件内部出错")
        return True

    def shutdown(self) -> None:
        """关闭软件时调用：停车、挂空挡并断开，最多等待 CLOSE_TIMEOUT_S。"""
        self.timer.stop()
        if self.link is not None:
            self.link.close(CLOSE_TIMEOUT_S)
            self.link = None
        self._closing_deadline = None

    # ------------------------------------------------------------------ 操作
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

    def connect_link(self) -> None:
        if self.link is None:
            try:
                self.link = VehicleLink(self.cfg, log_dir=resolve_path(self.options["log"]["dir"]))
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "车辆接入", str(exc))
                return
            self._shown_events = 0
        self._closing_deadline = None
        self.link.connect()
        self.timer.start()
        self.refresh()

    def disconnect_link(self) -> None:
        """先让状态机停车并挂空挡，完成或超时后由 refresh() 断开；不阻塞界面。"""
        if self.link is None or self._closing_deadline is not None:
            return
        try:
            self.link.set_auto(False)
        except RuntimeError:
            pass
        self._closing_deadline = time.monotonic() + CLOSE_TIMEOUT_S
        self.refresh()

    def _toggle_auto(self, checked: bool) -> None:
        if self.link is None:
            self.auto_button.setChecked(False)
            return
        try:
            self.link.set_auto(checked)
        except RuntimeError as exc:
            self.auto_button.setChecked(False)
            QMessageBox.warning(self, "自动输出", str(exc))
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
        active = self.options if self.link is None else self.link.options
        self.relay_caution.setVisible(active["transport"]["kind"] == "http_relay")
        if self.link is None:
            self.link_label.setText(describe_link(self.options["transport"]))
            self._set_state("未连接", "idle")
            for widget in (self.disconnect_button, self.auto_button, self.stop_button, self.reset_button,
                           self.manual, self.manual_button, self.status_button):
                widget.setEnabled(False)
            self.connect_button.setEnabled(True)
            self.settings_button.setEnabled(True)
            self.auto_button.setChecked(False)
            for button in self.remote_buttons.values():
                button.setEnabled(False)
            self.remote_state.setText("连接后可用")
            self.remote_state.setStyleSheet("color:#57606a;")
            self.status_text.emit("")
            return
        s = self.link.snapshot()
        closing = self._closing_deadline is not None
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
        text = s["connection_text"] + (f"：{s['error']}" if s["error"] and not s["usable"] else "")
        self._set_state("正在停车并断开…" if closing else text, s["connection"])
        self.settings_button.setEnabled(False)
        self.connect_button.setEnabled(not closing and not s["usable"] and s["connection"] != "checking")
        self.disconnect_button.setEnabled(not closing)
        self.auto_button.setEnabled(not closing and s["usable"] and not s["estop_latched"])
        self.auto_button.setChecked(s["engaged"])
        self.auto_button.setText("自动输出中（点击关闭）" if s["engaged"] else
                                 "开启自动输出（结束遥控）" if s.get("remote") else "开启自动输出")
        remote_ok = not closing and s["usable"]
        for button in self.remote_buttons.values():
            button.setEnabled(remote_ok)
        if s.get("remote"):
            queued = f"，待发 {s['queued']} 条" if s.get("queued") else ""
            self.remote_state.setText(f"遥控中：自动输出已暂停{queued}")
            self.remote_state.setStyleSheet("color:#9a6700;font-weight:bold;")
        else:
            self.remote_state.setText("自动输出中：点任一按钮即暂停并接管" if s["engaged"] else "就绪：点击即可遥控")
            self.remote_state.setStyleSheet("color:#57606a;")
        # 链路中断时车辆可能仍按最后一条指令行驶：急停在任何链路状态下都能按，送不出去就一直重试。
        self.stop_button.setEnabled(True)
        self.reset_button.setEnabled(s["estop_latched"])
        manual = not closing and s["usable"] and not s["engaged"] and not s["busy"]
        for widget in (self.manual, self.manual_button):
            widget.setEnabled(manual)
        self.status_button.setEnabled(not closing and s["usable"])
        steer = s["steer"]
        self.vals["gear"].setText(GEAR_TEXT[s["gear"]])
        # 链路正常时急停在按下后几十毫秒内发出，这期间只说“正在发送”；“尚未送达”留给链路不通的时候。
        pending = "（正在发送急停）" if s["usable"] else "（急停尚未送达）"
        self.vals["motion"].setText(MOTION_TEXT[s["motion"]] + (pending if s["estop_pending"] else
                                                                "（急停锁定）" if s["estop_latched"] else ""))
        self.vals["throttle"].setText("—" if s["throttle"] is None else str(s["throttle"]))
        self.vals["brake"].setText("—" if s["brake"] is None else str(s["brake"]))
        self.vals["steer"].setText("—" if steer is None else "回正" if steer == 0 else
                                   f"向{'左' if steer > 0 else '右'} {abs(steer)}")
        wanted = s["steer_target"]
        absent = "—（没有转向建议，刹车等待）" if s["steer_missing"] else "—（保持上一指令）"
        self.vals["target"].setText(
            f"{s['reason'] or '—'} → {s['mode_text']}；转向 " + (absent if wanted is None else f"{wanted:+.2f}")
            if s["engaged"] else "—")
        self.vals["precision"].setText(steer_detail(s) if s["engaged"] and wanted is not None else "—")
        self.vals["note"].setText(s["note"])
        self.vals["reply"].setText(s["last_reply"] or "—")
        self.vals["count"].setText(f"已发 {s['sent']}，失败 {s['failed']}" +
                                   (f"；记录：{s['log_path']}" if s["log_path"] else ""))
        self._append_events(s)
        self.status_text.emit(self._summary(s))

    def _set_state(self, text: str, connection: str) -> None:
        self.state_label.setText(text)
        self.state_label.setStyleSheet(f"color:{CONNECTION_CSS[connection]};font-weight:bold;")

    def _append_events(self, snapshot: dict) -> None:
        total, events = snapshot["event_total"], snapshot["events"]
        fresh = min(total - self._shown_events, len(events))
        for stamp, kind, command, label, detail in events[len(events) - fresh:] if fresh > 0 else ():
            self.log.appendPlainText("  ".join(part for part in (stamp, f"{kind:4s}", command, label, detail) if part))
        self._shown_events = total

    @staticmethod
    def _summary(s: dict) -> str:
        if not s["usable"]:
            return f"车辆：{s['connection_text']}" + ("，急停尚未送达" if s["estop_pending"] else "")
        mode = "演练" if s["dry_run"] else "实发"
        if s["estop_pending"]:
            return f"车辆（{mode}）：正在发送急停"
        if s["estop_latched"]:
            return f"车辆（{mode}）：急停锁定"
        if not s["engaged"] and s.get("remote"):
            steer = s["steer"]
            parts = [GEAR_TEXT[s["gear"]], MOTION_TEXT[s["motion"]]]
            if s["throttle"] is not None:
                parts.append(f"Y{s['throttle']}")
            if steer is not None:
                parts.append("回正" if steer == 0 else f"{'左' if steer > 0 else '右'}{abs(steer)}")
            return f"车辆（{mode}）遥控中，自动输出已暂停：" + " · ".join(parts)
        if not s["engaged"]:
            return f"车辆（{mode}）：已连接，自动输出关闭"
        steer = s["steer"]
        parts = [GEAR_TEXT[s["gear"]], MOTION_TEXT[s["motion"]]]
        if s["throttle"] is not None:
            parts.append(f"Y{s['throttle']}")
        if steer is not None:
            parts.append("回正" if steer == 0 else f"{'左' if steer > 0 else '右'}{abs(steer)}")
        return f"车辆（{mode}）自动输出：" + " · ".join(parts)
