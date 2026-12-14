"""主窗口：视频画面 + 信息栏 + 角度曲线 + 播放控制 + 图层开关 + 导出。"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

from PyQt5.QtCore import QPoint, Qt, QTimer
from PyQt5.QtWidgets import (QAction, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QInputDialog,
                             QMainWindow, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSizePolicy,
                             QSplitter, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ..carla_session import CAMERA_URL
from ..config import (carla_live_vehicle, load_config, save_live_settings, save_reference_scale, save_steering_wheel_settings,
                      save_vehicle_settings)
from ..live import describe_source, is_live, live_path, parse_source
from ..types import turn_label
from ..viz.render import DEFAULT_LAYERS, LAYERS
from .carla_maps import CarlaMaps
from .export_dialog import ExportDialog, ExportWorker
from .live_dialog import LiveDialog
from . import theme
from .panel import InfoPanel
from .seek import SeekPreviewWorker, SeekSlider
from .vehicle_panel import VehicleWindow
from .widgets import AnglePlot, FlowLayout, VideoView
from .worker import PlaybackWorker

ANGLE_HELP = """<b>方向盘建议转角（单位：度）</b><br><br>
左转为正、右转为负。界面、曲线与标注视频使用同一角度。<br>
导入传感器/CAN日志后，优先显示与视频时间对齐的方向盘转角；日志缺失或过期时留空，不冒充实测。<br>
没有日志时，默认从本帧路面支持的可见道路走廊选择预瞄目标(x前、y左)：
方向盘建议角 = atan(轴距 × 2y/(x²+y²)) × 转向比。完整车宽及余量需落在当前连续路面内。<br><br>
默认轴距2.7米、转向比15:1，是家用车参考参数；相机到后轴的偏移未经标定，建议不是该车实测角。
可在“设置 → 方向盘参数…”填写车辆参数，或导入转角CSV。停车、极低速或道路依据不足时显示“—”。<br>
蓝色带表示当前可见道路引导范围，不外推镜头下方不可见段。
按当前车速和偏航计算的未来3秒位移在侧栏及CSV中独立保留，与道路引导范围不同。<br>
两位小数只表示显示分辨率。兼容运动估计模式及历史车头偏转在CSV中按来源独立记录。<br>
软件默认只对录像做离线分析。只有在“车辆 → 车辆接入面板”中连接并开启自动输出后，
才按建议转角和行驶建议向实验车或模拟车发送 AT 指令；指令数值的换算未经实车标定。"""
SPEEDS = [("0.25×", 0.25), ("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("4×", 4.0), ("最快", 0.0)]


class MainWindow(QMainWindow):
    def __init__(self, cfg_path: str | None = None):
        super().__init__()
        self.setWindowTitle("乡村物流车辆行车视频 · 车辆转向角度（离线分析）")
        self.cfg_path, self.cfg = cfg_path, load_config(cfg_path)
        self.worker = self.exporter = None
        self.meta, self.user_seeking = None, False
        self._loading, self._closing = False, False
        self.autoplay_live = False
        self._pending_path = None
        self._export_close_connected = False
        self._previewer = None
        self._preview_token = 0
        self._preview_frame = None
        self._seek_target = None
        self._resume_after_seek = False
        self._hover_position = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(40)
        self._preview_timer.timeout.connect(self._dispatch_preview)
        # 实时画面选项 = 当前配置的 live 段 + 本次会话里明确选择的值（对话框、命令行、设定车速框）。
        # 分开保存：加载配置后用新配置重建，明确选择的值仍然保留。
        self._live_overrides: dict = {}
        self._live_options: dict = {}
        self._rebuild_live_options()
        self._build_menu()
        self._build_ui()
        # Not owned by this window, so it can sit beside or behind the video instead of always covering it.
        self.vehicle = VehicleWindow(self.cfg, self._save_vehicle_settings)
        self.live_throttle.setDefaultAction(self.vehicle.throttle_action)
        self.vehicle.status_text.connect(self._on_vehicle_status)
        # availableGeometry is in Qt logical pixels and excludes the taskbar.
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, int(screen.width() * 0.97)), min(1000, int(screen.height() * 0.96)))
        if self.cfg["vehicle"]["enabled"]:
            # Shown beside the main window at start; connecting is still a manual step.
            self.vehicle.move(max(screen.left(), screen.right() - self.vehicle.width() - 24), screen.top() + 60)
            self.vehicle.setAttribute(Qt.WA_ShowWithoutActivating, True)
            QTimer.singleShot(0, self.vehicle.show)

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("文件")
        for text, key, fn in (("打开视频…", "Ctrl+O", self.choose_video),
                              ("打开实时画面（摄像头 / 视频流）…", "Ctrl+K", self.choose_live),
                              ("加载配置…", None, self.choose_config),
                              ("导出…", "Ctrl+E", self.export), ("退出", "Ctrl+Q", self.close)):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
            if text == "导出…":
                self.export_action = a
                a.setEnabled(False)
        settings = self.menuBar().addMenu("设置")
        self.reference_action = QAction("参考距离比例…", self)
        self.reference_action.triggered.connect(self.choose_reference_scale)
        settings.addAction(self.reference_action)
        self.steering_parameters_action = QAction("方向盘参数…", self)
        self.steering_parameters_action.triggered.connect(self.choose_steering_parameters)
        settings.addAction(self.steering_parameters_action)
        self.steering_csv_action = QAction("导入方向盘转角CSV…", self)
        self.steering_csv_action.triggered.connect(self.choose_steering_csv)
        settings.addAction(self.steering_csv_action)
        self.clear_steering_csv_action = QAction("清除转角CSV，使用走廊转角建议", self)
        self.clear_steering_csv_action.triggered.connect(self.clear_steering_csv)
        settings.addAction(self.clear_steering_csv_action)
        vehicle = self.menuBar().addMenu("车辆")
        self.vehicle_window_action = QAction("车辆接入面板…", self)
        self.vehicle_window_action.setShortcut("Ctrl+L")
        self.vehicle_window_action.triggered.connect(self.show_vehicle_window)
        vehicle.addAction(self.vehicle_window_action)
        self.remote_action = QAction("遥控器（点击控制车辆，暂停自动输出）…", self)
        self.remote_action.triggered.connect(self.show_vehicle_window)
        vehicle.addAction(self.remote_action)
        self.vehicle_stop_action = QAction("急停（AT+B1）", self)
        self.vehicle_stop_action.setShortcut(Qt.Key_Escape)
        self.vehicle_stop_action.triggered.connect(lambda: self.vehicle.emergency_stop())
        vehicle.addAction(self.vehicle_stop_action)
        h = self.menuBar().addMenu("帮助")
        a = QAction("角度定义与说明", self)
        a.triggered.connect(lambda: QMessageBox.information(self, "角度定义", ANGLE_HELP))
        h.addAction(a)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralArea")
        v = QVBoxLayout(root)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        self.content_splitter = QSplitter(Qt.Horizontal)
        self.view = VideoView()
        self.panel = InfoPanel()
        self.panel_scroll = QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.panel_scroll.setMinimumWidth(290)
        self.panel_scroll.setMaximumWidth(360)
        self.panel_scroll.setStyleSheet(f"QScrollArea{{border:0;background:{theme.BG};}}")
        self.panel_scroll.setWidget(self.panel)
        self.content_splitter.addWidget(self.view)
        self.content_splitter.addWidget(self.panel_scroll)
        self.content_splitter.setChildrenCollapsible(False)
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 0)
        self.content_splitter.setSizes([1000, 360])
        self.plot = AnglePlot(float(self.cfg["gui"]["plot_window_s"]))
        self.angle_tabs = QTabWidget()
        self.angle_tabs.addTab(self.plot, "方向盘转角")
        self.chart_splitter = QSplitter(Qt.Vertical)
        self.chart_splitter.setChildrenCollapsible(False)
        self.chart_splitter.addWidget(self.content_splitter)
        self.chart_splitter.addWidget(self.angle_tabs)
        self.chart_splitter.setStretchFactor(0, 9)
        self.chart_splitter.setStretchFactor(1, 1)
        self.chart_splitter.setSizes([720, 90])
        v.addWidget(self.chart_splitter, 1)
        # Playback and layers stay outside the flexible content area.
        self.controls = QWidget()
        self.controls.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        controls_layout = QVBoxLayout(self.controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(4)
        ctl = QHBoxLayout()
        self.btn_play = QPushButton("播放 (空格)")
        self.btn_play.setObjectName("primaryButton")
        self.btn_play.clicked.connect(lambda: self._send("toggle"))
        jump = float(self.cfg.get("gui", {}).get("jump_seconds", 2.))
        b_prev, b_next = QPushButton(f"◀ 上{jump:g}秒"), QPushButton(f"下{jump:g}秒 ▶")
        b_prev.setToolTip(f"后退{jump:g}秒（←）；逐帧：Shift+←")
        b_next.setToolTip(f"前进{jump:g}秒（→）；逐帧：Shift+→")
        b_prev.clicked.connect(lambda: self._send("jump", -jump))
        b_next.clicked.connect(lambda: self._send("jump", jump))
        self.btn_prev, self.btn_next = b_prev, b_next
        self.slider = SeekSlider()
        self.slider.sliderPressed.connect(self._seek_started)
        self.slider.sliderMoved.connect(self._seek_moved)
        self.slider.sliderReleased.connect(self._seek_released)
        self.slider.keyboard_seek.connect(self._seek_keyboard)
        self.slider.hovered.connect(self._seek_hovered)
        self.slider.hover_left.connect(self._seek_hover_left)
        self.seek_hint = QLabel(self)
        self.seek_hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.seek_hint.setStyleSheet(
            "background:#fff7cc;color:#171717;border:1px solid #8b835f;"
            "border-radius:3px;padding:5px 8px;")
        self.seek_hint.hide()
        self.time_label = QLabel("00:00 / 00:00")
        seek = QHBoxLayout()
        seek.addWidget(self.slider, 1)
        seek.addWidget(self.time_label)
        controls_layout.addLayout(seek)
        self.speed = QComboBox()
        for name, _ in SPEEDS:
            self.speed.addItem(name)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(lambda i: self._send("speed", SPEEDS[i][1]))
        b_exp = QPushButton("导出…")
        b_exp.clicked.connect(self.export)
        self.btn_export = b_exp
        # 实时模式：没有录像的 OSD 车速，由操作员按仪表设定，途中随时可改（0 = 停车等待）。
        self.live_speed_label = QLabel("设定车速")
        self.live_speed = QDoubleSpinBox()
        self.live_speed.setRange(0., 120.)   # 与 SpeedSource.set_live_kmh 的有效范围一致，显示值 = 实际使用值
        self.live_speed.setDecimals(0)
        self.live_speed.setSuffix(" km/h")
        self.live_speed.setKeyboardTracking(False)
        self.live_speed.setToolTip("实时画面没有 OSD 车速：按车辆仪表填当前车速。0 = 停车等待；"
                                   "低于约 3 km/h 不给转向建议")
        self.live_speed.valueChanged.connect(self._live_speed_changed)
        self.live_speed_label.hide()
        self.live_speed.hide()
        self.live_throttle = QToolButton()
        self.live_throttle.hide()
        self.carla_maps = CarlaMaps()
        self.carla_maps.apply.clicked.connect(self._change_scene)
        self._scene_timer = QTimer(self)
        self._scene_timer.setInterval(160)
        self._scene_timer.timeout.connect(self._poll_scene)
        self._scene_id = None
        self.speed_label = QLabel('倍速')
        for w in (self.btn_play, b_prev, b_next, self.carla_maps):
            ctl.addWidget(w)
        ctl.addStretch(1)
        for w in (self.live_speed_label, self.live_speed, self.live_throttle, self.speed_label, self.speed, b_exp):
            ctl.addWidget(w)
        controls_layout.addLayout(ctl)
        self.layer_controls = QWidget()
        lay = FlowLayout(self.layer_controls, spacing=10)
        lay.addWidget(QLabel("图层："))
        self.layer_boxes = {}
        for k, name in LAYERS.items():
            cb = QCheckBox(name)
            cb.setChecked(DEFAULT_LAYERS[k] and k != "bev")
            cb.toggled.connect(lambda on, key=k: self._send("layers", {key: on}))
            lay.addWidget(cb)
            self.layer_boxes[k] = cb
        controls_layout.addWidget(self.layer_controls)
        v.addWidget(self.controls)
        self.setCentralWidget(root)
        for key, fn in ((Qt.Key_Space, lambda: self._send("toggle")), (Qt.Key_Left, lambda: self._send("jump", -jump)),
                        (Qt.Key_Right, lambda: self._send("jump", jump)),
                        (Qt.SHIFT | Qt.Key_Left, lambda: self._send("step", -1)),
                        (Qt.SHIFT | Qt.Key_Right, lambda: self._send("step", 1))):
            a = QAction(self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            self.addAction(a)
        self.vehicle_status = QLabel("")
        self._carla_frame_status = ''
        self.vehicle_status.setStyleSheet("font-weight:bold;padding:0 8px;")
        self.vehicle_status.hide()
        self.statusBar().addPermanentWidget(self.vehicle_status)
        self.statusBar().showMessage("请打开视频")
        self.controls.setEnabled(False)
        self.setStyleSheet(theme.WINDOW_QSS)

    def _send(self, *cmd) -> None:
        if self.worker and self.meta and not self._loading and not self._closing:
            if self._is_live() and (cmd[0] in ("jump", "seek", "speed") or (cmd[0] == "step" and cmd[1] < 0)):
                # 实时画面不能跳转、后退、倍速：方向键 / Shift+← 不能悄悄暂停分析而按钮仍显示“暂停”。
                return
            # 暂停之后不再有新帧：车辆在这里就改为刹车等待，不靠看门狗（v0.32.6 及以前要等 watchdog_s）。
            if cmd[0] in ("pause", "step") or (cmd[0] == "toggle" and self.worker.playing):
                self.vehicle.hold("拖动进度条" if self.user_seeking else "播放暂停")
            self.worker.send(*cmd)

    # ---------------------------------------------------------------- 车辆接入
    def show_vehicle_window(self) -> None:
        self.vehicle.show()
        self.vehicle.raise_()
        self.vehicle.activateWindow()

    def _on_vehicle_status(self, text: str) -> None:
        if self.worker and carla_live_vehicle(self.cfg['vehicle']):
            self.worker.carla_link = self.vehicle.link
        tooltip = text
        if self._carla_frame_status:
            if self.vehicle.link is None:
                text = tooltip = 'CARLA 已断开'
            else:
                tooltip = '最新回包与控制状态\n' + text
                text = self.vehicle._summary(self.vehicle.link.snapshot(), frame_status=self._carla_frame_status)
        self.vehicle_status.setText(text)
        self.vehicle_status.setToolTip(tooltip)
        self.vehicle_status.setVisible(bool(text))

    def _save_vehicle_settings(self, values: dict) -> None:
        if set(values) == {'throttle'}:
            link = self.vehicle.link
            if link is not None:
                if link.options != self.cfg['vehicle']:
                    raise RuntimeError('当前连接与所选配置不同，请断开后再调整。')
                link.configure_throttle(values['throttle'], lambda v: save_vehicle_settings(v, self.cfg_path))
            else:
                save_vehicle_settings(values, self.cfg_path)
            self.cfg['vehicle']['throttle'].update(values['throttle'])
            self.vehicle.set_config(self.cfg)
            self.statusBar().showMessage(f"最低油门 {values['throttle']['floor']} 已保存并应用", 5000)
            return
        save_vehicle_settings(values, self.cfg_path)
        self.cfg["vehicle"] = load_config(self.cfg_path)["vehicle"]
        self.vehicle.set_config(self.cfg)
        self.statusBar().showMessage("车辆接入设置已保存；下次连接时生效")

    def choose_video(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "打开行车视频", "", "视频 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        if p:
            self.open_video(p)

    def choose_live(self) -> None:
        dlg = LiveDialog(self._live_options, self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self._live_overrides = dlg.values()
        self._rebuild_live_options()
        try:
            save_live_settings(self._live_overrides)
        except OSError as exc:
            self.statusBar().showMessage(f"实时画面设置未能保存：{exc}")
        self.open_video(live_path(self._live_options["source"]))

    def _rebuild_live_options(self) -> None:
        base = {k: v for k, v in (self.cfg.get("live") or {}).items() if k != "active"}
        self._live_options = {**base, **self._live_overrides}

    def _is_live(self) -> bool:
        return bool(self.meta and self.meta.get("live"))

    @staticmethod
    def _display_name(path: str) -> str:
        if is_live(path):
            try:
                return f"实时画面 · {describe_source(parse_source(path))}"
            except ValueError:
                return "实时画面"
        return Path(path).name

    def _live_speed_changed(self, value: float) -> None:
        self._live_overrides["speed_kmh"] = self._live_options["speed_kmh"] = float(value)
        if self._is_live():
            self._send("live_speed", float(value))

    def _change_scene(self):
        bar = self.carla_maps
        if (self._closing or self._loading or self._scene_timer.isActive() or not bar.isVisible()
                or not bar.apply.isEnabled() or not self.worker or self.worker.path != live_path(CAMERA_URL)
                or not carla_live_vehicle(self.cfg['vehicle'])):
            return
        self._scene_id = None
        self._scene_deadline = time.monotonic() + 300
        self._scene_timer.start()
        self.controls.setEnabled(False)
        self.menuBar().setEnabled(False)
        self.vehicle.setEnabled(False)
        self._carla_frame_status = ''
        self.vehicle.disconnect_link()
        self.view.show_loading(f'正在切换至 {bar.selection()[0]}')
        self.view.set_loading_status('正在停车、断开旧相机…')
        self.statusBar().showMessage('切换完成后需手动开启自动输出')
        self.worker.stop()

    def _poll_scene(self):
        # The old vehicle link parks asynchronously. Keep servicing Qt and ignore old
        # frames until both it and the old camera worker have completely finished.
        bar = self.carla_maps
        try:
            if time.monotonic() > self._scene_deadline:
                raise TimeoutError('等待仿真切换超时，请检查启动窗口。')
            if self.worker is not None or self.vehicle.link is not None:
                return
            if not self._scene_id:
                self._scene_id = bar.session.request(*bar.selection())
                self.view.set_loading_status('正在等待仿真地图加载…')
                return
            state = bar.session.read_state()
            if state['id'] != self._scene_id:
                return
            if not state['ready']:
                self.view.set_loading_status(state['progress'])
                return
            name = 'client_lane.yaml' if state['local_lane'] else 'client_carla.yaml'
            path = Path(__file__).resolve().parents[4] / 'CARLA' / name
            cfg = load_config(path)
            if (not carla_live_vehicle(cfg['vehicle']) or
                    cfg['vehicle']['carla_local_lane'] != state['local_lane']):
                raise ValueError('仿真配置与当前场景不符，已停止连接。')
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            self._scene_timer.stop()
            self.menuBar().setEnabled(True)
            self.vehicle.setEnabled(True)
            self.view.show_error(str(exc), '地图切换失败')
            self.statusBar().showMessage('未接入新场景，请从启动模拟车辆.cmd 重新启动。')
            return
        self._scene_timer.stop()
        self.cfg_path, self.cfg = str(path), cfg
        self._rebuild_live_options()
        self.vehicle.set_config(cfg)
        self.vehicle.setEnabled(True)
        self.menuBar().setEnabled(True)
        self.vehicle.connect_link()
        self.autoplay_live = True
        self.open_video(live_path(CAMERA_URL))
        if state['error']:
            QMessageBox.warning(self, '地图切换', state['error'])

    def _apply_mode(self, live: bool) -> None:
        """录像 / 实时两种模式下可用的控件不同：实时画面不能拖进度、跳转、倍速和导出。"""
        for w in (self.slider, self.btn_prev, self.btn_next, self.speed, self.btn_export):
            w.setEnabled(not live)
        self.export_action.setEnabled(not live and not self._loading)
        carla = live and carla_live_vehicle(self.cfg['vehicle'])
        bar = self.carla_maps
        managed = bool(carla and bar.session and self.worker and self.worker.path == live_path(CAMERA_URL))
        if managed:
            try:
                bar.show_scene(bar.session.read_state())
            except (KeyError, OSError, ValueError) as exc:
                managed = False
                self.statusBar().showMessage(f'仿真地图列表不可用：{exc}')
        bar.setVisible(managed)
        for widget in (self.btn_prev, self.btn_next, self.speed_label, self.speed, self.btn_export):
            widget.setVisible(not managed)
        self.live_speed_label.setVisible(live)
        self.live_speed_label.setText('CARLA 车速未知' if carla else '设定车速')
        self.live_speed.setVisible(live and not carla)
        self.live_throttle.setVisible(live)
        if carla:
            return
        if live:
            # 显示值必须就是 worker 实际使用的车速。缺失、无效或超范围的设定按 0（停车等待）显示并下发，
            # 不能显示 10 km/h 而 worker 用的是“未设定”或别的值。
            speed = (self.meta or {}).get("speed_kmh", self._live_options.get("speed_kmh"))
            try:
                speed = float(speed)
            except (TypeError, ValueError):
                speed = math.nan
            valid = math.isfinite(speed) and self.live_speed.minimum() <= speed <= self.live_speed.maximum()
            shown = speed if valid else 0.
            self.live_speed.blockSignals(True)
            self.live_speed.setValue(shown)
            self.live_speed.blockSignals(False)
            shown = float(self.live_speed.value())          # 按显示精度（整数 km/h）
            self._live_options["speed_kmh"] = shown
            if (not valid or shown != speed) and self.worker is not None:
                self.worker.send("live_speed", shown)
                if not valid:
                    self.statusBar().showMessage("没有有效的设定车速：已按 0 km/h（停车等待）处理，请按仪表填写车速")

    def choose_config(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "加载配置", "", "YAML (*.yaml *.yml)")
        if not p:
            return
        try:
            self.cfg_path, self.cfg = p, load_config(p)
        except Exception as e:
            QMessageBox.critical(self, "配置错误", str(e))
            return
        self._rebuild_live_options()        # 新配置的 live 段生效；本次会话明确选择的值仍保留
        self.vehicle.set_config(self.cfg)
        if self.meta:
            self.open_video(self.meta["path"])

    def choose_reference_scale(self) -> None:
        current = float(self.cfg["obstacles"]["distance"].get("reference_scale", 1.))
        value, accepted = QInputDialog.getDouble(
            self, "参考距离比例", "100%为原始估算；55%会把7.8 m显示为约4.3 m。\n"
            "此比例由人工设置，未经实测校准。保存后用于当前画面、后续视频及导出。\n参考比例（%）：",
            current * 100, 20., 200., 2)
        if not accepted:
            return
        scale = value / 100
        try:
            save_reference_scale(scale)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存参考距离设置失败", str(exc))
            return
        self.cfg["obstacles"]["distance"]["reference_scale"] = scale
        if self.worker:
            self.worker.send("reference_scale", scale)
        self.statusBar().showMessage(f"参考距离比例已保存：{scale:.2%}（人工校正）")

    def _save_steering_options(self, options: dict) -> bool:
        """Rebuild the worker so old measurements never use new parameters."""
        try:
            save_steering_wheel_settings(options)
            cfg = load_config(self.cfg_path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "保存方向盘设置失败", str(exc))
            return False
        path = (self.meta["path"] if self.meta else
                self._pending_path or getattr(self.worker, "path", None))
        self.cfg = cfg
        self._rebuild_live_options()
        self.vehicle.set_config(cfg)
        if path:
            self.open_video(path)
        else:
            self.plot.clear()
            self.panel.reset_for_loading()
            self.angle_tabs.setTabText(0, "方向盘转角")
        return True

    def choose_steering_parameters(self) -> None:
        options = dict(self.cfg.get("steering_wheel", {}))
        dialog = QDialog(self)
        dialog.setWindowTitle("方向盘参数")
        form = QFormLayout(dialog)
        explanation = QLabel("走廊转角建议使用轴距和转向比。家用车参考参数未经本车实测，\n"
                             "建议角不是方向盘实测。保存后重新打开当前录像。")
        explanation.setWordWrap(True)
        form.addRow(explanation)
        wheelbase = QDoubleSpinBox()
        wheelbase.setRange(1.5, 5.)
        wheelbase.setDecimals(3)
        wheelbase.setSuffix(" m")
        wheelbase.setValue(float(options.get("wheelbase_m") or 2.7))
        ratio = QDoubleSpinBox()
        ratio.setRange(5., 30.)
        ratio.setDecimals(3)
        ratio.setSuffix(" : 1")
        ratio.setValue(float(options.get("steering_ratio") or 15.))
        estimated = QCheckBox("使用参考参数（未实测）")
        estimated.setChecked(bool(options.get("parameters_estimated", True)))
        form.addRow("轴距", wheelbase)
        form.addRow("方向盘转向比", ratio)
        form.addRow(estimated)
        sign = QComboBox()
        sign.addItem("CSV左转为正", 1.)
        sign.addItem("CSV右转为正（读入后反号）", -1.)
        sign.setCurrentIndex(0 if options.get("sensor_sign", 1.) > 0 else 1)
        offset = QDoubleSpinBox()
        offset.setRange(-86400., 86400.)
        offset.setDecimals(3)
        offset.setSuffix(" s")
        offset.setValue(float(options.get("sensor_time_offset_s", 0.)))
        offset.setToolTip("视频时间 = CSV的t_s + 此偏移；只读取当前时刻及以前的观测。")
        form.addRow("CSV角度符号", sign)
        form.addRow("CSV时间偏移", offset)
        sensor = QLabel(str(options.get("sensor_csv") or "未导入；使用道路走廊引导建议"))
        sensor.setWordWrap(True)
        form.addRow("转角日志", sensor)
        if options.get("sensor_video_stem"):
            bound_video = QLabel(options["sensor_video_stem"])
            bound_video.setWordWrap(True)
            form.addRow("日志绑定录像", bound_video)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec_() != QDialog.Accepted:
            return
        options.update(wheelbase_m=wheelbase.value(), steering_ratio=ratio.value(),
                       parameters_estimated=estimated.isChecked(),
                       sensor_sign=sign.currentData(), sensor_time_offset_s=offset.value())
        if self._save_steering_options(options):
            self.statusBar().showMessage("方向盘参数已保存；角度来源在侧栏标明")

    def choose_steering_csv(self) -> None:
        video_path = (self.meta["path"] if self.meta else
                      self._pending_path or getattr(self.worker, "path", None))
        if not video_path:
            QMessageBox.information(self, "导入方向盘转角CSV", "请先打开对应录像，再导入它的方向盘转角日志。")
            return
        if is_live(video_path):
            # 否则日志会绑定到“live:0”这个名字并写进方向盘设置，之后打开任何录像都对不上而不再使用。
            QMessageBox.information(self, "导入方向盘转角CSV", "实时画面不能导入转角日志：日志要绑定某段录像。"
                                                          "请用“打开视频…”打开对应录像后再导入。")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "导入方向盘转角CSV（t_s, steering_wheel_deg）", "", "CSV (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            with Path(path).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not {"t_s", "steering_wheel_deg"}.issubset(reader.fieldnames or []):
                    raise ValueError("CSV必须包含t_s和steering_wheel_deg列；t_s为秒，角度为度。")
                count = 0
                for line, row in enumerate(reader, 2):
                    if not all(math.isfinite(float(row[key])) for key in ("t_s", "steering_wheel_deg")):
                        raise ValueError(f"第{line}行的时间或方向盘角度无效。")
                    count += 1
                if not count:
                    raise ValueError("CSV没有有效的时间和方向盘角度观测。")
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "转角CSV格式错误", str(exc))
            return
        options = dict(self.cfg.get("steering_wheel", {}))
        options["sensor_csv"] = str(Path(path).resolve())
        options["sensor_video_stem"] = Path(video_path).stem
        if self._save_steering_options(options):
            self.statusBar().showMessage(f"转角日志已绑定录像{Path(video_path).stem}；可在方向盘参数中调整符号和时间偏移")

    def clear_steering_csv(self) -> None:
        options = dict(self.cfg.get("steering_wheel", {}))
        options["sensor_csv"] = None
        options["sensor_video_stem"] = None
        if self._save_steering_options(options):
            self.statusBar().showMessage("已清除转角日志，使用预测走廊的方向盘建议转角")

    # ---------------------------------------------------------------- 播放
    def open_video(self, path: str) -> None:
        if self._closing:
            return
        self._hover_position = None
        self._cancel_preview()
        self._seek_target = None
        self._resume_after_seek = False
        self._pending_path = str(path)
        self._loading = True
        self.controls.setEnabled(False)
        self.export_action.setEnabled(False)
        self.view.show_loading(self._display_name(path))
        self._carla_frame_status = ''
        self.statusBar().showMessage("正在准备打开实时画面…" if is_live(path) else "正在准备打开视频…")
        self.plot.clear()
        self.panel.reset_for_loading()
        self.meta = None
        self.user_seeking = False
        self.slider.setRange(0, 0)
        self.time_label.setText("正在加载…")
        self.btn_play.setText("开始 (空格)" if is_live(path) else "播放 (空格)")
        self.setWindowTitle(f"{self._display_name(path)} · 正在加载…")
        if self.worker:
            # Never wait on the GUI thread: show and animate the loading state
            # while the preceding decoder/model finishes its current operation.
            self.view.set_loading_status("正在结束上一个视频的处理…")
            self.statusBar().showMessage("正在结束上一个视频的处理…")
            worker = self.worker            # stop() may already deliver "finished", which clears self.worker
            worker.stop()
            if not worker.isRunning():
                self._finish_worker(worker)
        else:
            QTimer.singleShot(0, self._start_pending_video)

    def _start_pending_video(self) -> None:
        if self.worker or not self._pending_path or self._closing:
            return
        path, self._pending_path = self._pending_path, None
        # 录像模式的构造调用与修改前完全相同（不传 live_options）。
        self.worker = (PlaybackWorker(self.cfg, path, self, live_options=dict(self._live_options)) if is_live(path)
                       else PlaybackWorker(self.cfg, path, self))
        self.worker.layers.update({k: cb.isChecked() for k, cb in self.layer_boxes.items()})
        if is_live(path):
            if carla_live_vehicle(self.cfg['vehicle']):
                self.worker.carla_link = self.vehicle.link
            self.view.aspect_changed.connect(self.worker.set_view_aspect)
            self.worker.set_view_aspect(self.view.width() / max(1, self.view.height()))
        self.worker.opened.connect(self._on_opened)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.ended.connect(self._on_ended)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.speed = SPEEDS[self.speed.currentIndex()][1]
        self.worker.start()

    def _active_signal(self) -> bool:
        return (self.sender() is self.worker and self._pending_path is None
                and not self._closing and not self._scene_timer.isActive())

    def _on_status(self, message: str) -> None:
        if self._active_signal() and not self.user_seeking and self._seek_target is None:
            self.statusBar().showMessage(message)
            self.view.set_loading_status(message)

    def _on_ended(self) -> None:
        if not self._active_signal():
            return
        if self._is_live():
            # 画面断了：车辆立即刹车等待，不等看门狗。重新按“开始”会接着取画面（摄像头恢复的话）。
            self.vehicle.hold("实时画面中断")
            error = getattr(getattr(self.worker, "src", None), "error", "") or "没有新画面"
            self.statusBar().showMessage(f"实时画面中断：{error}。检查摄像头后按“开始”重试，或重新打开实时画面")
            self.btn_play.setText("开始 (空格)")
            return
        if not self.user_seeking and self._seek_target is None:
            self.statusBar().showMessage("播放结束")

    def _on_failed(self, tb: str) -> None:
        if not self._active_signal():
            return
        live = is_live(getattr(self.worker, "path", ""))
        if live:
            self.vehicle.hold("实时画面处理失败")     # 不再有新帧：立即刹车等待，不等看门狗
        title = ("实时画面打开失败" if self._loading else "实时画面处理失败") if live else (
            "视频加载失败" if self._loading else "视频处理失败")
        self._hover_position = None
        self._cancel_preview()
        self.user_seeking = False
        self._seek_target = None
        self._loading = False
        self.meta = None
        self.controls.setEnabled(False)
        self.export_action.setEnabled(False)
        self.time_label.setText("加载失败" if title == "视频加载失败" else "处理已停止")
        detail = next((line.strip() for line in reversed(tb.splitlines()) if line.strip()), "无法读取视频。")
        self.view.show_error(detail if len(detail) <= 180 else detail[:177] + "…", title)
        self.statusBar().showMessage(f"{title}，请重新打开视频")
        QMessageBox.critical(self, title, tb[-2000:])

    def _on_worker_finished(self) -> None:
        self._finish_worker(self.sender())

    def _finish_worker(self, worker) -> None:
        if worker is None or worker is not self.worker:
            return
        self.worker = None
        worker.deleteLater()
        if self._closing:
            QTimer.singleShot(0, self.close)
        elif self._pending_path:
            QTimer.singleShot(0, self._start_pending_video)
        elif self._loading:
            self._loading = False
            self.view.show_error("视频加载已停止，请重新选择视频。")
            self.statusBar().showMessage("视频加载已停止")

    def _on_opened(self, meta: dict) -> None:
        if not self._active_signal():
            return
        self.meta = meta
        self._apply_mode(bool(meta.get("live")))
        duration = meta["frames"] / meta["fps"]
        # Reserve the longest preview label before dragging. A growing label
        # would shrink the slider under the pointer and change its target.
        longest = ("实时 00:00:00  帧 0000000  延迟 0000 ms  丢帧 000000  相机 00 帧/秒" if meta.get("live") else
                   f"预览 {_mmss_precise(duration)} / {_mmss(duration)}  帧 {max(0, meta['frames']-1)}")
        self.time_label.setFixedWidth(self.time_label.fontMetrics().horizontalAdvance(longest) + 12)
        self.slider.setRange(0, max(0, meta["frames"] - 1))
        self.plot.fps = meta["fps"]
        self.panel.set_info(meta["info"])

    def _on_frame(self, d: dict) -> None:
        if not self._active_signal():
            return
        r = d["result"]
        # An in-flight playback frame or an obsolete seek must not overwrite
        # the position being dragged or the newest committed seek target.
        if self.user_seeking:
            return
        if self._seek_target is not None:
            if r.frame_idx != self._seek_target:
                return
            self._seek_target = None
            self._resume_after_seek = False
            self._cancel_preview()
            self.statusBar().showMessage("就绪")
        # The vehicle gets the frame first: drawing the picture, the panel and the plot below takes time that the
        # steering command would otherwise wait for (v0.32.4 and before handed the frame over after drawing it).
        # Without the flag the frame counts as shown while paused: the vehicle brakes and waits.
        self.vehicle.on_frame(r, live=bool(d.get("playing", False)))
        if 'display_result' in d:
            r = d['display_result']
            d = {**d, 'result': r}
            if r.vehicle_turn.source == 'carla_front_wheel':
                turn = r.vehicle_turn
                kmh = turn.speed_mps * 3.6
                speed = f'{kmh:.1f} km/h' if math.isfinite(kmh) else '车速未知'
                self.live_speed_label.setText(f'CARLA 实测 {speed}' if math.isfinite(kmh) else 'CARLA 车速未知')
                wheel = turn.direction_text
                if turn.valid:
                    side = '左' if turn.angle_deg > 0 else '右' if turn.angle_deg < 0 else ''
                    wheel = f'前轮{side} {abs(turn.angle_deg):.2f}°'
                self._carla_frame_status = f'视频帧 {r.frame_idx} · {wheel} · {turn.note} · {speed}'
                self.vehicle.refresh()
        self.view.set_image(d["image"])
        if self._loading:
            self._loading = False
            self.controls.setEnabled(True)
            live = bool(d.get("live"))
            self.export_action.setEnabled(not live)
            self.setWindowTitle(f"{self._display_name(self.worker.path)} · 车辆转向角度"
                                f"{'（实时画面）' if live else '（离线分析）'}")
            if not self.carla_maps.isHidden():
                name, lane = self.carla_maps.current
                mode = '无导航跟线' if lane else '路线导航'
                self.setWindowTitle(f'CARLA · {name} · {mode} · 实时画面')
            if live and self.meta:
                if self.meta.get("record_path"):
                    self.statusBar().showMessage(f"正在录制原始画面：{self.meta['record_path']}")
                elif self.meta.get("record_error"):
                    self.statusBar().showMessage(f"原始画面没有录制：{self.meta['record_error']}")
        self.panel.update_result(d)
        self.plot.add(r)
        self.angle_tabs.setTabText(0, turn_label(r))
        if not self.user_seeking:
            self.slider.blockSignals(True)
            self.slider.setValue(r.frame_idx)
            self.slider.blockSignals(False)
        if self.meta and d.get("live"):
            latency = d.get("live_latency_ms", math.nan)
            latency_text = "—" if not math.isfinite(latency) else f"{latency:.0f}"
            self.time_label.setText(f"实时 {_hhmmss(r.t_s)}  帧 {r.frame_idx}  延迟 {latency_text} ms  "
                                    f"丢帧 {d.get('live_dropped', 0)}  相机 {d.get('live_capture_fps', 0.):.0f} 帧/秒")
            # 录像在开头实测帧率后才建写入器，写盘也在后台：之后才出现的问题（写入出错、磁盘跟不上丢录像帧）在这里报一次
            problem = d.get("live_record_error") or (
                f"磁盘写入跟不上，录像已少 {d['live_record_dropped']} 帧（分析不受影响）" if d.get("live_record_dropped") else "")
            kind = problem.split("，")[0] if problem else ""
            if kind and kind != getattr(self, "_live_record_problem", ""):
                self._live_record_problem = kind
                self.statusBar().showMessage(f"原始画面录制：{problem}")
        elif self.meta:
            dur = self.meta["frames"] / self.meta["fps"]
            self.time_label.setText(f"{_mmss(r.t_s)} / {_mmss(dur)}  帧 {r.frame_idx}")
        playing = bool(self.worker and self.worker.playing)
        idle = "开始 (空格)" if d.get("live") else "播放 (空格)"
        self.btn_play.setText("暂停 (空格)" if playing else idle)
        if d.get("live") and self.autoplay_live:
            self.autoplay_live = False
            QTimer.singleShot(0, lambda: self._send("toggle"))

    def _seek_started(self) -> None:
        if not self.meta or self._loading or self._closing or self._is_live():
            return
        self._hover_position = None
        if self._seek_target is None:
            self._resume_after_seek = bool(self.worker and self.worker.playing)
        self.user_seeking = True
        self._seek_target = None
        self._send("pause")
        # Previous-frame measurements do not describe the previewed frame.
        self.panel.reset_for_loading()
        self.panel.set_info(self.meta["info"])
        self._seek_moved(self.slider.sliderPosition())

    def _seek_moved(self, frame: int) -> None:
        if not self.user_seeking or not self.meta:
            return
        self._preview_frame = int(frame)
        self._preview_token += 1
        self._show_seek_position(frame, False)
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _show_seek_position(self, frame: int, waiting: bool) -> None:
        if not self.meta:
            return
        seconds = frame / self.meta["fps"]
        duration = self.meta["frames"] / self.meta["fps"]
        prefix = "定位" if waiting else "预览"
        position = f"{_mmss_precise(seconds)} / {_mmss(duration)}  帧 {frame}"
        self.time_label.setText(f"{prefix} {position}")
        self.panel.banner.setText("正在跳转，等待该帧分析…" if waiting else "拖动预览 · 松开后更新分析")
        self.panel.banner.setStyleSheet("padding:6px; font-size:14px; color:#d8edff; background:#203a50;")
        self.panel.banner.show()
        self.panel.vals["status"].setText("正在定位…" if waiting else "画面预览中")
        self.statusBar().showMessage(f"{prefix} {position}")
        if not waiting:
            handle = self.slider._parts()[2]
            self._show_seek_hint(frame, handle.center().x())
        else:
            self.seek_hint.hide()

    def _show_seek_hint(self, frame: int, local_x: int) -> None:
        if not self.meta or self._closing or self._loading:
            return
        self.seek_hint.setText(f"{_mmss_precise(frame/self.meta['fps'])} · 帧 {frame}")
        self.seek_hint.adjustSize()
        anchor = self.slider.mapTo(self, QPoint(local_x, 0))
        x = max(8, min(self.width()-self.seek_hint.width()-8,
                       anchor.x()-self.seek_hint.width()//2))
        self.seek_hint.move(x, max(0, anchor.y()-self.seek_hint.height()-14))
        self.seek_hint.show()
        self.seek_hint.raise_()

    def _seek_hovered(self, frame: int, local_x: int) -> None:
        if self.meta and not self._loading and not self._closing and not self.user_seeking and not self._is_live():
            self._hover_position = (frame, local_x)
            self._show_seek_hint(frame, local_x)

    def _seek_hover_left(self) -> None:
        self._hover_position = None
        if not self.user_seeking:
            self.seek_hint.hide()

    def _dispatch_preview(self) -> None:
        if (not self.meta or self._closing or self._loading or self._preview_frame is None
                or not (self.user_seeking or self._seek_target is not None) or self._is_live()):
            return                         # 实时画面没有可预览的录像（SeekPreviewWorker 会去打开“live:0”文件）
        if self._previewer is None:
            self._previewer = SeekPreviewWorker(self)
            self._previewer.ready.connect(self._on_preview)
            self._previewer.failed.connect(self._on_preview_failed)
            self._previewer.finished.connect(self._on_previewer_finished)
            self._previewer.start()
        self._previewer.request(self.meta["path"], self._preview_frame, self._preview_token)

    def _on_preview(self, token: int, frame: int, image) -> None:
        if (token != self._preview_token or self._closing or self._loading
                or not self.meta or frame != self._preview_frame
                or not (self.user_seeking or self._seek_target is not None)):
            return
        self.view.set_image(image)

    def _on_preview_failed(self, token: int, message: str) -> None:
        if token == self._preview_token and not self._closing and self.meta:
            self.statusBar().showMessage(f"该位置暂无法预览；松开后尝试跳转。{message}")

    def _cancel_preview(self) -> None:
        self._preview_timer.stop()
        self._preview_token += 1
        self._preview_frame = None
        self.seek_hint.hide()
        if self._previewer is not None:
            self._previewer.cancel()
        if self._hover_position is not None and not self._closing and not self._loading:
            self._show_seek_hint(*self._hover_position)

    def _on_previewer_finished(self) -> None:
        previewer = self.sender()
        if previewer is self._previewer:
            self._previewer = None
            previewer.deleteLater()
        if self._closing:
            QTimer.singleShot(0, self.close)

    def _seek_released(self) -> None:
        if not self.user_seeking or not self.meta:
            return
        self._seek_target = self.slider.value()
        self.user_seeking = False
        self._preview_timer.stop()
        self._dispatch_preview()
        self.seek_hint.hide()
        self._show_seek_position(self._seek_target, True)
        self._send("seek", self._seek_target)
        if self._resume_after_seek:
            self._send("play")

    def _seek_keyboard(self, frame: int) -> None:
        self._seek_started()
        self._seek_moved(frame)
        self._seek_released()

    # ---------------------------------------------------------------- 导出
    def export(self) -> None:
        if not self.meta or self._loading:
            QMessageBox.information(self, "导出", "请先打开视频")
            return
        if self._is_live():
            QMessageBox.information(self, "导出", "实时画面不能导出。勾选了“录下原始画面”的话，"
                                              "录像在 outputs/live_records，可用“打开视频…”离线分析并导出。")
            return
        self._send("pause")
        dur = self.meta["frames"] / self.meta["fps"]
        cur = self.slider.value() / self.meta["fps"]
        dlg = ExportDialog(self.cfg, dur, cur, self)
        if dlg.exec_() != dlg.Accepted:
            return
        s, e, wv, out = dlg.values()
        if e <= s:
            QMessageBox.warning(self, "导出", "结束时间必须大于起始时间")
            return
        layers = {k: cb.isChecked() for k, cb in self.layer_boxes.items()}
        self.exporter = ExportWorker(self.cfg, self.meta["path"], out, s, e, wv, layers)
        prog = QProgressDialog("正在导出…", "取消", 0, 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.canceled.connect(self.exporter.stop)
        self.exporter.progress.connect(lambda a, b, f: (prog.setValue(int(1000 * a / max(b, 1))),
                                                        prog.setLabelText(f"正在导出：{a}/{b} 帧，{f:.1f} 帧/秒")))
        self.exporter.done.connect(lambda folder, summ: self._export_done(prog, folder, summ))
        self.exporter.failed.connect(lambda tb: (prog.close(), QMessageBox.critical(self, "导出失败", tb[-2000:])))
        self.exporter.start()

    def _export_done(self, prog, folder: str, summ: dict) -> None:
        prog.close()
        if self._closing:
            return
        QMessageBox.information(self, "导出完成", f"输出目录：{folder}\n转向角度：steering.csv\n帧数：{summ['frames']}\n"
                                                  f"转向有效率：{summ['vehicle_turn_valid_ratio']:.1%}\n"
                                                  f"平均置信度：{summ['vehicle_turn_confidence_mean']}\n"
                                                  f"处理速度：{summ['throughput_fps']} 帧/秒")

    def closeEvent(self, e) -> None:
        self._closing = True
        self._scene_timer.stop()
        # The vehicle must be parked before the frames stop arriving for good.
        self.vehicle.shutdown()
        self.vehicle.hide()
        self._hover_position = None
        self._pending_path = None
        self._cancel_preview()
        if self._previewer is not None:
            self._previewer.stop()
        if self.exporter and self.exporter.isRunning():
            self.exporter.stop()
            if not self._export_close_connected:
                self.exporter.finished.connect(self.close)
                self._export_close_connected = True
            e.ignore()
            return
        if self.worker:
            worker = self.worker            # stop() may already deliver "finished", which clears self.worker
            worker.stop()
            if worker.isRunning():
                self.view.set_loading_status("正在结束后台处理，请稍候…")
                self.statusBar().showMessage("正在结束后台处理，请稍候…")
                e.ignore()
                return
            self._finish_worker(worker)
        if self._previewer is not None and self._previewer.isRunning():
            e.ignore()
            return
        super().closeEvent(e)


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def _hhmmss(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def _mmss_precise(t: float) -> str:
    milliseconds = max(0, int(round(t*1000)))
    return f"{milliseconds//60000:02d}:{milliseconds//1000%60:02d}.{milliseconds%1000:03d}"
