"""“打开实时画面”对话框：选摄像头 / 视频流，设定车速，是否录制。"""
from __future__ import annotations

import math

from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
                             QLineEdit, QMessageBox, QVBoxLayout)

from ..live import parse_source
from ..speed import operator_speed_kmh

RESOLUTIONS = [("相机默认", None, None), ("640×480", 640, 480), ("1280×720", 1280, 720), ("1920×1080", 1920, 1080)]
SPEED_HINT = ("普通摄像头按仪表读数手动设速，设为 0 时停车等待。\n"
              "手动设速无法替代实测车速。缺少实测车速或相机标定时，红黄灯前停车等待。CARLA 使用仿真车速回报。")


class LiveDialog(QDialog):
    def __init__(self, options: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("打开实时画面")
        o = dict(options or {})
        layout = QVBoxLayout(self)
        note = QLabel("处理跟不上相机时只分析最新画面。实时画面不支持跳转、后退或导出。\n"
                      "实际行驶指令需要匹配的实时相机。开始分析后，在车辆接入面板中连接并手动开启自动输出。"
                      "录像仅供离线分析或演练。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.source = QComboBox()
        self.source.setEditable(True)
        history = [str(s) for s in (o.get("history") or []) if str(s).strip()]
        for item in dict.fromkeys([str(o.get("source", 0)), *history, "0", "1", "2"]):
            self.source.addItem(item)
        self.source.setCurrentText(str(o.get("source", 0)))
        self.source.setToolTip("摄像头编号（0 为第一个摄像头），或视频流地址，如 rtsp://192.168.1.10:554/stream1")
        form.addRow("画面来源", self.source)
        self.name = QLineEdit(str(o.get("name") or ""))
        self.name.setPlaceholderText("可留空；填车牌（如 云E29729）沿用该车的相机档案")
        self.name.setToolTip("用于匹配 camera_profiles（地平线、消失点等）和给录像命名")
        form.addRow("车辆 / 相机名", self.name)
        self.resolution = QComboBox()
        for text, *_ in RESOLUTIONS:
            self.resolution.addItem(text)
        current = next((i for i, (_, w, h) in enumerate(RESOLUTIONS) if w == o.get("width") and h == o.get("height")), 0)
        self.resolution.setCurrentIndex(current)
        self.resolution.setToolTip("分析链路约 5–6 帧/秒，帧率优先：一般选 640×480。\n"
                                   "相机不支持请求的尺寸时按实际画面处理（本机 USB 摄像头请求 1280×720 实际给 1280×1024、约 5–7 帧/秒）")
        form.addRow("分辨率", self.resolution)
        self.mjpg = QCheckBox("使用 MJPG 格式（USB 摄像头跑 720p 及以上通常需要）")
        self.mjpg.setChecked(str(o.get("fourcc") or "").upper() == "MJPG")
        form.addRow("", self.mjpg)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0., 120.)             # 与主窗口车速框、SpeedSource 的有效范围一致
        self.speed.setDecimals(0)
        self.speed.setSuffix(" km/h")
        speed = operator_speed_kmh(o.get("speed_kmh"))
        self.speed.setValue(speed if math.isfinite(speed) else 0.)
        self.speed.setToolTip(SPEED_HINT)
        form.addRow("设定车速", self.speed)
        self.record = QCheckBox("录下原始画面（测试&运行缓存/运行数据/live_records，含逐帧时刻），事后可离线复核")
        self.record.setChecked(bool(o.get("record", True)))
        form.addRow("", self.record)
        self.pipelined = QCheckBox("重叠处理下一帧（帧率更高，但画面多滞后约一个处理周期）")
        self.pipelined.setChecked(bool(o.get("pipelined", False)))
        form.addRow("", self.pipelined)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("打开")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._history = history
        self.resize(560, 0)

    def _accept(self) -> None:
        try:
            parse_source(self.source.currentText())
        except ValueError as exc:
            QMessageBox.warning(self, "打开实时画面", str(exc))
            return
        self.accept()

    def values(self) -> dict:
        source = parse_source(self.source.currentText())
        _, width, height = RESOLUTIONS[self.resolution.currentIndex()]
        history = [str(source), *[h for h in self._history if h != str(source)]][:8]
        return {"source": source, "name": self.name.text().strip(), "width": width, "height": height,
                "fourcc": "MJPG" if self.mjpg.isChecked() else "", "speed_kmh": float(self.speed.value()),
                "record": self.record.isChecked(), "pipelined": self.pipelined.isChecked(), "history": history}
