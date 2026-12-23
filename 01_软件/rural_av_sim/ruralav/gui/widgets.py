"""界面部件：视频画面、角度-时间曲线、方向盘式指示器。"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from pathlib import Path

from PyQt5.QtCore import QElapsedTimer, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QFrame, QLabel, QLayout, QProgressBar, QSizePolicy, QVBoxLayout, QWidget
from ..types import turn_label


class FlowLayout(QLayout):
    """Wrap layer switches onto another row when the window is narrow."""

    def __init__(self, parent=None, spacing=8):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        return self.items.pop(index) if 0 <= index < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self.items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect, measure_only):
        x, y, line_height = rect.x(), rect.y(), 0
        for item in self.items:
            hint = item.sizeHint()
            if line_height and x + hint.width() > rect.right() + 1:
                x, y, line_height = rect.x(), y + line_height + self.spacing(), 0
            if not measure_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self.spacing()
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y()


class VideoView(QLabel):
    aspect_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#111; color:#aaa;")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(240, 150)
        self.setText("文件 → 打开视频（Ctrl+O）")
        self._img = None
        self._fit_image = False
        self.realtime_preview = False
        self._analysis_image = None
        self.analysis_inset = QFrame(self)
        self.analysis_inset.setObjectName('analysisInset')
        self.analysis_inset.setStyleSheet(
            'QFrame#analysisInset{background:#102933;border:1px solid #78d6dc;}'
            'QLabel{background:transparent;color:#f0faff;font-size:12px;font-weight:bold;}')
        self.analysis_inset.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.analysis_label = QLabel(self.analysis_inset)
        self.analysis_label.setAlignment(Qt.AlignCenter)
        self.analysis_picture = QLabel(self.analysis_inset)
        self.analysis_picture.setAlignment(Qt.AlignCenter)
        self.analysis_inset.hide()
        self.loading = False
        self._elapsed = QElapsedTimer()
        self.loading_timer = QTimer(self)
        self.loading_timer.setInterval(200)
        self.loading_timer.timeout.connect(self._update_elapsed)
        self.loading_overlay = QFrame(self)
        self.loading_overlay.setObjectName("videoLoadingOverlay")
        self.loading_overlay.setStyleSheet(
            "QFrame#videoLoadingOverlay{background:#131a24;}"
            "QFrame#videoLoadingCard{background:#1c2736;border:1px solid #34465d;border-radius:12px;}"
            "QLabel{background:transparent;border:0;color:#e8eef8;}")
        outer = QVBoxLayout(self.loading_overlay)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.addStretch(1)
        card = QFrame()
        card.setObjectName("videoLoadingCard")
        card.setMaximumWidth(520)
        content = QVBoxLayout(card)
        content.setContentsMargins(24, 24, 24, 24)
        content.setSpacing(14)
        self.loading_title = QLabel("正在加载视频")
        self.loading_title.setStyleSheet("font-size:22px;font-weight:bold;color:#f2f6ff;")
        self.loading_file = QLabel()
        self.loading_file.setTextFormat(Qt.PlainText)
        self.loading_file.setWordWrap(True)
        self.loading_file.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.loading_file.setStyleSheet("color:#a9bbd0;")
        self.loading_stage = QLabel()
        self.loading_stage.setTextFormat(Qt.PlainText)
        self.loading_stage.setWordWrap(True)
        self.loading_stage.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.loading_progress = QProgressBar()
        self.loading_progress.setRange(0, 0)
        self.loading_progress.setTextVisible(False)
        self.loading_progress.setFixedHeight(7)
        self.loading_progress.setAccessibleName("视频正在加载")
        self.loading_progress.setStyleSheet(
            "QProgressBar{background:#29394d;border:0;border-radius:3px;}"
            "QProgressBar::chunk{background:#58a6ff;border-radius:3px;}")
        self.loading_elapsed = QLabel()
        self.loading_elapsed.setWordWrap(True)
        self.loading_elapsed.setStyleSheet("color:#a9bbd0;font-size:12px;")
        for widget in (self.loading_title, self.loading_file, self.loading_stage,
                       self.loading_progress, self.loading_elapsed):
            content.addWidget(widget)
        outer.addWidget(card, 0, Qt.AlignHCenter)
        # Let the card shrink with narrow windows while filling its available width.
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        outer.setAlignment(card, Qt.AlignHCenter)
        self.loading_card = card
        outer.addStretch(1)
        self.loading_overlay.hide()

    def show_loading(self, path: str) -> None:
        self.loading = True
        self._img = None
        self.clear()
        self.loading_title.setText("正在加载视频")
        self.loading_title.setStyleSheet("font-size:22px;font-weight:bold;color:#f2f6ff;")
        self.loading_file.setText(Path(path).name)
        self.loading_file.setToolTip(str(path))
        self.loading_stage.setText("正在准备打开视频…")
        self.loading_progress.show()
        self._elapsed.start()
        self._update_elapsed()
        self.loading_timer.start()
        self.loading_overlay.setGeometry(self.rect())
        self._size_loading_card()
        self.loading_overlay.show()
        self.loading_overlay.raise_()

    def set_loading_status(self, message: str) -> None:
        if self.loading:
            self.loading_stage.setText(message)

    def show_error(self, message: str, title: str = "视频加载失败") -> None:
        self.loading = False
        self.loading_timer.stop()
        self._img = None
        self.clear()
        self.loading_title.setText(title)
        self.loading_title.setStyleSheet("font-size:22px;font-weight:bold;color:#ff9b91;")
        self.loading_stage.setText(message)
        self.loading_progress.hide()
        self.loading_elapsed.setText("请重新选择视频，或检查文件是否可以正常播放。")
        self.loading_overlay.setGeometry(self.rect())
        self._size_loading_card()
        self.loading_overlay.show()
        self.loading_overlay.raise_()

    def _update_elapsed(self) -> None:
        seconds = max(0, self._elapsed.elapsed() // 1000)
        self.loading_elapsed.setText(f"已等待 {seconds} 秒 · 首次加载模型可能稍慢")

    def _size_loading_card(self) -> None:
        self.loading_card.setFixedWidth(max(180, min(520, self.width() - 32)))

    def set_analysis_inset(self, image) -> None:
        """Scale a complete analysis only on replacement or resize, independently of camera paints."""
        self._analysis_image = image
        if image is None:
            self.analysis_inset.hide()
            self.analysis_picture.clear()
            return
        width = max(150, min(480, self.width() // 3))
        height = max(52, self.height() * 2 // 5 - 24)
        picture = image.scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        width = max(150, picture.width())
        self.analysis_inset.setGeometry(self.width() - width - 12, 8, width + 4, picture.height() + 26)
        self.analysis_label.setGeometry(2, 1, width, 22)
        self.analysis_picture.setGeometry(2, 24, width, picture.height())
        self.analysis_picture.setPixmap(QPixmap.fromImage(picture))
        self.analysis_inset.show()

    def set_image(self, qimg, *, fit=False) -> None:
        self.loading = False
        self.loading_timer.stop()
        self.loading_overlay.hide()
        self._img = qimg
        self._fit_image = fit
        self._refresh()

    def set_realtime_preview(self, enabled: bool) -> None:
        """Let the live camera paint at the device's native resolution."""
        self.realtime_preview = bool(enabled)

    def paintEvent(self, event) -> None:
        if not self.realtime_preview or self._fit_image or self._img is None:
            super().paintEvent(event)
            return
        # Scale directly to Qt's backing store. A pre-scaled QLabel pixmap
        # would be cropped, copied, then scaled again on high-DPI displays.
        width, height = self._img.width(), self._img.height()
        scale = max(self.width() / width, self.height() / height)
        crop_w, crop_h = self.width() / scale, self.height() / scale
        source = QRectF((width - crop_w) / 2, (height - crop_h) / 2, crop_w, crop_h)
        painter = QPainter(self)
        painter.drawImage(QRectF(self.rect()), self._img, source)
        painter.end()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.width() > 0 and self.height() > 0:
            self.aspect_changed.emit(self.width() / self.height())
        self._refresh()
        if self._analysis_image is not None:
            self.set_analysis_inset(self._analysis_image)
        if hasattr(self, "loading_overlay"):
            self.loading_overlay.setGeometry(self.rect())
            self._size_loading_card()

    def _refresh(self) -> None:
        if self._img is not None:
            width, height = self.width(), self.height()
            if self._fit_image:
                self.setPixmap(QPixmap.fromImage(self._img).scaled(self.size(), Qt.KeepAspectRatio,
                                                                   Qt.SmoothTransformation))
                return
            if self.realtime_preview:
                self.update()
                return
            scaled = QPixmap.fromImage(self._img).scaled(self.size(), Qt.KeepAspectRatioByExpanding,
                                                         Qt.SmoothTransformation)
            crop_x = max(0, (scaled.width() - width) // 2)
            crop_y = max(0, (scaled.height() - height) // 2)
            self.setPixmap(scaled.copy(crop_x, crop_y, width, height))


class AnglePlot(QWidget):
    """当前主转向参考角随时间变化，灰带为同一估计的置信度。"""
    SERIES = (("vehicle_turn_angle_deg", "方向盘转角估计", QColor(100, 240, 150)),)

    def __init__(self, window_s: float = 30.0, parent=None, source="yaw"):
        super().__init__(parent)
        self.source = source
        self.horizon_s = 1.0
        self.road_reference = False
        self.carla_front_wheel = False
        self.steering_wheel_source = "steering_wheel_kinematic"
        if source == "reference":
            self.SERIES = (("path_reference_deg", "平滑路径预瞄角（参考）", QColor(80, 190, 255)),)
        self.window = window_s
        self.data: dict[int, tuple] = {}
        self._time_keys: list[tuple[float, int]] = []
        self.fps = 16.0
        self.cur = None
        self.setMinimumHeight(100)

    def clear(self) -> None:
        self.data.clear()
        self._time_keys.clear()
        self.cur = None
        self.update()

    def add(self, r) -> None:
        turn = r.vehicle_turn
        if self.source != "reference":
            self.horizon_s = getattr(getattr(r, "motion", None), "local_turn_horizon_s", 1.0)
            self.road_reference = turn.source == "road_preview_heading"
            self.carla_front_wheel = turn.source == 'carla_front_wheel'
            self.steering_wheel_source = turn.source if turn.source.startswith("steering_wheel_") else ""
            self.SERIES = (("vehicle_turn_angle_deg", turn_label(r), QColor(100, 240, 150)),)
        previous = self.data.get(r.frame_idx)
        key = (r.t_s, r.frame_idx)
        if previous is None:
            insort(self._time_keys, key)
        elif previous[0] != r.t_s:
            old_key = (previous[0], r.frame_idx)
            self._time_keys.pop(bisect_left(self._time_keys, old_key))
            insort(self._time_keys, key)
        self.data[r.frame_idx] = ((r.t_s, r.steer.path_reference_deg, r.road.confidence, r.steer.path_reference_valid)
                                 if self.source == "reference" else (r.t_s, turn.angle_deg, turn.confidence, turn.valid))
        self.cur = r.frame_idx
        if len(self.data) > 40000:
            # Drop the samples farthest from the frame being shown. Dropping the lowest frame numbers
            # removed the current frame itself after going back in a long recording.
            for k in sorted(self.data, key=lambda index: abs(index - r.frame_idx))[-10000:]:
                del self.data[k]
            self._time_keys = [key for key in self._time_keys if key[1] in self.data]
        self.update()

    def _visible_rows(self, start: float) -> list[tuple]:
        # A long recording can contain tens of thousands of stored samples.
        # Paint only the time window instead of sorting/scanning all history
        # on every video frame. The index also handles seeks and replacements.
        lo = bisect_left(self._time_keys, (start, -math.inf))
        hi = bisect_right(self._time_keys, (start + self.window, math.inf))
        return [self.data[index] for _, index in self._time_keys[lo:hi]]

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QColor(24, 24, 24))
        l, r_, t, b = 44, 8, 22, 22
        pw, ph = W - l - r_, H - t - b
        if self.cur is None or pw < 20:
            return
        t_now = self.data[self.cur][0]
        t0 = t_now - self.window * 0.8
        rows = self._visible_rows(t0)
        vals = [abs(row[1]) for row in rows if math.isfinite(row[1])]
        lim = max(20.0, math.ceil((max(vals) if vals else 20) / 10) * 10)

        def X(tt):
            return l + (tt - t0) / self.window * pw

        def Y(v):
            return t + ph / 2 - v / lim * ph / 2

        p.setPen(QPen(QColor(70, 70, 70), 1))
        p.setFont(QFont("Microsoft YaHei", 8))
        for v in (-lim, -lim / 2, 0, lim / 2, lim):
            p.drawLine(QPointF(l, Y(v)), QPointF(W - r_, Y(v)))
            p.drawText(QRectF(0, Y(v) - 8, l - 4, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:+.0f}°")
        for row in rows:                                         # 置信度灰带与失败标记
            x = X(row[0])
            if not row[3]:
                p.setPen(QPen(QColor(200, 50, 50, 160), 1))
                p.drawLine(QPointF(x, t), QPointF(x, t + ph))
            elif not self.carla_front_wheel:
                p.setPen(QPen(QColor(120, 120, 120, 120), 1))
                p.drawLine(QPointF(x, t + ph), QPointF(x, t + ph - row[2] * ph * 0.25))
        for j, (_, name, col) in enumerate(self.SERIES):
            path, pen_down, previous_t = QPainterPath(), False, -math.inf
            for row in rows:
                v = row[1 + j]
                if v is None or not math.isfinite(v) or not row[3]:
                    pen_down = False
                    continue
                pt = QPointF(X(row[0]), Y(max(-lim, min(lim, v))))
                # Never connect a seek, missing frame, or time discontinuity.
                if pen_down and (row[0] <= previous_t or row[0] - previous_t > .25):
                    pen_down = False
                path.lineTo(pt) if pen_down else path.moveTo(pt)
                pen_down = True
                previous_t = row[0]
            p.setPen(QPen(col, 1.6))
            p.drawPath(path)
            p.drawText(QRectF(l + 6 + j * 190, 2, 190, 16), Qt.AlignLeft, "— " + name)
        p.setPen(QPen(QColor(220, 220, 220), 1, Qt.DashLine))
        p.drawLine(QPointF(X(t_now), t), QPointF(X(t_now), t + ph))
        p.setPen(QColor(150, 150, 150))
        meaning = ("路径参考，非前轮角" if self.source == "reference" else
                   "CARLA 前轮实测；左正右负" if self.carla_front_wheel else
                   "走廊引导转角建议；左正右负" if self.steering_wheel_source == "steering_wheel_corridor" else
                   "方向盘传感器观测；左正右负" if self.steering_wheel_source == "steering_wheel_sensor" else
                   "方向盘模型估计；左正右负" if self.steering_wheel_source else
                   "道路航向参考；左正右负，非前轮角" if self.road_reference else
                   f"近{self.horizon_s:g}秒；左正右负，确认直行归零")
        legend = '' if self.carla_front_wheel else '灰带：置信度   '
        p.drawText(QRectF(l, H - 18, pw, 16), Qt.AlignRight, f"t = {t_now:.1f} s   {meaning}   {legend}红线：不可用")


class DirectionDial(QWidget):
    """按统一的主转向参考角绘制方向。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle, self.color = math.nan, QColor(150, 150, 150)
        self.setFixedSize(110, 110)

    def set(self, angle_deg: float, color: QColor) -> None:
        self.angle, self.color = angle_deg, color
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c, R = QPointF(55, 58), 46
        p.setPen(QPen(QColor(90, 90, 90), 3))
        p.drawEllipse(c, R, R)
        if not math.isfinite(self.angle):
            p.setPen(QColor(150, 150, 150))
            p.setFont(QFont("Microsoft YaHei", 22))
            p.drawText(self.rect(), Qt.AlignCenter, "?")
            return
        a = math.radians(math.remainder(self.angle, 360.0))
        tip = QPointF(c.x() - R * 0.9 * math.sin(a), c.y() - R * 0.9 * math.cos(a))
        base = QPointF(c.x(), c.y() + R * 0.5)
        p.setPen(QPen(self.color, 7, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(base, tip)
        p.setBrush(self.color)
        p.drawEllipse(tip, 6, 6)
