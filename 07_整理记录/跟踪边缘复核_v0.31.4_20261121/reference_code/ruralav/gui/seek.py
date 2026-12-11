"""Timeline positioning and a latest-request-only preview decoder."""
from __future__ import annotations

from collections import OrderedDict
import threading

import cv2
from PyQt5.QtCore import QEvent, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QCursor, QImage
from PyQt5.QtWidgets import QSlider, QStyle, QStyleOptionSlider

from ..video import VideoSource


class SeekSlider(QSlider):
    """Click the entire groove to position; drag without native page steps."""
    keyboard_seek = pyqtSignal(int)
    hovered = pyqtSignal(int, int)  # frame under the pointer, local x
    hover_left = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._drag_offset = 0
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("视频进度：拖动预览，点击跳转")
        self.setAccessibleDescription("悬停显示时间和帧号；拖动预览画面；点击任意位置跳转")

    def _parts(self):
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        groove = style.subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self)
        handle = style.subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self)
        return option, groove, handle

    def value_at(self, x, offset=0):
        option, groove, handle = self._parts()
        span = max(1, groove.width() - handle.width())
        position = round(x - offset - groove.x() - handle.width()//2)
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(),
                                              max(0, min(span, position)), span, option.upsideDown)

    def _move_to(self, x):
        self.setSliderPosition(self.value_at(x, self._drag_offset))

    def _hover_at(self, x):
        self.hovered.emit(self.value_at(x), x)

    def event(self, event):
        # Suppress the native Windows tooltip, which can cover the controls.
        if event.type() == QEvent.ToolTip:
            return True
        return super().event(event)

    def enterEvent(self, event):
        super().enterEvent(event)
        if self.isEnabled() and not self.isSliderDown():
            self._hover_at(self.mapFromGlobal(QCursor.pos()).x())

    def leaveEvent(self, event):
        self.hover_left.emit()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or not self.isEnabled():
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.MouseFocusReason)
        _, _, handle = self._parts()
        self._drag_offset = event.pos().x() - handle.center().x() if handle.contains(event.pos()) else 0
        self.setSliderDown(True)
        self._move_to(event.pos().x())
        event.accept()

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event.pos().x())
            event.accept()
        else:
            super().mouseMoveEvent(event)
            if self.isEnabled():
                self._hover_at(event.pos().x())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self._move_to(event.pos().x())
            self.setSliderDown(False)
            if self.rect().contains(event.pos()):
                self._hover_at(event.pos().x())
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        previous = self.value()
        super().keyPressEvent(event)
        if self.value() != previous:
            self.keyboard_seek.emit(self.value())


class SeekPreviewWorker(QThread):
    """Own a separate decoder so dragging never blocks the GUI/model thread."""
    ready = pyqtSignal(int, int, object)   # request token, decoded frame, QImage
    failed = pyqtSignal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._condition = threading.Condition()
        self._pending = None
        self._stopping = False

    def request(self, path, frame, token):
        with self._condition:
            if not self._stopping:
                self._pending = (str(path), int(frame), token)
                self._condition.notify()

    def cancel(self):
        with self._condition:
            self._pending = None

    def stop(self):
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify()

    def run(self):
        source, path = None, None
        cache = OrderedDict()
        try:
            while True:
                with self._condition:
                    while self._pending is None and not self._stopping:
                        self._condition.wait()
                    if self._stopping:
                        return
                    target_path, target, token = self._pending
                    self._pending = None
                try:
                    if source is None or path != target_path:
                        if source is not None:
                            source.close()
                        source = None
                        cache.clear()
                        source = VideoSource(target_path)
                        path = target_path
                    with self._condition:
                        if self._stopping:
                            return
                        if self._pending is not None:
                            continue
                    target = max(0, min(target, source.frame_count-1))
                    if target in cache:
                        image = cache.pop(target)
                        cache[target] = image
                        index = target
                    else:
                        source.seek(target)
                        index, frame = source.read()
                        if frame is None:
                            raise IOError("无法读取该位置的预览画面")
                        if frame.shape[1] > 960:
                            frame = cv2.resize(frame, (960, round(frame.shape[0]*960/frame.shape[1])),
                                               interpolation=cv2.INTER_AREA)
                        height, width = frame.shape[:2]
                        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888).copy()
                        cache[index] = image
                        while len(cache) > 12:
                            cache.popitem(last=False)
                    with self._condition:
                        if self._stopping:
                            return
                        if self._pending is not None:
                            continue
                    self.ready.emit(token, index, image)
                except Exception as exc:
                    with self._condition:
                        current = not self._stopping and self._pending is None
                    if current:
                        self.failed.emit(token, str(exc))
        finally:
            if source is not None:
                source.close()
