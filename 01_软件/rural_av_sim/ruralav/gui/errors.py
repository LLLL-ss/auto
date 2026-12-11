"""界面里没有被处理的错误：记录并提示，软件继续运行。

PyQt5 默认在槽函数（按钮、定时器、每帧画面的处理）抛出未处理的异常时直接结束进程。此时关闭软件的
流程不会执行：正在向车辆自动输出时，车辆会停在最后一条指令上（挂着前进挡、踩着油门），没有人再发
停车指令。

安装 ErrorReporter 之后进程不再结束：
  - 自动输出开着就先关闭它（松油门、刹车、回正、挂空挡），由操作员确认后再重新开启；
  - 错误写入日志，并弹出一个不阻塞界面循环的提示；提示没关时再出错只计数，不再弹新的。
车辆链路的收发线程不受界面错误影响，看门狗、急停照常工作。
"""
from __future__ import annotations

import logging
import sys
import traceback

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout

log = logging.getLogger(__name__)
PARKED = "车辆自动输出已关闭：松油门、刹车、方向回正、挂空挡。确认情况后可在“车辆接入”窗口重新开启。"


class ErrorDialog(QDialog):
    """A plain dialog: QMessageBox cannot be shown on the offscreen platform the tests run on."""

    def __init__(self, summary: str, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("软件内部错误")
        layout = QVBoxLayout(self)
        self.message = QLabel(f"软件处理界面事件时出错，已写入日志；软件没有退出。\n\n{summary[:300]}")
        self.informative = QLabel()
        for label in (self.message, self.informative):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(label)
        self.detail = QPlainTextEdit(text[-6000:])
        self.detail.setReadOnly(True)
        self.detail.setFont(QFont("Consolas", 9))
        layout.addWidget(self.detail, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.resize(680, 420)


class ErrorReporter(QObject):
    _raised = pyqtSignal(str, str, bool)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.count = 0
        self.box: ErrorDialog | None = None
        self._repeats, self._parked = 0, False      # for the message that is open
        self._previous = None
        # Queued: the message opens from the event loop in the GUI thread, never inside the slot that
        # failed and never in a worker thread that raised.
        self._raised.connect(self._show, Qt.QueuedConnection)

    def install(self) -> "ErrorReporter":
        self._previous, sys.excepthook = sys.excepthook, self.handle
        return self

    def uninstall(self) -> None:
        if sys.excepthook == self.handle:
            sys.excepthook = self._previous or sys.__excepthook__

    def handle(self, kind, value, trace) -> None:
        """sys.excepthook. May run in any thread."""
        previous = self._previous or sys.__excepthook__
        if not issubclass(kind, Exception):         # KeyboardInterrupt, SystemExit
            previous(kind, value, trace)
            return
        try:
            text = "".join(traceback.format_exception(kind, value, trace))
            self.count += 1
            parked = False
            try:
                parked = self.window.vehicle.stop_after_error()     # first the vehicle, then the message
            except Exception:                       # noqa: BLE001
                log.exception("出错后关闭车辆自动输出失败")
            log.error("界面出现未处理的错误（第 %d 次）%s：\n%s", self.count, "；已关闭车辆自动输出" if parked else "", text)
            summary = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), kind.__name__)
            self._raised.emit(summary, text, parked)
        except Exception:                           # noqa: BLE001  e.g. the window is already destroyed
            previous(kind, value, trace)

    def _show(self, summary: str, text: str, parked: bool) -> None:
        if self.box is not None:
            self._repeats += 1
            self._parked = self._parked or parked
            self.box.informative.setText(self._informative())
            return
        self._repeats, self._parked = 0, parked
        box = ErrorDialog(summary, text, self.window)
        box.informative.setText(self._informative())
        box.setAttribute(Qt.WA_DeleteOnClose, True)
        box.finished.connect(self._closed)
        self.box = box
        box.open()                                  # window-modal, returns at once: no nested event loop

    def _informative(self) -> str:
        parts = [PARKED] if self._parked else []
        parts.append("如果画面或数值不再更新，请重新打开视频。")
        if self._repeats:
            parts.append(f"此后又出现 {self._repeats} 次错误（见日志）。")
        return "\n\n".join(parts)

    def _closed(self, _result: int) -> None:
        self.box = None
