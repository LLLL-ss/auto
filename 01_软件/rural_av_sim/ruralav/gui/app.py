"""图形界面入口。"""
from __future__ import annotations

import logging
import sys

# 先导入 torch 相关模块，再导入 PyQt5，避免 Windows 上 DLL 加载顺序问题
from .. import pipeline  # noqa: F401
from ..config import ConfigError

log = logging.getLogger(__name__)


def _show_message(title: str, text: str) -> None:
    """一个普通对话框，等使用者点“确定”。不用 QMessageBox：它在离屏平台上会使进程崩溃（见 errors.ErrorDialog）。"""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout

    dialog = QDialog()
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    message = QLabel(text)
    message.setTextFormat(Qt.PlainText)
    message.setWordWrap(True)
    message.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(message, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok)
    buttons.accepted.connect(dialog.accept)
    layout.addWidget(buttons)
    dialog.resize(620, 220)
    dialog.exec_()


def _startup_failed(exc: Exception) -> int:
    """主窗口没能建起来（配置文件写错、读不到）。

    “启动软件.cmd”用 pythonw 启动，没有控制台，错误只进日志文件：不弹窗的话双击之后什么都不出现。
    """
    log.error("软件无法启动", exc_info=exc)
    if isinstance(exc, ConfigError):
        text = f"配置有误，软件无法启动：\n\n{exc}\n\n改正配置文件后重新启动。"
    else:
        text = f"软件启动时出错：\n\n{type(exc).__name__}: {exc}"
    _show_message("软件无法启动", text[:2000])
    return 2


def run_gui(video: str | None = None, config: str | None = None, live: dict | None = None,
            connect_vehicle: bool = False, autoplay_live: bool = False, calibration: bool = False) -> int:
    """live：直接打开实时画面（main.py live），键同配置的 live 段；给出的值覆盖上次保存的选择。"""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication

    from .errors import ErrorReporter
    from .main_window import MainWindow

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setStyle("Fusion")
    try:
        win = MainWindow(config)
    except Exception as exc:        # noqa: BLE001  窗口还没有，原因必须让人看得见
        return _startup_failed(exc)
    # Without it PyQt5 ends the process on the first unhandled error in a slot, with the vehicle left on
    # its last command.
    reporter = ErrorReporter(win).install()
    win.show()
    if calibration:
        win.vehicle.show_calibration()
    if connect_vehicle:
        # Connection sends AT+STA for a status check. Automatic control remains a separate manual action.
        from PyQt5.QtCore import QTimer

        QTimer.singleShot(0, win.vehicle.connect_link)
    if live is not None:
        from ..live import live_path

        # 命令行给出的值算本次会话的明确选择：加载配置后重建选项时仍然保留。
        win._live_overrides.update({k: v for k, v in live.items() if v is not None})
        win._rebuild_live_options()
        win._live_options.setdefault("source", 0)
        win.autoplay_live = bool(autoplay_live)
        win.open_video(live_path(win._live_options["source"]))
    elif video:
        win.open_video(video)
    try:
        return app.exec_()
    finally:
        reporter.uninstall()
