"""图形界面入口。"""
from __future__ import annotations

import sys

# 先导入 torch 相关模块，再导入 PyQt5，避免 Windows 上 DLL 加载顺序问题
from .. import pipeline  # noqa: F401


def run_gui(video: str | None = None, config: str | None = None) -> int:
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication

    from .main_window import MainWindow

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    win = MainWindow(config)
    win.show()
    if video:
        win.open_video(video)
    return app.exec_()
