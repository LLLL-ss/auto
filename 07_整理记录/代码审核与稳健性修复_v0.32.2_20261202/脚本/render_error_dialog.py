"""Render the error message window with the real Windows backend into a picture, without showing it on screen.

Run from 01_软件/rural_av_sim:  python <this file> <output.png>

The interface tests run on Qt's offscreen platform, which draws no text. This shows what the window looks like.
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtGui import QFont  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav.gui.errors import PARKED, ErrorDialog  # noqa: E402


def main(out: str) -> None:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication([])
    app.setFont(QFont("Microsoft YaHei", 10))      # as run_gui sets them
    app.setStyle("Fusion")
    try:
        def update_result(packet):
            raise RuntimeError("测试：信息栏在这一帧出错")
        update_result({})
    except RuntimeError:
        text = traceback.format_exc()
    dialog = ErrorDialog(text.strip().splitlines()[-1], text)
    dialog.informative.setText(PARKED + "\n\n如果画面或数值不再更新，请重新打开视频。\n\n此后又出现 58 次错误（见日志）。")
    dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
    dialog.show()
    app.processEvents()
    print("platform:", app.platformName(), "| saved:", dialog.grab().save(out))
    dialog.close()


if __name__ == "__main__":
    main(sys.argv[1])
