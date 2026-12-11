"""The real start-up path with a configuration file that does not exist, on Qt's offscreen platform.

The dialog is the product's own (ruralav.gui.app._show_message inside run_gui). Nobody can click it here, so a
timer reads its text and closes it. Before this round the same start ended with a traceback and no window
(output/code-audit-20261202-r3/startup_missing_config_stderr.txt).
"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, r"d:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
from ruralav import pipeline  # noqa: F401
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QDialog, QLabel
from ruralav.gui.app import run_gui

app = QApplication(sys.argv)
seen = []

def close_box():
    box = QApplication.activeModalWidget()
    if isinstance(box, QDialog):
        seen.append((box.windowTitle(), box.findChild(QLabel).text()))
        box.accept()
    else:
        QTimer.singleShot(100, close_box)

QTimer.singleShot(300, close_box)
code = run_gui(None, r"configs\__audit_missing__.yaml")
print("exit code of run_gui:", code)
for title, text in seen:
    print("message box title:", title)
    print("message box text :", text.replace("\n", " / "))
print("top-level windows left:", [type(w).__name__ for w in app.topLevelWidgets() if w.isVisible()])

