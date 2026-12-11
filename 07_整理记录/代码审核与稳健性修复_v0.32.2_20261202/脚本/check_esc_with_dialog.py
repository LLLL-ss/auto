"""Check: is Esc still the emergency stop while a dialog of the main window is open?

Run from 01_软件/rural_av_sim:  python <this file>

Dry run: nothing is sent to a network. The second key press is the control: Esc in the main window itself.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path.cwd()))

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui import main_window  # noqa: E402


def config(path=None):
    cfg = load_config()
    cfg["vehicle"]["transport"]["dry_run"] = True
    cfg["vehicle"]["log"]["dir"] = tempfile.mkdtemp(prefix="ruralav_esc_")
    return cfg


def main():
    app = QApplication([])
    main_window.load_config = config
    win = main_window.MainWindow()
    win.show()
    app.processEvents()
    win.vehicle.connect_button.click()
    deadline = time.monotonic() + 5
    while not win.vehicle.link.snapshot()["usable"] and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.02)
    link = win.vehicle.link

    def press(widget):
        QTest.keyClick(widget, Qt.Key_Escape)
        for _ in range(10):
            app.processEvents()
            time.sleep(.02)

    dialog = QDialog(win)                      # stands for the help, settings and export dialogs
    dialog.open()
    dialog.activateWindow()
    app.processEvents()
    press(dialog)
    print("Esc with a dialog open -> dialog closed:", not dialog.isVisible(),
          "| emergency stop latched:", link.snapshot()["estop_latched"])
    win.activateWindow()
    app.processEvents()
    press(win)
    print("Esc in the main window -> emergency stop latched:", link.snapshot()["estop_latched"],
          "| sent:", [command.text for command in link.transport.sent])
    win.vehicle.shutdown()


if __name__ == "__main__":
    main()
