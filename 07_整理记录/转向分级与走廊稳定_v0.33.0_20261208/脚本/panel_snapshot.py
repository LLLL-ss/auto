"""Offscreen picture of the information panel with a synthetic frame (layout check only, not a result).

  python panel_snapshot.py out.png
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "windows"     # offscreen has no fonts on Windows; nothing is shown (grab only)
APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tests"))

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtWidgets import QApplication  # noqa: E402
import numpy as np  # noqa: E402

from test_road_guidance_export import guided_result  # noqa: E402
from ruralav.gui.panel import InfoPanel  # noqa: E402


def main():
    app = QApplication.instance() or QApplication([])
    r = guided_result()
    turn = replace(r.steering_wheel_turn, angle_deg=32.4, direction="left", grade="gentle")
    r = replace(r, steering_wheel_turn=turn,
                advisory=replace(r.advisory, tip="左侧缓弯", tip_detail="轻打方向，保持车速", tip_level="ok"))
    panel = InfoPanel()
    panel.resize(380, 1100)
    from PyQt5.QtGui import QImage
    bev = QImage(360, 230, QImage.Format_RGB888)
    bev.fill(0x14171c)
    panel.update_result({"result": r, "bev": bev, "proc_ms": 140., "fps": 7.1})
    panel.ensurePolished()
    panel.resize(380, panel.sizeHint().height())
    app.processEvents()
    panel.grab().save(sys.argv[1])        # rendered without showing a window
    print("saved", sys.argv[1])


if __name__ == "__main__":
    main()
