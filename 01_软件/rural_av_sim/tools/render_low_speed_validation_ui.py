"""Show recorded pipeline outputs in native Qt for focused display verification."""
from __future__ import annotations

import argparse
import csv
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from ruralav import pipeline  # noqa: E402,F401; torch DLLs before Qt on Windows
from ruralav.gui.main_window import MainWindow
from ruralav.gui.worker import to_qimage
from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn, VisualMotion
import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication

RECORD = APP.parents[1]/"07_整理记录/低速走廊与转角修复_v0.17.0_20261109"


def restored(cls, values):
    defaults = cls()
    result = {}
    for field in fields(cls):
        if field.name not in values:
            continue
        value = values[field.name]
        if value is None and isinstance(getattr(defaults, field.name), float):
            value = math.nan
        result[field.name] = value
    return cls(**result)


def frame_result(row):
    pred = restored(PredictionOutput, row["prediction"])
    for attr, key in (("center_ground", "prediction_center_ground_m"), ("polygon_ground", "prediction_polygon_ground_m"),
                      ("corridor_preview_ground", "corridor_preview_ground_m"), ("corridor_preview_px", "corridor_preview_px")):
        value = row.get(key)
        setattr(pred, attr, np.asarray(value, float) if value is not None else None)
    corridor = row.get("corridor_px")
    return FrameResult(row["frame"], row["t_s"], restored(RoadGeometry, row["road"]), SteeringOutput(),
        motion=restored(VisualMotion, row["motion"]), prediction=pred,
        steering_wheel_turn=restored(VehicleTurn, row["steering"]),
        corridor_px=np.asarray(corridor, float) if corridor is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after"), default="after")
    args = parser.parse_args()
    case = RECORD/"validation"/args.mode/"reported_slow_approach"
    rows = json.loads((case/"observations.json").read_text(encoding="utf-8"))
    target = next(row for row in rows if row["frame"] == 4814)
    observed = frame_result(target)
    with (case/"frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        detail = next(row for row in csv.DictReader(stream) if int(row["frame"]) == 4814)
    observed.advisory = Advisory(detail["advisory"], detail["advisory_reason"])
    context = json.loads((case/"context.json").read_text(encoding="utf-8"))
    pixels = cv2.imdecode(np.fromfile(case/"rendered.png", np.uint8), cv2.IMREAD_COLOR)
    assert pixels is not None
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1600, 1000)
    window.setWindowTitle(f"云E29415_1.mp4 · {args.mode} · 第4814帧实录结果复查")
    window.panel.set_info(context["pipeline_description"])
    window.plot.fps = 1/(rows[1]["t_s"]-rows[0]["t_s"])
    for row in rows:
        if row["frame"] > 4814:
            break
        window.plot.add(frame_result(row))
    window.view.set_image(to_qimage(pixels))
    window.panel.update_result({"result": observed, "bev": to_qimage(np.zeros((300, 300, 3), np.uint8)),
                                "proc_ms": target["pipeline_ms"], "fps": window.plot.fps})
    window.slider.setRange(0, 19200)
    window.slider.setValue(4814)
    window.controls.setEnabled(True)
    window.time_label.setText("05:00 / 20:01  帧 4814")
    window.angle_tabs.setTabText(0, "方向盘建议转角")
    window.statusBar().showMessage("同一次完整流水线的实录结果；原始录像未修改")
    window.show()
    for _ in range(6):
        app.processEvents()
    if observed.vehicle_turn.valid:
        assert window.panel.vals["turn"].text() == f"{observed.vehicle_turn.angle_deg:+.2f}°"
        assert window.panel.dial.angle == window.plot.data[4814][1] == observed.vehicle_turn.angle_deg
    if observed.displayed_corridor_source == "low_speed_curvature_preview":
        assert "预览带非3秒位移" in window.panel.vals["path"].text()
    image_path = RECORD/f"界面复查_{args.mode}_帧4814.png"
    assert window.grab().save(str(image_path))
    window.close()
    print(json.dumps({"mode": args.mode, "frame": 4814, "steering_valid": observed.vehicle_turn.valid,
                      "angle_deg": observed.vehicle_turn.angle_deg if observed.vehicle_turn.valid else None,
                      "display_source": observed.displayed_corridor_source,
                      "native_ui_values_match": True, "image": str(image_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
