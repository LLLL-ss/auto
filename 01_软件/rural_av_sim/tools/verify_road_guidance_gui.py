"""Render saved real-frame results in an isolated offscreen native Qt window.

This does not open, attach to or operate the user's existing application.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/道路约束走廊与转角_v0.18.0_20261109"
DEFAULT_INPUT = RECORD / "validation/after/reported_slow_approach"


def wait_for_inputs(folder, frames, timeout_s):
    required = [folder / "context.json", folder / "steering.csv"]
    required += [folder / f"frame_{frame:06d}_{suffix}" for frame in frames
                 for suffix in ("result.pkl", "raw.png")]
    deadline = time.monotonic() + timeout_s
    while True:
        missing = [path for path in required if not path.exists() or path.stat().st_size == 0]
        if not missing:
            return
        if time.monotonic() >= deadline:
            raise FileNotFoundError("Missing saved inputs: " + ", ".join(str(path) for path in missing))
        print("Waiting for saved frame inputs", flush=True)
        time.sleep(min(5., max(0., deadline-time.monotonic())))


def as_float(value):
    try:
        return float(value) if value != "" else math.nan
    except (ValueError, TypeError):
        return math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=RECORD)
    parser.add_argument("--frames", default="4687,4738,4789")
    parser.add_argument("--wait-seconds", type=float, default=55.)
    args = parser.parse_args()
    targets = [int(frame) for frame in args.frames.split(",") if frame]
    wait_for_inputs(args.input, targets, args.wait_seconds)

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    # Load torch's Windows runtime before Qt's DLLs, matching the GUI entry.
    import torch  # noqa: F401
    from ruralav import pipeline  # noqa: F401
    import cv2
    import numpy as np
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont, QFontDatabase, QImage
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow
    from ruralav.types import DIRECTION_TEXT, turn_label
    from ruralav.viz.render import Renderer

    context = json.loads((args.input / "context.json").read_text(encoding="utf-8"))
    info = context["description"]
    with (args.input / "steering.csv").open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    stem = context["case"][1]
    video = ROOT / "02_原始数据/行车录像" / (stem + ".mp4")
    source = cv2.VideoCapture(str(video))
    fps = source.get(cv2.CAP_PROP_FPS)
    frame_count = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
    source.release()
    assert fps > 0 and frame_count > max(targets)

    def qimage(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    qt = QApplication.instance() or QApplication([])
    # Qt's Windows offscreen platform does not enumerate system fonts.
    # Register actual installed fonts explicitly so labels appear in captures.
    for font_path in (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyhbd.ttc"),
                      Path("C:/Windows/Fonts/segoeui.ttf")):
        if font_path.exists():
            QFontDatabase.addApplicationFont(str(font_path))
    assert QFontDatabase().families(), "No fonts available for native Qt screenshot"
    qt.setStyle("Fusion")
    qt.setFont(QFont("Microsoft YaHei", 10))
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(method="native MainWindow._on_frame with saved real pipeline result; isolated offscreen Qt",
                  input=str(args.input), frames={})
    for frame in targets:
        with (args.input / f"frame_{frame:06d}_result.pkl").open("rb") as stream:
            result, cam = pickle.load(stream)
        assert result.frame_idx == frame
        turn = result.vehicle_turn
        raw = cv2.imdecode(np.fromfile(args.input / f"frame_{frame:06d}_raw.png", np.uint8), cv2.IMREAD_COLOR)
        assert raw is not None
        renderer = Renderer(context["config"], cam)
        rendered = renderer.draw(raw, result, {"bev": False})
        window = MainWindow()
        window.resize(1800, 1060)
        window.setWindowTitle(f"{stem}.mp4 · 车辆转向角度（离线分析）")
        try:
            window._on_opened(dict(path=str(video), fps=fps, frames=frame_count, info=info))
            window.controls.setEnabled(True)
            window.export_action.setEnabled(True)
            # Feed original exported values through the normal plot.add path.
            # No future history is displayed at the inspected frame.
            for sample in history:
                index = int(sample["frame"])
                if index > frame:
                    continue
                historical_turn = replace(turn, angle_deg=as_float(sample["vehicle_turn_angle_deg"]),
                    valid=sample["valid"] == "1", confidence=as_float(sample["confidence"]),
                    direction=sample["direction"], source=sample.get("turn_angle_source", turn.source),
                    corridor_source=sample.get("steering_corridor_source", turn.corridor_source))
                historical = replace(result, frame_idx=index, t_s=float(sample["t_s"]),
                                     steering_wheel_turn=historical_turn)
                window.plot.add(historical)
            packet = dict(result=result, image=qimage(rendered), bev=qimage(renderer.draw_bev(result)),
                          proc_ms=result.timing_ms.get("pipeline", 0.), fps=fps)
            window._on_frame(packet)
            window.statusBar().showMessage("就绪 · 暂停帧复查")
            window.show()
            for _ in range(8):
                qt.processEvents()
            expected = f"{turn.angle_deg:+.2f}°" if turn.valid else "—"
            assert window.panel.vals["turn"].text() == expected
            assert window.panel.labels["turn"].text() == turn_label(result)
            assert window.panel.dir_label.text() == DIRECTION_TEXT[turn.direction]
            plot_row = window.plot.data[frame]
            if turn.valid:
                assert window.panel.dial.angle == turn.angle_deg == plot_row[1]
            else:
                assert math.isnan(window.panel.dial.angle) and math.isnan(plot_row[1])
            assert plot_row[3] == turn.valid
            assert window.angle_tabs.tabText(0) == turn_label(result)
            assert window.btn_play.text() == "播放 (空格)"
            assert window.slider.value() == frame
            if result.prediction.valid:
                lateral = result.prediction.displacement_left_m
                expected_displacement = (f"前向约 {result.prediction.displacement_forward_m:.2f} m\n"
                    f"{'左向' if lateral >= 0 else '右向'}约 {abs(lateral):.2f} m")
                assert window.panel.vals["displacement"].text() == expected_displacement
            if turn.valid and turn.corridor_source == "visible_road_guidance":
                assert "道路引导建议" in window.panel.vals["status"].text()
                assert "本帧可见道路引导" in window.panel.vals["turn"].toolTip()
            if result.road_guidance is not None and result.road_guidance.valid:
                assert window.panel.labels["path"].text() == "行驶走廊"
                assert "非3秒位移" in window.panel.vals["path"].text()
            screenshot = args.out / f"gui_frame_{frame}.png"
            assert window.grab().save(str(screenshot))
            report["frames"][str(frame)] = dict(
                angle_deg=turn.angle_deg if turn.valid else None, valid=turn.valid,
                panel_angle=window.panel.vals["turn"].text(), panel_direction=window.panel.dir_label.text(),
                panel_source=window.panel.vals["status"].text(), source=turn.source,
                corridor_source=turn.corridor_source, displayed_corridor_source=result.displayed_corridor_source,
                panel_displacement=window.panel.vals["displacement"].text(),
                panel_path_label=window.panel.labels["path"].text(),
                panel_path=window.panel.vals["path"].text(),
                panel_reason=window.panel.vals["reason"].text(),
                plot_points=len(window.plot.data), plot_current_value=plot_row[1] if turn.valid else None,
                time_label=window.time_label.text(), screenshot=str(screenshot),
                screenshot_width=window.width(), screenshot_height=window.height(),
                assertions_passed=True)
            print(f"Verified frame {frame}: {expected}; {turn.corridor_source}", flush=True)
        finally:
            window.close()
            qt.processEvents()
    destination = args.out / "gui_verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED {destination}", flush=True)


if __name__ == "__main__":
    main()
