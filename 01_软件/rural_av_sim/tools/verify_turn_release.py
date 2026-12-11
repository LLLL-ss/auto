"""Verify real-frame UI/CSV consistency and benchmark identical render inputs."""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruralav import pipeline  # torch DLLs before Qt on Windows
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from ruralav.export import FrameCSV, SteeringCSV
from ruralav.gui.main_window import MainWindow
from ruralav.gui.worker import to_qimage
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VisualMotion
from ruralav.viz.render import DEFAULT_LAYERS, Renderer

RECORD = ROOT.parents[1] / "07_整理记录/转向回正与显示优化_v0.5.7"


def main():
    reports = {label: json.loads((RECORD / f"{label}_云E29415_1_0.json").read_text(encoding="utf-8"))
               for label in ("before", "after")}
    snapshots = {}
    for label in reports:
        with (RECORD / f"{label}_云E29415_1_0_snapshots.pkl").open("rb") as handle:
            snapshots[label] = pickle.load(handle)
    assert all(a["observation"] == b["observation"] for a, b in
               zip(reports["before"]["frames"], reports["after"]["frames"]))
    release = {label: next(r["frame"] for r in report["frames"]
                           if r["frame"] >= 640 and r["direction"] == "straight")
               for label, report in reports.items()}
    spec = importlib.util.spec_from_file_location("ruralav.viz._v056_render",
        RECORD / "修改前_v0.5.6/ruralav/viz/render.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    from ruralav.config import load_config
    renderers = {"before": old.Renderer(load_config()), "after": Renderer(load_config())}
    layers = {**DEFAULT_LAYERS, "hud": False, "bev": False}
    times = {label: [] for label in renderers}
    img, result = snapshots["after"][688]
    cv2.setNumThreads(4)
    for _ in range(60):
        for label, renderer in renderers.items():
            start = time.perf_counter()
            vis = renderer.draw(img, result, layers)
            renderer.draw_bev(result, (300, 300))
            times[label].append((time.perf_counter()-start)*1000)
    assert np.array_equal(renderers["before"].draw(img, result, layers),
                          renderers["after"].draw(img, result, layers))

    app = QApplication.instance() or QApplication([])
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    checks = {}
    for label in reports:
        window = MainWindow()
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(1600, 1000)
        window.content_splitter.setSizes([1160, 440])
        image, result = snapshots[label][688]
        renderer = renderers[label]
        window.panel.set_info(reports[label]["pipeline"])
        payload = dict(result=result, image=to_qimage(renderer.draw(image, result, layers)),
                       bev=to_qimage(renderer.draw_bev(result, (300, 300))),
                       proc_ms=reports[label]["frames"][688]["timing"]["pipeline"], fps=0.)
        window.view.set_image(payload["image"])
        window.panel.update_result(payload)
        for row in reports[label]["frames"][:689]:
            motion = VisualMotion(valid=row["valid"], direction=row["direction"],
                                   turn_angle_deg=row["angle"] or 0., confidence=.9)
            window.plot.add(FrameResult(row["frame"], row["time"], RoadGeometry(), SteeringOutput(), motion=motion))
        window.time_label.setText("00:43 / 20:01  帧 688")
        window.controls.setEnabled(True)
        window.slider.setRange(0, 19218)
        window.slider.setValue(688)
        window.statusBar().showMessage("第688帧真实模型结果复查")
        window.setWindowTitle("云E29415_1.mp4 · 车辆转向角度（离线分析）")
        window.show()
        for _ in range(4):
            app.processEvents()
        window.grab().save(str(RECORD / f"{label}_frame688_ui.png"))
        checks[label] = dict(direction=window.panel.dir_label.text(),
                             angle=window.panel.vals["turn"].text(), dial=window.panel.dial.angle,
                             plot=window.plot.data[688][1])
        window.close()
    assert checks["before"]["direction"] == "左转"
    assert checks["after"] == dict(direction="直行", angle="+0.0°", dial=0., plot=0.)
    from PIL import Image, ImageDraw
    comparison = Image.new("RGB", (1600, 510), "#202020")
    draw = ImageDraw.Draw(comparison)
    for index, label in enumerate(("before", "after")):
        shot = Image.open(RECORD/f"{label}_frame688_ui.png").resize((800, 500))
        comparison.paste(shot, (index*800, 10))
        draw.text((index*800+8, 0), label, fill="white")
    comparison.save(RECORD/"第688帧_前后对比.png")
    import csv
    primary = SteeringCSV(RECORD / "steering_frame688.csv")
    diagnostic = FrameCSV(RECORD / "frames_frame688.csv", 12)
    primary.write(snapshots["after"][688][1])
    diagnostic.write(snapshots["after"][688][1], {})
    primary.close()
    diagnostic.close()
    for name in ("steering_frame688.csv", "frames_frame688.csv"):
        with (RECORD/name).open(encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle))
        assert float(row["vehicle_turn_angle_deg"]) == 0.
    summary = dict(release_frames=release,
                   improvement_video_seconds=(release["before"]-release["after"])*reports["after"]["frames"][1]["time"],
                   ui=checks, csv_matches=True, identical_render_pixels=True,
                   render_p50_ms={label: float(np.median(values[10:])) for label, values in times.items()},
                   real_pipeline_observations_identical=True)
    (RECORD / "source_validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
