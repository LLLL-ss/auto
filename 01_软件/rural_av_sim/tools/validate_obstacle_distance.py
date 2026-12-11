"""用四段原始录像检查距离显示，保存真实推理结果和可复查的界面预览。"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from ruralav.config import load_config
from ruralav.export import ObstacleCSV, VideoOut
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer
import cv2
import torch


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def render_ui(result, image, renderer, info, out, fps):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont, QFontDatabase
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow
    from ruralav.gui.worker import to_qimage

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1400, 950)
    window.setWindowTitle("障碍物距离显示 v0.4.0 · 原始录像实际推理")
    window.panel.set_info(info)
    window.panel.bev.setFixedHeight(150)
    window.view.set_image(to_qimage(image))
    window.panel.update_result({"result": result, "bev": to_qimage(renderer.draw_bev(result, (300, 180))),
                                "proc_ms": result.timing_ms["pipeline"], "fps": fps})
    window.controls.setEnabled(True)
    window.time_label.setText(f"t = {result.t_s:.2f} s  帧 {result.frame_idx}")
    window.statusBar().showMessage("距离标“约”的结果使用自标定参数；尚未通过卷尺实测验证。")
    window.show()
    for _ in range(6):
        app.processEvents()
    assert any(o.distance_text in window.panel.vals["distances"].text() for o in result.obstacles if o.distance_valid)
    window.grab().save(str(out))
    window.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PROJECT.parents[1] / "07_整理记录/障碍物距离显示")
    parser.add_argument("--config")
    parser.add_argument("--frames", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    videos = PROJECT.parents[1] / "02_原始数据/行车录像"
    plan = [("云E29415_1", 1198), ("云E29415_2", 202), ("云E29729_1", 125), ("云E29729_2", 2865)]
    reports, ui_preview = {}, None
    for stem, first in plan:
        source = VideoSource(videos / f"{stem}.mp4")
        pipe = Pipeline(load_config(args.config), source.path, source.width, source.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        writer = ObstacleCSV(args.out / f"{stem}_obstacles.csv")
        clip = VideoOut(args.out / f"{stem}_距离演示.mp4", source.fps, (source.width, source.height), "mp4v")
        rows, classes, failures, valid, best = [], Counter(), Counter(), 0, None
        source.seek(first)
        try:
            for _ in range(args.frames):
                idx, frame = source.read()
                assert frame is not None
                result = pipe.process(idx, source.time_of(idx), frame)
                writer.write(result)
                image = renderer.draw(frame, result, {"hud": False, "bev": False})
                clip.write(image)
                for ob in result.obstacles:
                    classes[ob.cls] += 1
                    if ob.distance_valid:
                        valid += 1
                        assert ob.distance_estimated and ob.distance_source == "ground_selfcal"
                        assert math.isnan(ob.x_m) and math.isnan(ob.y_m)
                    else:
                        failures[ob.distance_note] += 1
                rows.append({"frame": idx, "t_s": result.t_s,
                             "obstacles": [asdict(ob) for ob in result.obstacles],
                             "vehicle_turn_angle_deg": result.vehicle_turn.angle_deg})
                quality = sum((3 if o.cls == "person" else 1) for o in result.obstacles if o.distance_valid)
                if best is None or quality > best[0]:
                    best = (quality, result, image)
            assert not pipe.cam.calibrated and pipe.cam.unit == "h" and pipe.cam.height_m == 1.
            assert valid > 0, f"No valid ranges in {stem}"
            assert best[0] > 0
            cv2.imencode(".png", best[2])[1].tofile(str(args.out / f"{stem}_距离预览.png"))
            if stem == "云E29729_1":
                ui_preview = (best[1], best[2], renderer, pipe.describe(), source.fps)
            reports[stem] = {"frames": len(rows), "class_observations": dict(classes), "valid_distance_observations": valid,
                             "unknown_reasons": dict(failures), "pipeline": pipe.describe(), "results": rows}
            print(stem, "frames", len(rows), "ranges", valid, "classes", dict(classes), flush=True)
        finally:
            writer.close()
            clip.close()
            source.close()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    assert ui_preview is not None
    r, image, renderer, info, fps = ui_preview
    render_ui(r, image, renderer, info, args.out / "距离显示_界面.png", fps)
    (args.out / "source_validation.json").write_text(json.dumps(clean(reports), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved", args.out / "source_validation.json", flush=True)


if __name__ == "__main__":
    main()
