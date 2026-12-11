"""Replay the four baseline windows and save road-preview evidence.

Default: 64 consecutive frames per case, including the target frame. GUI
artifacts use saved analysis results and the real MainWindow offscreen; they
do not open a player or process a different frame. No angle ground truth is
assumed. Run only after the road-preview implementation is ready.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "windows" if os.name == "nt" else "offscreen")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer

ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/道路预瞄转向_v0.11.0_20261108"
# Keep identical start/target pairs to probe_road_preview_baseline.py.
CASES = [("云E29729_1", 7648, 7711), ("云E29415_1", 8161, 8224),
         ("云E29729_2", 1777, 1840), ("云E29729_1", 5606, 5669)]
DEFINITION = "visible_road_preview_heading_relative_to_vehicle"


def clean(value):
    """Produce strict JSON: missing observations are null, never NaN."""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    data.tofile(str(path))


def row_for(result):
    turn, measured = result.vehicle_turn, result.measured_vehicle_turn
    return {
        "frame": result.frame_idx, "t_s": result.t_s,
        "valid": turn.valid, "angle_deg": turn.angle_deg,
        "source": turn.source, "status": turn.status, "direction": turn.direction,
        "confidence": turn.confidence, "raw_angle_deg": turn.raw_angle_deg,
        "note": turn.note, "turn_angle_definition": turn.definition,
        "preview_distance_h": turn.preview_distance_h,
        "preview_bearing_deg": turn.preview_bearing_deg, "preview_point_px": turn.preview_point_px,
        "recent_yaw_valid": measured.valid, "recent_yaw_angle_deg": measured.angle_deg,
        "local_yaw_deg": result.motion.local_turn_angle_deg,
        "cumulative_yaw_angle_deg": result.motion.turn_angle_deg,
        "yaw_rate_deg_s": result.motion.yaw_rate_deg_s,
        "road_status": result.road.status, "road_reason": result.road.reason,
        "road_source": result.road.geometry_source, "road_confidence": result.road.confidence,
        "road_heading_deg": result.steer.road_heading_deg,
        "prediction_valid": result.prediction.valid,
        "corridor_visible": result.corridor_px is not None,
        "pipeline_ms": result.timing_ms.get("pipeline"),
    }


def contract_errors(result):
    turn = result.vehicle_turn
    problems = []
    if getattr(result, "road_turn", None) is None:
        problems.append("pipeline did not supply an explicit road_turn")
    if turn.source != "road_preview_heading" or turn.definition != DEFINITION:
        problems.append("primary angle does not use the road-preview definition")
    if turn.valid and (not math.isfinite(turn.angle_deg) or turn.direction not in {"left", "straight", "right"}):
        problems.append("valid primary angle has no finite angle or direction")
    if not turn.valid and math.isfinite(turn.angle_deg):
        problems.append("invalid primary angle must stay empty instead of displaying historical yaw")
    return [{"frame": result.frame_idx, "problem": message} for message in problems]


def window_summary(stem, start, target, rows, elapsed, errors):
    valid = [r for r in rows if r["valid"] and math.isfinite(r["angle_deg"])]
    angles = np.array([r["angle_deg"] for r in valid], dtype=float)
    adjacent = [abs(b["angle_deg"] - a["angle_deg"]) for a, b in zip(rows, rows[1:])
                if a["valid"] and b["valid"] and b["frame"] == a["frame"] + 1]
    result = {
        "video": stem, "start_frame": start, "target_frame": target,
        "expected_frames": target-start+1, "frames": len(rows),
        "valid_frames": len(valid), "valid_ratio": len(valid)/max(1, len(rows)),
        "angle_min_deg": float(angles.min()) if len(angles) else None,
        "angle_max_deg": float(angles.max()) if len(angles) else None,
        "angle_median_deg": float(np.median(angles)) if len(angles) else None,
        "max_adjacent_angle_change_deg": max(adjacent, default=None),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "source_counts": dict(Counter(r["source"] for r in rows)),
        "direction_counts": dict(Counter(r["direction"] for r in rows)),
        "historical_yaw_valid_frames": sum(r["recent_yaw_valid"] for r in rows),
        "invalid_road_with_valid_historical_yaw": sum(not r["valid"] and r["recent_yaw_valid"] for r in rows),
        "prediction_valid_frames": sum(r["prediction_valid"] for r in rows),
        "wall_time_s": elapsed, "contract_errors": errors,
        "target": rows[-1] if rows and rows[-1]["frame"] == target else None,
        "validation_scope": "Same baseline video windows; contract and observed behavior only, without steering/yaw ground truth",
    }
    if len(rows) != target-start+1:
        errors.append({"problem": "window ended before the requested frame count"})
    return result


def make_gui_artifact(case_dir, config_path=None):
    """Render the real GUI from the target pickle and all observed curve rows."""
    # Pipeline imports torch before Qt to preserve Windows DLL load order.
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import Qt
    from ruralav.gui.main_window import MainWindow
    from ruralav.gui.worker import to_qimage

    app = QApplication.instance() or QApplication([])
    with (case_dir / "frame.pickle").open("rb") as stream:
        artifact = pickle.load(stream)
    result = artifact["result"]
    window = MainWindow(config_path)
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1600, 1000)
    try:
        window.setWindowTitle(f"{artifact['video_name']} · 道路预瞄转向（离线分析）")
        window.panel.set_info(artifact["info"])
        window.view.set_image(to_qimage(artifact["rendered"]))
        window.panel.update_result({"result": result, "bev": to_qimage(artifact["bev"]),
                                   "proc_ms": result.timing_ms.get("pipeline", 0.),
                                   "fps": artifact["fps"]})
        window.plot.fps = artifact["fps"]
        for sample in artifact["window_results"]:
            window.plot.add(sample)
        window.slider.setRange(0, artifact["frame_count"]-1)
        window.slider.setValue(result.frame_idx)
        seconds = int(result.t_s)
        duration = int(artifact["frame_count"]/artifact["fps"])
        window.time_label.setText(f"{seconds//60:02d}:{seconds%60:02d} / {duration//60:02d}:{duration%60:02d}  帧 {result.frame_idx}")
        window.statusBar().showMessage("就绪 · 已保存同帧分析结果")
        window.show()
        for _ in range(4):
            app.processEvents()
        if not window.grab().save(str(case_dir / "gui.png")):
            raise IOError("Cannot save offscreen MainWindow screenshot")
        write_json(case_dir / "gui_audit.json", {
            "frame": result.frame_idx, "angle_label": window.panel.labels["turn"].text(),
            "angle_text": window.panel.vals["turn"].text(), "dial_angle_deg": window.panel.dial.angle,
            "direction_text": window.panel.dir_label.text(), "status_text": window.panel.vals["status"].text(),
            "curve_label": window.plot.SERIES[0][1], "curve_target": window.plot.data[result.frame_idx],
            "tab_label": window.angle_tabs.tabText(0),
            "layers": {key: box.isChecked() for key, box in window.layer_boxes.items()},
            "screenshot": "gui.png", "rendering": "real MainWindow populated with saved analysis; hidden Qt window",
        })
    finally:
        window.close()
        app.processEvents()


def replay_case(stem, start, target, output, config_path=None, gui=True):
    video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
    case_dir = output / f"{stem}_{target}"
    case_dir.mkdir(parents=True, exist_ok=True)
    src = VideoSource(video)
    writers, results, rows, errors = [], [], [], []
    pipe = renderer = None
    started = time.perf_counter()
    try:
        pipe = Pipeline(load_config(config_path), video, src.width, src.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        frames = FrameCSV(case_dir / "frames.csv", 12)
        writers.append(frames)
        steering = SteeringCSV(case_dir / "steering.csv")
        writers.append(steering)
        prediction = PredictionCSV(case_dir / "prediction.csv")
        writers.append(prediction)
        src.seek(start)
        while src.next_idx <= target:
            idx, image = src.read()
            if image is None:
                break
            result = pipe.process(idx, src.time_of(idx), image)
            frames.write(result, result.timing_ms)
            steering.write(result)
            prediction.write(result)
            errors.extend(contract_errors(result))
            rows.append(row_for(result))
            results.append(result)
            if idx == target:
                rendered = renderer.draw(image, result, {"bev": False})
                bev = renderer.draw_bev(result, (300, 300))
                save_png(case_dir / "raw.png", image)
                save_png(case_dir / "rendered.png", rendered)
                with (case_dir / "frame.pickle").open("wb") as stream:
                    pickle.dump({"result": result, "image": image, "rendered": rendered, "bev": bev,
                                 "info": pipe.describe(), "window_results": results,
                                 "fps": src.fps, "frame_count": src.frame_count,
                                 "video_name": video.name}, stream)
                geometry = {key: getattr(result.road, key) for key in [
                    "coef", "ref_coef", "center_ground", "ref_ground", "center_px", "ref_px",
                    "left_ground", "right_ground", "conf_parts", "x_near", "x_far", "width"]}
                write_json(case_dir / "geometry.json", geometry)
                write_json(case_dir / "pipeline.json", pipe.describe())
    finally:
        for writer in writers:
            writer.close()
        src.close()
        pipe = renderer = None
        gc.collect()
    summary = window_summary(stem, start, target, rows, time.perf_counter()-started, errors)
    write_json(case_dir / "window.json", rows)
    write_json(case_dir / "summary.json", summary)
    if gui and summary["target"] is not None:
        make_gui_artifact(case_dir, config_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RECORD / "after")
    parser.add_argument("--config", default=None)
    parser.add_argument("--case", action="append", help="Optional case folder name, e.g. 云E29729_1_7711; repeatable")
    parser.add_argument("--no-gui", action="store_true", help="Skip offscreen GUI screenshots")
    parser.add_argument("--gui-only", action="store_true", help="Render GUI from existing after/frame.pickle assets")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for stem, start, target in CASES:
        label = f"{stem}_{target}"
        if args.case and label not in args.case:
            continue
        if args.gui_only:
            make_gui_artifact(args.out / label, args.config)
            print(f"GUI saved: {label}", flush=True)
            continue
        summary = replay_case(stem, start, target, args.out, args.config, not args.no_gui)
        summaries.append(summary)
        write_json(args.out / "summary.json", summaries)
        print(json.dumps(clean(summary), ensure_ascii=False, allow_nan=False), flush=True)
    if not args.gui_only and any(case["contract_errors"] for case in summaries):
        raise SystemExit("Road-preview contract validation failed; inspect after/summary.json")


if __name__ == "__main__":
    main()
