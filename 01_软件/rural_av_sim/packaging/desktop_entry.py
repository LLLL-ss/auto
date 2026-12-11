"""Desktop executable entry, local resources, logs, and release diagnostics."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
from pathlib import Path


def diagnose(argv, app_dir):
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--start-frame", type=int, default=400)
    parser.add_argument("--frames", type=int, default=8)
    args = parser.parse_args(argv)
    from ruralav.config import load_config
    from ruralav import __version__
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    from ruralav.export import ObstacleCSV
    import cv2
    import torch
    source = VideoSource(args.video)
    cfg = load_config("configs/cpu.yaml" if args.cpu else ("configs/fast.yaml" if args.fast else None))
    pipe = Pipeline(cfg, args.video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    source.seek(args.start_frame)
    results = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    obstacle_csv = ObstacleCSV(out.with_name(out.stem + "_obstacles.csv"))
    try:
        for _ in range(args.frames):
            idx, frame = source.read()
            if frame is None:
                raise RuntimeError("Video ended before the requested diagnostic frames")
            result = pipe.process(idx, source.time_of(idx), frame)
            obstacle_csv.write(result)
            annotated = renderer.draw(frame, result)
            results.append({"frame": idx, "status": result.road.status,
                            "road_reason":result.road.reason,
                            "road_geometry_source":result.road.geometry_source,
                            "inferred_row_fraction":result.road.conf_parts.get("inferred_fraction",0.),
                            "center_px":None if result.road.center_px is None else result.road.center_px.tolist(),
                            "ref_px":None if result.road.ref_px is None else result.road.ref_px.tolist(),
                            "corridor_px":None if result.corridor_px is None else result.corridor_px.tolist(),
                            "confidence": result.road.confidence, "direction": result.steer.direction,
                            "heading_deg": result.steer.road_heading_deg,
                            "preview_bearing_deg": result.steer.preview_bearing_deg,
                            "path_reference_deg": result.steer.path_reference_deg,
                            "path_reference_valid": result.steer.path_reference_valid,
                            "reference_status": result.steer.reference_status,
                            "reference_reason": result.steer.reference_reason,
                            "front_wheel_reference_deg": result.steer.front_wheel_deg,
                            "front_wheel_reference_valid": result.steer.front_wheel_reference_valid,
                            "command_reason": result.steer.command_reason,
                            "timing_ms": result.timing_ms, "obstacles": len(result.obstacles),
                            "person_reviews": pipe.person_review.last_reviews,
                            "direction_source":result.steer.direction_source,"road_direction":result.steer.road_direction,
                            "motion_valid":result.motion.valid,"motion_direction":result.motion.direction,
                            "motion_yaw_rate_deg_s":result.motion.yaw_rate_deg_s,
                            "motion_raw_yaw_rate_deg_s":result.motion.raw_yaw_rate_deg_s,
                            "motion_state_reason":result.motion.state_reason,
                            "motion_turn_angle_deg":result.motion.turn_angle_deg,
                            "vehicle_turn_angle_deg":result.vehicle_turn.angle_deg,
                            "vehicle_turn_valid":result.vehicle_turn.valid,
                            "vehicle_turn_direction":result.vehicle_turn.direction,
                            "vehicle_turn_confidence":result.vehicle_turn.confidence,
                            "obstacle_ranges": [{"track_id": o.track_id, "cls": o.cls,
                                "score": o.score, "detection_source": o.detection_source,
                                "observation_age_s": o.observation_age_s,
                                "original_cls": o.original_cls, "classification_source": o.classification_source,
                                "classification_note": o.classification_note,
                                "distance_m": o.distance_m if o.distance_valid else None,
                                "distance_text": o.distance_text, "distance_source": o.distance_source,
                                "distance_estimated": o.distance_estimated, "distance_origin": o.distance_origin,
                                "distance_note": o.distance_note, "box": o.box,
                                "distance_status": o.distance_status, "distance_confidence": o.distance_confidence,
                                "distance_std_m": o.distance_std_m, "distance_ground_m": o.distance_ground_m,
                                "distance_depth_m": o.distance_depth_m, "distance_height_m": o.distance_height_m,
                                "distance_target": o.distance_target,
                                "distance_unadjusted_m": o.distance_unadjusted_m,
                                "distance_scale": o.distance_scale}
                               for o in result.obstacles]})
        cv2.imencode(".jpg", annotated)[1].tofile(str(out.with_suffix(".jpg")))
        report = {"success": True, "frozen": bool(getattr(sys, "frozen", False)), "version": __version__,
                  "executable": sys.executable, "resource_dir": os.environ["RURALAV_RESOURCE_DIR"],
                  "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                  "device": pipe.device, "pipeline": pipe.describe(), "frames": results}
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    finally:
        obstacle_csv.close()
        source.close()
    return 0


def diagnose_loading(argv):
    """Exercise the actual packaged GUI's asynchronous opening and first frame."""
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cpu", action="store_true")
    modes.add_argument("--fast", action="store_true")
    parser.add_argument("--playback-frames", type=int, default=0)
    parser.add_argument("--seek-frame", type=int, default=120)
    parser.add_argument("--verify-reference-scale", action="store_true")
    args = parser.parse_args(argv)
    import time
    from ruralav import pipeline, __version__  # torch before Qt
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    config = "configs/cpu.yaml" if args.cpu else ("configs/fast.yaml" if args.fast else None)
    win = MainWindow(config)
    win.layer_boxes["corridor"].setChecked(True)
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1280, 800)
    win.show()
    report = {"success": False, "frozen": bool(getattr(sys, "frozen", False)), "version": __version__,
              "ui_ticks": 0, "stages": [],
              "reference_scale": win.cfg["obstacles"]["distance"].get("reference_scale", 1.),
              "reference_action_available": win.reference_action.text() == "参考距离比例…"}
    started = time.perf_counter()
    win.open_video(args.video)
    report["immediate_loading"] = win.view.loading and not win.controls.isEnabled()
    win.grab().save(str(out.with_name(out.stem + "_loading.png")))
    playback = {"stage": "initial", "frames": []}

    def observe(payload):
        if not args.playback_frames:
            return
        idx = payload["result"].frame_idx
        if playback["stage"] == "initial":
            playback["stage"] = "seek"
            win.worker.send("seek", args.seek_frame)
        elif playback["stage"] == "seek" and idx == args.seek_frame:
            playback["stage"] = "playing"
            win.worker.send("speed", 0)
            win.worker.send("play")
        elif playback["stage"] == "playing" and idx >= args.seek_frame + 8:
            result = payload["result"]
            playback["frames"].append({"frame": idx, "at_s": time.perf_counter(),
                                       "proc_ms": payload["proc_ms"], "render_ms": payload["render_ms"],
                                       "obstacles": len(result.obstacles)})
            if len(playback["frames"]) == args.playback_frames:
                playback["stage"] = "backward_seek"
                playback["seek_started"] = time.perf_counter()
                win.worker.send("pause")
                win.worker.send("seek", args.seek_frame)
        elif playback["stage"] == "backward_seek" and idx == args.seek_frame:
            playback["stage"] = "scale_original" if args.verify_reference_scale else "complete"
            rows = playback["frames"]
            report["playback"] = {"frames": rows, "backward_seek_completed": True,
                                  "backward_seek_s": time.perf_counter() - playback["seek_started"],
                                  "fps": (len(rows) - 1) / (rows[-1]["at_s"] - rows[0]["at_s"]),
                                  "runtime": win.worker.pipe.describe()}
            if args.verify_reference_scale:
                playback["range_before"] = {o.track_id: o.distance_m for o in payload["result"].obstacles if o.distance_valid}
                win.worker.send("reference_scale", 1.)
        elif playback["stage"] == "scale_original" and idx == args.seek_frame:
            obs = [o for o in payload["result"].obstacles if o.distance_valid]
            report["reference_roundtrip"] = {"unscaled_correct": bool(obs) and all(
                o.distance_scale == 1. and abs(o.distance_m - o.distance_unadjusted_m) < 1e-8 for o in obs)}
            playback["stage"] = "scale_restored"
            win.worker.send("reference_scale", report["reference_scale"])
        elif playback["stage"] == "scale_restored" and idx == args.seek_frame:
            obs = [o for o in payload["result"].obstacles if o.distance_valid]
            report["reference_roundtrip"]["restored_correct"] = bool(obs) and all(
                abs(o.distance_m - playback["range_before"][o.track_id]) < 1e-8 for o in obs)
            playback["stage"] = "complete"

    def connect_observer():
        # open_video schedules worker creation on the next GUI event turn.
        if win.worker is None:
            QTimer.singleShot(1, connect_observer)
        else:
            win.worker.frame_ready.connect(observe)

    QTimer.singleShot(0, connect_observer)
    timer = QTimer()
    timer.setInterval(50)

    def finish():
        report.update(success=True, elapsed_s=time.perf_counter() - started,
                      controls_enabled=win.controls.isEnabled(), overlay_visible=win.view.loading_overlay.isVisible(),
                      loading_timer_active=win.view.loading_timer.isActive())
        report["reference_label"] = win.panel.vals["range_scale"].text()
        report["path_status"] = win.panel.vals["path"].text()
        report["path_reason"] = win.panel.vals["path"].toolTip()
        report["distance_list_text"] = win.panel.vals["distances"].text()
        report["distance_details"] = win.panel.vals["distances"].toolTip()
        if win.worker and win.worker.last:
            displayed = win.worker.last[1]
            report["displayed_frame"] = displayed.frame_idx
            report["displayed_obstacles"] = [{"track_id": ob.track_id, "cls": ob.cls,
                "score": ob.score, "box": ob.box, "original_cls": ob.original_cls,
                "classification_source": ob.classification_source} for ob in displayed.obstacles]
        win.grab().save(str(out.with_name(out.stem + "_ready.png")))
        win.close()

    def poll():
        report["ui_ticks"] += 1
        stage = win.view.loading_stage.text()
        if stage and (not report["stages"] or report["stages"][-1]["stage"] != stage):
            report["stages"].append({"stage": stage, "elapsed_s": round(time.perf_counter() - started, 3)})
        if win.view._img is not None and not win._loading:
            if args.playback_frames and playback["stage"] != "complete":
                return
            timer.stop()
            QTimer.singleShot(150, finish)

    def timeout():
        if not report["success"]:
            timer.stop()
            report["error"] = "GUI loading diagnostic timed out"
            win.close()

    timer.timeout.connect(poll)
    timer.start()
    QTimer.singleShot(120000 if args.playback_frames else 60000, timeout)
    app.exec_()
    report["worker_stopped"] = win.worker is None
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["success"] and report["worker_stopped"] else 1


def main():
    frozen = bool(getattr(sys, "frozen", False))
    app_dir = Path(sys.executable).resolve().parent if frozen else Path(__file__).resolve().parents[1]
    os.environ["RURALAV_RESOURCE_DIR"] = str(app_dir / "运行资源" if frozen else app_dir)
    if frozen:
        os.environ["RURALAV_OUTPUT_DIR"] = str(app_dir / "导出结果")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    logs = app_dir / "运行日志"
    logs.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(logs / "ultralytics")
    log = (logs / "软件运行.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log
    logging.basicConfig(level=logging.INFO, stream=log, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        args = sys.argv[1:]
        if args and args[0] == "--self-test":
            return diagnose(args[1:], app_dir)
        if args and args[0] == "--self-test-loading":
            return diagnose_loading(args[1:])
        # Load torch before Qt to keep Windows DLL initialization reliable.
        from ruralav.gui.app import run_gui
        parser = argparse.ArgumentParser(description="行车视频分析")
        parser.add_argument("video", nargs="?")
        performance = parser.add_mutually_exclusive_group()
        performance.add_argument("--cpu", action="store_true")
        performance.add_argument("--fast", action="store_true", help="使用较小的 B0 模型")
        options = parser.parse_args(args)
        config = "configs/cpu.yaml" if options.cpu else ("configs/fast.yaml" if options.fast else None)
        return run_gui(options.video, config)
    except Exception:
        traceback.print_exc(file=log)
        log.flush()
        if not any(flag in sys.argv for flag in ("--self-test", "--self-test-loading")):
            from PyQt5.QtWidgets import QApplication, QMessageBox
            app = QApplication.instance() or QApplication([])
            QMessageBox.critical(None, "软件启动失败", f"请查看运行日志：\n{logs / '软件运行.log'}\n\n{traceback.format_exc()[-1000:]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
