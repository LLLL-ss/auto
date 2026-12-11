"""Run real frames through the complete default pipeline and save review assets."""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from ruralav.config import load_config
from ruralav.export import FrameCSV, PredictionCSV, SteeringCSV
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer

ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/运动预测走廊与转角精度_v0.10.0_20261108"
CASES = [("云E29729_1", 192, 337, [301], "reported_turn"),
         ("云E29729_1", 5637, 5686, [5669], "reported_straight"),
         ("云E29415_1", 8192, 8225, [8224], "other_bend"),
         ("云E29415_2", 3984, 4017, [4016], "other_straight"),
         ("云E29729_2", 1808, 1841, [1840], "other_sharp_turn")]


def main():
    dest = RECORD / "real_pipeline"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    rows = []
    for stem, start, end, targets, label in CASES:
        video = ROOT / "02_原始数据/行车录像" / f"{stem}.mp4"
        src = VideoSource(video)
        pipe = Pipeline(cfg, video, src.width, src.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        case_dir = dest / label
        case_dir.mkdir(exist_ok=True)
        frame_csv = FrameCSV(case_dir / "frames.csv", 12)
        steering_csv = SteeringCSV(case_dir / "steering.csv")
        prediction_csv = PredictionCSV(case_dir / "prediction.csv")
        src.seek(start)
        case = {"case": label, "video": stem, "start": start, "end": end,
                "frames": 0, "prediction_valid": 0, "corridor_visible": 0, "targets": []}
        try:
            while src.next_idx < end:
                idx, image = src.read()
                if image is None:
                    break
                result = pipe.process(idx, src.time_of(idx), image)
                frame_csv.write(result, result.timing_ms)
                steering_csv.write(result)
                prediction_csv.write(result)
                case["frames"] += 1
                case["prediction_valid"] += int(result.prediction.valid)
                case["corridor_visible"] += int(result.corridor_px is not None)
                if result.corridor_px is not None:
                    p = result.corridor_px
                    assert np.isfinite(p).all() and (p >= -.0001).all()
                    assert (p[:, 0] < src.width + .001).all() and (p[:, 1] < src.height + .001).all()
                if idx in targets:
                    annotated = renderer.draw(image, result, {"bev": False})
                    cv2.imencode(".png", annotated)[1].tofile(str(case_dir / f"frame_{idx}.png"))
                    with (case_dir / f"frame_{idx}.pickle").open("wb") as f:
                        pickle.dump({"result": result, "image": image, "rendered": annotated,
                                     "info": pipe.describe()}, f)
                    pred = result.prediction
                    case["targets"].append({"frame": idx, "t_s": result.t_s,
                        "angle_deg": result.vehicle_turn.angle_deg, "yaw_rate_deg_s": pred.yaw_rate_deg_s,
                        "speed_kmh": pred.speed_mps * 3.6, "prediction_valid": pred.valid,
                        "horizon_s": pred.horizon_s, "forward_m": pred.displacement_forward_m,
                        "left_m": pred.displacement_left_m, "reason": pred.reason,
                        "road_status": result.road.status, "corridor_visible": result.corridor_px is not None})
        finally:
            frame_csv.close(); steering_csv.close(); prediction_csv.close(); src.close()
        rows.append(case)
        (dest / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(case, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
