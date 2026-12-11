"""Compare pretrained detectors on actual frames before choosing an accuracy update."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruralav.config import load_config, resolve_device
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

RECORD = ROOT.parents[1] / "07_整理记录/整体障碍物识别优化_v0.6.0"
VIDEOS = ROOT.parents[1] / "02_原始数据/行车录像"


def main():
    resolve_device(load_config())
    RECORD.mkdir(parents=True, exist_ok=True)
    frames = {}
    for video, idx in [("云E29415_1", 1384), ("云E29415_2", 6785),
                       ("云E29729_1", 750), ("云E29729_1", 970),
                       ("云E29415_1", 688)]:
        cap = cv2.VideoCapture(str(VIDEOS / f"{video}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, image = cap.read()
        cap.release()
        assert ok
        label = f"{video}_{idx}"
        frames[label] = image
        cv2.imencode(".jpg", image)[1].tofile(str(RECORD/f"raw_{label}.jpg"))
    report = {}
    precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
    for name in ("yolo11s", "yolo11m", "yolo26s", "yolo26m"):
        try:
            model = YOLO(str(ROOT/f"models/yolo/{name}.pt"))
        except Exception as exc:
            print(name, str(exc), flush=True)
            report[name] = {"error": str(exc)}
            continue
        classes = [i for i, n in model.names.items() if n in load_config()["obstacles"]["classes"]]
        for size in (640, 960):
            tag = f"{name}_{size}"
            report[tag] = {}
            for label, image in frames.items():
                for _ in range(2):
                    start = time.perf_counter()
                    result = model.predict(image, conf=.1, imgsz=size, classes=classes,
                                           device=0, verbose=False, **precision)[0]
                    wall = (time.perf_counter()-start)*1000
                boxes = result.boxes.data.cpu().numpy()
                report[tag][label] = dict(ms=wall, detections=[dict(cls=model.names[int(row[5])],
                    score=float(row[4]), box=row[:4].tolist()) for row in boxes])
                cv2.imencode(".jpg", result.plot())[1].tofile(str(RECORD/f"probe_{tag}_{label}.jpg"))
                print(tag, label, round(wall, 1), [(model.names[int(r[5])], round(float(r[4]), 2))
                                                  for r in boxes], flush=True)
            (RECORD/"model_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        del model


if __name__ == "__main__":
    main()
