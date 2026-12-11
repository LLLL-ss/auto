"""Compare v0.5.6/v0.5.7 motion using actual frames from established windows."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.motion import VisualMotionTracker
from ruralav.types import Obstacle

RECORD = ROOT.parents[1] / "07_整理记录/转向回正与显示优化_v0.5.7"


def main():
    baseline = RECORD / "修改前_v0.5.6/ruralav/perception/motion.py"
    spec = importlib.util.spec_from_file_location("ruralav.perception._v056_motion", baseline)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    cv2.setNumThreads(4)
    reports = []
    for path in sorted((ROOT.parents[1] / "07_整理记录/识别优化/对比验证/cache").glob("*.npz")):
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            boxes = json.loads(str(data["boxes"]))
            count = len(data["probs"])
        trackers = [cls(load_config(), CameraModel(**meta["camera"]))
                    for cls in (old.VisualMotionTracker, VisualMotionTracker)]
        video = ROOT.parents[1] / "02_原始数据/行车录像" / Path(meta["video"]).name
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["start"])
        rows, mismatches, changed = [], [], []
        try:
            for k in range(count):
                ok, img = cap.read()
                assert ok, (video, k)
                obs = [Obstacle(None, "car", 1., box) for box in boxes[k]]
                idx = meta["start"] + k
                a, b = [tracker.update(img, idx/meta["fps"], obs) for tracker in trackers]
                if (a.valid != b.valid or a.n_inliers != b.n_inliers or
                    not np.isclose(a.yaw_rate_deg_s, b.yaw_rate_deg_s, equal_nan=True) or
                    not np.isclose(a.confidence, b.confidence)):
                    mismatches.append(idx)
                if a.direction != b.direction:
                    changed.append(idx)
                rows.append(dict(frame=idx, valid=b.valid, rate=b.yaw_rate_deg_s,
                                 before_direction=a.direction, after_direction=b.direction,
                                 before_angle=a.turn_angle_deg, after_angle=b.turn_angle_deg))
        finally:
            cap.release()
        reports.append(dict(clip=path.stem, frames=count, valid_frames=sum(r["valid"] for r in rows),
                            motion_observation_mismatches=mismatches, direction_changed_frames=changed,
                            observations=rows))
        print(path.stem, "measurement differences", len(mismatches), "direction changes", len(changed), flush=True)
    report = dict(scope="Actual image regression; no measured yaw ground truth.",
                  windows=len(reports), frames=sum(r["frames"] for r in reports),
                  observation_mismatches=sum(len(r["motion_observation_mismatches"]) for r in reports),
                  results=reports)
    (RECORD / "existing_windows.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert report["observation_mismatches"] == 0, report["observation_mismatches"]


if __name__ == "__main__":
    main()
