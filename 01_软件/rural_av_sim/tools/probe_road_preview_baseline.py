"""Save current road, steering and historical-yaw evidence for review."""
from __future__ import annotations

import gc
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer

ROOT = APP.parents[1]
DEST = ROOT / "07_整理记录/道路预瞄转向_v0.11.0_20261108/baseline"
CASES = [("云E29729_1", 7648, 7711), ("云E29415_1", 8161, 8224),
         ("云E29729_2", 1777, 1840), ("云E29729_1", 5606, 5669)]


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    summaries = []
    for stem, start, target in CASES:
        video = ROOT / "02_原始数据/行车录像" / (stem + ".mp4")
        src = VideoSource(video)
        pipe = Pipeline(load_config(), video, src.width, src.height)
        renderer = Renderer(pipe.cfg, pipe.cam)
        case = DEST / f"{stem}_{target}"
        case.mkdir(exist_ok=True)
        src.seek(start)
        window = []
        while src.next_idx <= target:
            idx, image = src.read()
            if image is None:
                break
            result = pipe.process(idx, src.time_of(idx), image)
            row = {"frame": idx, "t_s": result.t_s,
                   "road_status": result.road.status,
                   "road_reason": result.road.reason,
                   "road_source": result.road.geometry_source,
                   "road_confidence": result.road.confidence,
                   "road_heading_deg": result.steer.road_heading_deg,
                   "preview_bearing_deg": result.steer.preview_bearing_deg,
                   "preview_x": result.steer.preview_x,
                   "path_reference_deg": result.steer.path_reference_deg,
                   "reference_reason": result.steer.reference_reason,
                   "local_yaw_deg": result.motion.local_turn_angle_deg,
                   "yaw_rate_deg_s": result.motion.yaw_rate_deg_s}
            window.append(clean(row))
            if idx == target:
                rendered = renderer.draw(image, result, {"bev": False})
                for name, im in [("raw.png", image), ("rendered.png", rendered)]:
                    cv2.imencode(".png", im)[1].tofile(str(case / name))
                with (case / "frame.pickle").open("wb") as f:
                    pickle.dump({"result": result, "image": image, "rendered": rendered,
                                 "info": pipe.describe()}, f)
                geometry = {key: getattr(result.road, key) for key in [
                    "coef", "ref_coef", "center_ground", "ref_ground", "center_px", "ref_px",
                    "left_ground", "right_ground", "conf_parts", "x_near", "x_far", "width"]}
                (case / "geometry.json").write_text(json.dumps(clean(geometry), ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(row, ensure_ascii=False), flush=True)
                summaries.append(clean(row))
                (DEST / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        (case / "window.json").write_text(json.dumps(window, ensure_ascii=False, indent=2), encoding="utf-8")
        src.close()
        del pipe, renderer
        gc.collect()


if __name__ == "__main__":
    main()
