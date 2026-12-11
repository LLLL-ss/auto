"""Replay cached real observations; report changes without inventing range truth."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ruralav.config import deep_merge, load_config
from ruralav.export import ObstacleCSV, VideoOut
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.viz.render import Renderer
from probe_near_ranging import clean


def make_obstacle(data):
    return Obstacle(data["track_id"], data["cls"], data["score"], tuple(data["box"]),
                    data["in_corridor"], data["zone"], data["ttc_s"] or math.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads((args.cache / "observations.json").read_text(encoding="utf-8"))
    cam = CameraModel(**data["frames"][0]["camera"])
    cfg = deep_merge(data["config"], {"obstacles": {"distance": {
        "near_vehicle": load_config()["obstacles"]["distance"]["near_vehicle"]}}})
    ranger = ObstacleRanger(cfg, cam, data["calibration"], data["selfcal"])
    renderer = Renderer(cfg, cam)
    writer = ObstacleCSV(args.out / "obstacles.csv")
    rows, times, samples = [], [], []
    for row in data["frames"]:
        for key, value in row["camera"].items():
            setattr(cam, key, value)
        obstacles = [make_obstacle(o) for o in row["obstacles"]]
        path = args.cache / f"depth_{row['frame']}.npz"
        depth = np.load(path)["depth"].astype(np.float32) if path.exists() else None
        started = time.perf_counter()
        ranger.update(obstacles, row["t"], depth)
        times.append((time.perf_counter() - started) * 1000)
        result = FrameResult(row["frame"], row["t"], RoadGeometry(), SteeringOutput(), obstacles)
        writer.write(result)
        rows.append(clean({"frame": row["frame"], "t": row["t"], "before": row["obstacles"],
                           "after": [asdict(o) for o in obstacles]}))
        image_path = args.cache / f"raw_{row['frame']}.jpg"
        if image_path.exists():
            frame = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            after = renderer.draw(frame, result, {"hud": False, "bev": False, "mask": False})
            before = copy.copy(result)
            before.obstacles = [make_obstacle(o) for o in row["obstacles"]]
            for old, saved in zip(before.obstacles, row["obstacles"]):
                for key, value in saved.items():
                    if value is not None:
                        setattr(old, key, value)
            old_image = renderer.draw(frame, before, {"hud": False, "bev": False, "mask": False})
            combined = np.concatenate((cv2.resize(old_image, (960, 540)), cv2.resize(after, (960, 540))), axis=1)
            renderer.tp.panel(combined, (0, 0, 1920, 40), [
                (12, 4, "修改前：框底/车身中部融合", 24, (255, 255, 255)),
                (972, 4, "修改后：近侧可见车身 + 侧边截断提示", 24, (255, 255, 255))])
            cv2.imencode(".jpg", combined)[1].tofile(str(args.out / f"comparison_{row['frame']}.jpg"))
            cv2.imencode(".jpg", after)[1].tofile(str(args.out / f"after_{row['frame']}.jpg"))
            if row["frame"] in (968, 969, 970):
                samples.append(rows[-1])
    writer.close()
    observations = [o for row in rows for o in row["after"]]
    partial = [o for o in observations if o["distance_status"] == "partial"]
    assert partial and all(o["distance_m"] is None for o in partial)
    assert all(o["x_m"] is None and o["y_m"] is None for o in observations)
    target = next(row for row in rows if row["frame"] == 969)
    close = [o for o in target["after"] if o["box"][2] > 1270 and o["box"][3] > 650]
    assert close and all(o["distance_status"] == "partial" for o in close)
    stats = {"frames": len(rows), "observations": len(observations), "partial_near_observations": len(partial),
             "near_surface_observations": sum(o["distance_target"] == "visible_surface" for o in observations),
             "numeric_before": sum(o["distance_m"] is not None for row in rows for o in row["before"]),
             "numeric_after": sum(o["distance_m"] is not None for o in observations),
             "ranger_wall_p50_ms": float(np.median(times)), "ranger_wall_p95_ms": float(np.percentile(times, 95)),
             "independent_distance_accuracy_measured": False, "target_frames": samples}
    (args.out / "observations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "target_frames"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
