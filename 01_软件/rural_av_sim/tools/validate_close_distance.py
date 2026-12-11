"""Compare current ranging with a saved baseline on identical video observations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from ruralav.config import load_config
from ruralav.export import ObstacleCSV
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def objects(row):
    return [Obstacle(o["track_id"], o["cls"], o["score"], tuple(o["box"]),
                     o["in_corridor"], o["zone"], o["ttc_s"] if o["ttc_s"] is not None else math.inf)
            for o in row["obstacles"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--baseline", type=Path, required=True, help="Saved ranging.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads((args.cache / "observations.json").read_text(encoding="utf-8"))
    name = "ruralav.perception._baseline_ranging"
    spec = importlib.util.spec_from_file_location(name, args.baseline)
    previous = importlib.util.module_from_spec(spec)
    sys.modules[name] = previous
    spec.loader.exec_module(previous)
    cam = CameraModel(**data["frames"][0]["camera"])
    cfg = load_config()
    results = {}
    for mode in ("depth", "geometry"):
        old = previous.ObstacleRanger(cfg, cam, data["calibration"], data["selfcal"])
        new = ObstacleRanger(cfg, cam, data["calibration"], data["selfcal"])
        stats = dict(frames=0, observations=0, numeric_before=0, numeric_after=0,
                     recovered=0, lost=0, side_recovered=0, bottom_recovered=0,
                     unchanged_max_difference_m=0.)
        rows, durations = [], []
        writer = ObstacleCSV(args.out / f"{mode}_obstacles.csv")
        try:
            for row in data["frames"]:
                for key, value in row["camera"].items():
                    setattr(cam, key, value)
                path = args.cache / f"depth_{row['frame']}.npz"
                depth = np.load(path)["depth"].astype(np.float32) if mode == "depth" and path.exists() else None
                before, after = objects(row), objects(row)
                old.update(before, row["t"], depth)
                started = time.perf_counter()
                new.update(after, row["t"], depth)
                durations.append((time.perf_counter() - started) * 1000)
                stats["frames"] += 1
                stats["observations"] += len(after)
                for a, b in zip(before, after):
                    stats["numeric_before"] += int(a.distance_valid)
                    stats["numeric_after"] += int(b.distance_valid)
                    if b.distance_valid:
                        assert "（" not in b.distance_text and "(" not in b.distance_text
                        assert math.isclose(b.distance_m, np.hypot(b.distance_forward_m, b.distance_lateral_m), rel_tol=1e-12)
                        assert abs(b.distance_m - b.distance_unadjusted_m * b.distance_scale) < 1e-8
                    assert math.isnan(b.x_m) and math.isnan(b.y_m)
                    if b.distance_valid and not a.distance_valid:
                        stats["recovered"] += 1
                        stats["side_recovered"] += int(new._partial_near_vehicle(b))
                        stats["bottom_recovered"] += int(b.box[3] >= cam.height - 3)
                    if a.distance_valid and not b.distance_valid:
                        stats["lost"] += 1
                    if a.distance_valid and b.distance_valid and b.distance_target == a.distance_target == "ground_contact":
                        stats["unchanged_max_difference_m"] = max(stats["unchanged_max_difference_m"], abs(a.distance_m - b.distance_m))
                writer.write(FrameResult(row["frame"], row["t"], RoadGeometry(), SteeringOutput(), after))
                rows.append(clean(dict(frame=row["frame"], t=row["t"],
                                       before=[asdict(o) for o in before], after=[asdict(o) for o in after])))
        finally:
            writer.close()
        assert stats["recovered"] > 0 and stats["lost"] == 0, stats
        stats["ranger_p50_ms"] = float(np.median(durations))
        stats["ranger_p95_ms"] = float(np.percentile(durations, 95))
        results[mode] = stats
        (args.out / f"{mode}_observations.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    results["independent_distance_accuracy_measured"] = False
    (args.out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
