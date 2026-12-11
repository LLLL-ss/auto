"""Compare manual reference adjustment on identical cached real observations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from ruralav.config import deep_merge
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import Obstacle
from probe_near_ranging import clean


def make(data):
    return Obstacle(data["track_id"], data["cls"], data["score"], tuple(data["box"]),
                    data["in_corridor"], data["zone"], data["ttc_s"] or math.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=.55)
    args = parser.parse_args()
    data = json.loads((args.cache / "observations.json").read_text(encoding="utf-8"))
    cam = CameraModel(**data["frames"][0]["camera"])
    rangers = [ObstacleRanger(deep_merge(data["config"], {"obstacles": {"distance": {"reference_scale": s}}}),
                             cam, data["calibration"], data["selfcal"]) for s in (1., args.scale)]
    rows, observations, valid, checks = [], 0, 0, 0
    for frame in data["frames"]:
        for key, value in frame["camera"].items():
            setattr(cam, key, value)
        path = args.cache / f"depth_{frame['frame']}.npz"
        depth = np.load(path)["depth"].astype(np.float32) if path.exists() else None
        pair = []
        for ranger in rangers:
            obs = [make(o) for o in frame["obstacles"]]
            ranger.update(obs, frame["t"], depth)
            pair.append(obs)
        observations += len(pair[0])
        for raw, scaled in zip(*pair):
            assert raw.distance_valid == scaled.distance_valid
            if raw.distance_valid:
                valid += 1
                assert abs(scaled.distance_m - raw.distance_m * args.scale) < 1e-8
                assert abs(scaled.distance_unadjusted_m - raw.distance_m) < 1e-8
                checks += 1
            else:
                assert raw.distance_status == scaled.distance_status
        rows.append(clean({"frame": frame["frame"], "t": frame["t"],
                           "original": [asdict(o) for o in pair[0]],
                           "adjusted": [asdict(o) for o in pair[1]]}))
    summary = {"frames": len(rows), "observations": observations, "numeric": valid,
               "scale": args.scale, "scale_checks_passed": checks,
               "requested_example": {"unadjusted_m": 7.8, "adjusted_m": 7.8 * args.scale,
                                     "display_text": f"约 {7.8 * args.scale:.1f} m（人工校正）"},
               "independent_accuracy_measured": False,
               "target": next(r for r in rows if r["frame"] == 1207)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("observations.json", rows), ("summary.json", summary)):
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k != "target"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
