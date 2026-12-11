"""Compare the previous ranger on identical detections/depth across four videos."""
from __future__ import annotations

import copy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RECORD = ROOT.parents[1] / "07_整理记录/近车测距优化_v0.5.2"

from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from probe_near_ranging import clean


def main():
    name = "ruralav.perception.ranging_previous"
    spec = importlib.util.spec_from_file_location(name, RECORD / "修改前_v0.5.1/ruralav/perception/ranging.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules[name] = old
    spec.loader.exec_module(old)
    report = {"independent_distance_accuracy_measured": False, "videos": {}}
    for stem, first in (("云E29415_1", 1198), ("云E29415_2", 202), ("云E29729_1", 120), ("云E29729_2", 2865)):
        source = VideoSource(ROOT.parents[1] / f"02_原始数据/行车录像/{stem}.mp4")
        pipe = Pipeline(load_config(), source.path, source.width, source.height)
        baseline = old.ObstacleRanger(pipe.cfg, pipe.cam, pipe.calib, pipe.selfcal)
        update = pipe.ranger.update
        rows = []

        def compare(obstacles, t, depth=None):
            before = copy.deepcopy(obstacles)
            baseline.update(before, t, depth)
            update(obstacles, t, depth)
            rows.append(clean({"time_s": t, "before": [asdict(o) for o in before],
                               "after": [asdict(o) for o in obstacles]}))

        pipe.ranger.update = compare
        source.seek(first)
        try:
            for _ in range(32):
                idx, frame = source.read()
                assert frame is not None
                pipe.process(idx, source.time_of(idx), frame)
        finally:
            source.close()
        before = [o for row in rows for o in row["before"]]
        after = [o for row in rows for o in row["after"]]
        stats = {"frames": len(rows), "observations": len(after),
                 "numeric_before": sum(o["distance_m"] is not None for o in before),
                 "numeric_after": sum(o["distance_m"] is not None for o in after),
                 "partial_near": sum(o["distance_status"] == "partial" for o in after),
                 "near_surface": sum(o["distance_target"] == "visible_surface" for o in after)}
        same = []
        for a, b in zip(before, after):
            assert (a["box"], a["track_id"], a["cls"]) == (b["box"], b["track_id"], b["cls"])
            if b["distance_status"] == "partial":
                assert b["distance_m"] is None
            if a["distance_m"] is not None and b["distance_m"] is not None:
                same.append(abs(a["distance_m"] - b["distance_m"]))
            assert b["x_m"] is None and b["y_m"] is None
        stats["common_numeric_max_change_m"] = max(same, default=0.)
        report["videos"][stem] = stats
        (RECORD / f"regression_{stem}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(stem, stats, flush=True)
        del pipe, baseline
    (RECORD / "四段录像回归.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
