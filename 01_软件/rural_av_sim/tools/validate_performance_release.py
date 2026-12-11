"""Verify the shipped executable, mode fallbacks, CSV and real GUI playback."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/播放性能优化_v0.5.1"
EXE = ROOT.parent / "自动驾驶视频分析.exe"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def main():
    report = {"version": "0.5.1", "test_count": 121, "runs": {}}
    source = json.loads((RECORD / "optimized.json").read_text(encoding="utf-8"))["windows"][0]["frames"]
    for mode, count, flags in (("default", 56, []), ("fast", 8, ["--fast"]), ("cpu", 4, ["--cpu"])):
        out = RECORD / f"exe_{mode}.json"
        subprocess.run([str(EXE), "--self-test", str(VIDEO), "--start-frame", "120", "--frames", str(count),
                        "--out", str(out), *flags], cwd=EXE.parent, timeout=240, check=True,
                       env={**os.environ, "PYTHONPATH": ""},
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["frozen"] and len(data["frames"]) == count
        assert data["pipeline"]["metric_depth"]["available"] == (mode == "default")
        assert not data["pipeline"]["calibrated"] and data["pipeline"]["unit"] == "h"
        if mode == "default":
            for key in ("segmentation_inference", "refinement_inference"):
                graph = data["pipeline"][key]
                assert graph["captured"] and not graph["error"]
            depth = data["pipeline"]["metric_depth"]
            assert depth["sdpa_blocks"] == 12 and depth["depth_only"]
            assert depth["cuda_graph"]["captured"] and not depth["cuda_graph"]["error"]
            assert not depth["last_error"]
            differences = []
            for a, b in zip(source, data["frames"][8:]):
                assert a["frame"] == b["frame"] and a["road_status"] == b["status"]
                assert len(a["obstacles"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacles"], b["obstacle_ranges"]):
                    assert (x["cls"], x["track_id"]) == (y["cls"], y["track_id"])
                    assert x["status"] == y["distance_status"] and x["source"] == y["distance_source"]
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        differences.append(abs(x["distance_m"] - y["distance_m"]))
            report["source_exe_max_distance_difference_m"] = max(differences, default=0.)
            assert report["source_exe_max_distance_difference_m"] < 1e-3
        observations = [o for frame in data["frames"] for o in frame["obstacle_ranges"]]
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        for row, ob in zip(rows, observations):
            assert row["distance_status"] == ob["distance_status"]
            assert row["distance_source"] == ob["distance_source"]
            assert row["x_m"] == row["y_m"] == ""
            assert (row["distance_m"] == "") == (ob["distance_m"] is None)
            if ob["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - ob["distance_m"]) < .00501
                assert math.isfinite(ob["distance_std_m"]) and ob["distance_estimated"]
        report["runs"][mode] = {"frames": count, "observations": len(observations),
                                  "numeric": sum(o["distance_m"] is not None for o in observations),
                                  "csv_matches": True}
        print(mode, report["runs"][mode], flush=True)
    out = RECORD / "exe_playback.json"
    subprocess.run([str(EXE), "--self-test-loading", str(VIDEO), "--out", str(out), "--playback-frames", "48"],
                   cwd=EXE.parent, timeout=180, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    gui = json.loads(out.read_text(encoding="utf-8"))
    assert gui["success"] and gui["frozen"] and gui["version"] == report["version"]
    assert gui["worker_stopped"] and gui["controls_enabled"] and gui["immediate_loading"]
    assert gui["playback"]["backward_seek_completed"]
    assert [f["frame"] for f in gui["playback"]["frames"]] == list(range(128, 176))
    report["gui"] = gui
    resources = ROOT.parent / "运行资源/configs"
    report["configs_match"] = all(p.read_bytes() == (resources / p.name).read_bytes()
                                    for p in (ROOT / "configs").glob("*.yaml"))
    assert report["configs_match"]
    report["exe_sha256"] = hashlib.sha256(EXE.read_bytes()).hexdigest()
    (RECORD / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GUI fps", gui["playback"]["fps"], "release passed", report["exe_sha256"], flush=True)


if __name__ == "__main__":
    main()
