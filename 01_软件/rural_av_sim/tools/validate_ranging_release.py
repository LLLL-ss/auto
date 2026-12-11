"""Check the actual packaged app, CSV parity, local resources and GUI loading."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/测距优化_v0.5.0"
EXE = ROOT.parent / "自动驾驶视频分析.exe"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = {"version": "0.5.0", "test_count": 117, "runs": {}, "actual_distance_accuracy_measured": False}
    environment = {**os.environ, "PYTHONPATH": ""}
    source = json.loads((RECORD / "回放对比/云E29729_1_observations.json").read_text(encoding="utf-8"))
    for mode, frames, options in [("default", 32, []), ("fast", 12, ["--fast"]), ("cpu", 8, ["--cpu"])]:
        out = RECORD / f"exe_{mode}.json"
        result = subprocess.run([str(EXE), "--self-test", str(VIDEO), "--start-frame", "120", "--frames", str(frames),
                                 "--out", str(out), *options], cwd=EXE.parent, env=environment, timeout=240,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert result.returncode == 0, (mode, result.returncode)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["frozen"] and data["success"] and len(data["frames"]) == frames
        assert not data["pipeline"]["calibrated"] and data["pipeline"]["unit"] == "h"
        assert data["pipeline"]["obstacle_distance"]["method"] == "hybrid"
        assert data["pipeline"]["metric_depth"]["available"] == (mode == "default")
        if mode == "default":
            assert data["pipeline"]["metric_depth"]["model"] == "Metric3D v2 Small"
            assert not data["pipeline"]["metric_depth"]["last_error"]
        observations = [o for row in data["frames"] for o in row["obstacle_ranges"]]
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        for ob, row in zip(observations, rows):
            assert row["distance_status"] == ob["distance_status"]
            assert row["distance_source"] == ob["distance_source"]
            assert row["distance_estimated"] == "1" and row["x_m"] == row["y_m"] == ""
            assert (ob["distance_m"] is None) == (row["distance_m"] == "")
            if ob["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - ob["distance_m"]) <= .00501
                assert ob["distance_text"].startswith("约 ")
                assert math.isfinite(ob["distance_std_m"]) and ob["distance_std_m"] > 0
        if mode == "default":
            errors = []
            for original, packaged in zip(source, data["frames"]):
                assert original["frame"] == packaged["frame"]
                assert len(original["hybrid_depth"]) == len(packaged["obstacle_ranges"])
                for a, b in zip(original["hybrid_depth"], packaged["obstacle_ranges"]):
                    assert a["track_id"] == b["track_id"] and a["cls"] == b["cls"]
                    assert a["distance_status"] == b["distance_status"] and a["distance_source"] == b["distance_source"]
                    assert (a["distance_m"] is None) == (b["distance_m"] is None)
                    if a["distance_m"] is not None:
                        errors.append(abs(a["distance_m"] - b["distance_m"]))
            assert max(errors, default=0) < 1e-3
            report["source_exe_max_difference_m"] = max(errors, default=0)
        report["runs"][mode] = {"frames": frames, "observations": len(observations),
                                  "numeric": sum(o["distance_m"] is not None for o in observations),
                                  "depth_available": data["pipeline"]["metric_depth"]["available"], "csv_matches": True}
        print(mode, report["runs"][mode], flush=True)
    target = RECORD / "exe_loading.json"
    result = subprocess.run([str(EXE), "--self-test-loading", str(VIDEO), "--out", str(target)],
                            cwd=EXE.parent, env=environment, timeout=180,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0
    loading = json.loads(target.read_text(encoding="utf-8"))
    assert loading["success"] and loading["worker_stopped"] and loading["version"] == "0.5.0"
    report["gui_loading"] = loading
    report["exe_sha256"] = digest(EXE)
    weight = ROOT.parent / "运行资源/models/metric3d/metric_depth_vit_small_800k.pth"
    report["weight_sha256"] = digest(weight)
    assert report["weight_sha256"] == "b34b2a2be9148054991cef7e417930e1320602ba7bc503b0ee4e7888543728f6"
    report["configs_match"] = all(digest(p) == digest(ROOT.parent / "运行资源/configs" / p.name) for p in (ROOT / "configs").glob("*.yaml"))
    assert report["configs_match"]
    for name in ("LICENSE", "DINOv2-LICENSE", "PROVENANCE.json"):
        assert digest(ROOT / "third_party/Metric3D" / name) == digest(ROOT.parent / "运行资源/third_party/Metric3D" / name)
    (RECORD / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    release = {"version": "0.5.0", "version_date": "2026-11-06", "executable": str(EXE),
               "bytes": EXE.stat().st_size, "sha256": report["exe_sha256"],
               "checks": "测距优化_v0.5.0/发布验证.json", "build_log": "测距优化_v0.5.0/构建日志.txt",
               "docs": "../01_软件/rural_av_sim/docs/ranging_optimization.md", "backup": "测距优化_v0.5.0/修改前_v0.4.0",
               "runtime_note": "Metric3D v2 Small plus ground fusion; estimated values marked; independent range accuracy not yet measured."}
    for path in (RECORD / "EXE发布信息.json", ROOT.parents[1] / "07_整理记录/EXE发布信息.json"):
        path.write_text(json.dumps(release, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Release passed", report["exe_sha256"], flush=True)


if __name__ == "__main__":
    main()
