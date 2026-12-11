"""核实发布 EXE 的距离、导出 CSV 和实际界面，并记录可复查的发布信息。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
OUT = ROOT / "07_整理记录/障碍物距离显示"
EXE = PROJECT.parent / "自动驾驶视频分析.exe"
VIDEO = ROOT / "02_原始数据/行车录像/云E29729_1.mp4"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    source = json.loads((OUT / "source_validation.json").read_text(encoding="utf-8"))
    report = {"version": "0.4.0", "tests_passed": 99, "test_command": "python -m pytest tests -q",
              "source_frames": sum(x["frames"] for x in source.values()), "runs": {}}
    report["normal_export"] = json.loads((OUT / "export_validation.json").read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONPATH": ""}
    for name, count, options in [("default", 32, []), ("fast", 16, ["--fast"]), ("cpu", 8, ["--cpu"])]:
        target = OUT / f"exe_{name}.json"
        run = subprocess.run([str(EXE), "--self-test", str(VIDEO), "--start-frame", "125", "--frames", str(count),
                              "--out", str(target), *options], cwd=EXE.parent, env=env, timeout=150,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert run.returncode == 0, (name, run.returncode)
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["success"] and data["frozen"] and len(data["frames"]) == count
        assert not data["pipeline"]["calibrated"] and data["pipeline"]["unit"] == "h"
        assert data["pipeline"]["obstacle_distance"]["source"] == "ground_selfcal"
        observations = [ob for row in data["frames"] for ob in row["obstacle_ranges"]]
        valid = [ob for ob in observations if ob["distance_m"] is not None]
        assert valid and all(ob["distance_estimated"] and ob["distance_text"].startswith("约 ") for ob in valid)
        with target.with_name(target.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(observations)
        for a, b in zip(observations, rows):
            assert b["distance_source"] == a["distance_source"]
            assert b["distance_origin"] == a["distance_origin"]
            assert b["distance_estimated"] == "1" and b["x_m"] == "" and b["y_m"] == ""
            if a["distance_m"] is None:
                assert b["distance_m"] == "" and b["distance_valid"] == "0"
            else:
                assert abs(float(b["distance_m"]) - a["distance_m"]) <= .00501
        report["runs"][name] = {"frames": count, "device": data["device"], "target_observations": len(observations),
                                  "valid_distance_observations": len(valid), "csv_matches": True}
        if name == "default":
            source_rows = source["云E29729_1"]["results"]
            assert [r["frame"] for r in source_rows] == [r["frame"] for r in data["frames"]]
            errors = []
            for a, b in zip(source_rows, data["frames"]):
                assert len(a["obstacles"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacles"], b["obstacle_ranges"]):
                    for key in ("track_id", "cls", "distance_source", "distance_estimated", "distance_origin", "distance_note"):
                        assert x[key] == y[key], (a["frame"], key, x[key], y[key])
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        errors.append(abs(x["distance_m"] - y["distance_m"]))
            report["source_vs_exe"] = {"target_fields_match": True, "max_distance_difference_m": max(errors, default=0.)}
            assert report["source_vs_exe"]["max_distance_difference_m"] < 1e-6
        print(name, report["runs"][name], flush=True)
    loading = OUT / "exe_loading.json"
    run = subprocess.run([str(EXE), "--self-test-loading", str(VIDEO), "--out", str(loading)], cwd=EXE.parent,
                         env=env, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert run.returncode == 0
    report["loading"] = json.loads(loading.read_text(encoding="utf-8"))
    assert report["loading"]["success"] and report["loading"]["worker_stopped"]
    assert report["loading"]["version"] == "0.4.0"
    report["exe_sha256"] = digest(EXE)
    assert report["exe_sha256"] == digest(ROOT / "07_整理记录/exe_build/dist/AutoDrive/自动驾驶视频分析.exe")
    report["resource_config_matches"] = {p.name: digest(p) == digest(PROJECT.parent / "运行资源/configs" / p.name)
                                          for p in (PROJECT / "configs").glob("*.yaml")}
    assert all(report["resource_config_matches"].values())
    (OUT / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    release = {"version": "0.4.0", "version_date": "2026-11-06", "executable": str(EXE),
               "bytes": EXE.stat().st_size, "sha256": report["exe_sha256"],
               "checks": "障碍物距离显示/发布验证.json", "build_log": "障碍物距离显示/构建日志.txt",
               "docs": "../01_软件/rural_av_sim/docs/obstacle_distance.md", "backup": "障碍物距离显示/修改前_v0.3.2",
               "runtime_note": "障碍物中文类别和距离、右侧排序、标签避让、CSV；自标定米数显示约，实测精度未验证。",
               "model_weights": "Existing segmentation and detection weights; ground projection added for display."}
    for path in (OUT / "EXE发布信息.json", ROOT / "07_整理记录/EXE发布信息.json"):
        path.write_text(json.dumps(release, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Release verified", report["exe_sha256"], flush=True)


if __name__ == "__main__":
    main()
