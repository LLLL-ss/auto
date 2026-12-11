"""Validate the frozen near-vehicle release against source and actual GUI playback."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/近车测距优化_v0.5.2"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    exe = args.exe.resolve()
    report = {"version": "0.5.2", "runs": {}, "independent_distance_accuracy_measured": False}
    test_log = (RECORD / "测试日志.txt").read_text(encoding="utf-16" if (RECORD / "测试日志.txt").read_bytes().startswith(b"\xff\xfe") else "utf-8")
    assert "136 passed" in test_log and "FAILED" not in test_log
    report["test_count"] = 136
    source = json.loads((RECORD / "source_default.json").read_text(encoding="utf-8"))
    assert source["success"] and source["version"] == report["version"]
    for mode, start, count, flags in (("default", 952, 32, []),
                                      ("fast", 968, 4, ["--fast"]),
                                      ("cpu", 968, 4, ["--cpu"])):
        out = RECORD / f"exe_{mode}.json"
        with (RECORD / f"exe_{mode}.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(exe), "--self-test", str(VIDEO), "--start-frame", str(start),
                            "--frames", str(count), "--out", str(out), *flags],
                           cwd=exe.parent, timeout=240, check=True, stdout=log, stderr=log,
                           env={**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1",
                                "TRANSFORMERS_OFFLINE": "1"},
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["frozen"] and data["version"] == report["version"]
        assert [f["frame"] for f in data["frames"]] == list(range(start, start + count))
        assert data["pipeline"]["metric_depth"]["available"] == (mode == "default")
        assert not data["pipeline"]["calibrated"]
        target = next(f for f in data["frames"] if f["frame"] == 969)
        partial = [o for o in target["obstacle_ranges"] if o["distance_status"] == "partial"]
        assert partial and all(o["distance_m"] is None and "侧方近车" in o["distance_text"] for o in partial)
        if mode == "default":
            graph = data["pipeline"]["segmentation_inference"]
            assert graph["captured"] and not graph["error"]
            depth = data["pipeline"]["metric_depth"]
            assert depth["sdpa_blocks"] == 12 and depth["depth_only"] and not depth["last_error"]
            assert depth["cuda_graph"]["captured"] and not depth["cuda_graph"]["error"]
            differences = []
            for a, b in zip(source["frames"], data["frames"]):
                assert a["frame"] == b["frame"] and a["status"] == b["status"]
                assert len(a["obstacle_ranges"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacle_ranges"], b["obstacle_ranges"]):
                    for key in ("cls", "track_id", "distance_status", "distance_source", "distance_target"):
                        assert x[key] == y[key], (a["frame"], key, x[key], y[key])
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        differences.append(abs(x["distance_m"] - y["distance_m"]))
            report["source_exe_max_distance_difference_m"] = max(differences, default=0.)
            assert report["source_exe_max_distance_difference_m"] < .02
        observations = [o for f in data["frames"] for o in f["obstacle_ranges"]]
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        for row, ob in zip(rows, observations):
            for key in ("distance_status", "distance_source", "distance_target"):
                assert row[key] == ob[key]
            assert row["x_m"] == row["y_m"] == ""
            assert (row["distance_m"] == "") == (ob["distance_m"] is None)
            if ob["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - ob["distance_m"]) < .00501
        report["runs"][mode] = {"frames": count, "observations": len(observations),
                                  "partial": sum(o["distance_status"] == "partial" for o in observations),
                                  "csv_matches": True, "frame_969_partial": True}
        print(mode, report["runs"][mode], flush=True)
    out = RECORD / "exe_gui.json"
    with (RECORD / "exe_gui.log").open("w", encoding="utf-8") as log:
        subprocess.run([str(exe), "--self-test-loading", str(VIDEO), "--out", str(out),
                        "--seek-frame", "969", "--playback-frames", "16"], cwd=exe.parent,
                       timeout=180, check=True, stdout=log, stderr=log,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    gui = json.loads(out.read_text(encoding="utf-8"))
    assert gui["success"] and gui["frozen"] and gui["version"] == report["version"]
    assert gui["worker_stopped"] and gui["controls_enabled"] and gui["immediate_loading"]
    assert gui["playback"]["backward_seek_completed"]
    assert [f["frame"] for f in gui["playback"]["frames"]] == list(range(977, 993))
    report["gui"] = gui
    report["configs_match"] = all(p.read_bytes() == (exe.parent / "运行资源/configs" / p.name).read_bytes()
                                    for p in (ROOT / "configs").glob("*.yaml"))
    assert report["configs_match"]
    import cv2
    export = next((RECORD / "最终导出检查").glob("*/annotated.mp4"))
    reader = cv2.VideoCapture(str(export))
    count = 0
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        assert frame.shape[:2] == (720, 1280)
        count += 1
    reader.release()
    assert count == 32
    with export.with_name("obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    partial_rows = [r for r in rows if r["distance_status"] == "partial"]
    assert partial_rows and all(r["distance_m"] == "" and r["distance_target"] == "visible_surface" for r in partial_rows)
    report["export"] = {"folder": str(export.parent), "decoded_frames": count,
                         "partial_rows": len(partial_rows), "distance_target_csv": True}
    report["exe_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    report["exe"] = str(exe)
    (RECORD / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GUI fps", gui["playback"]["fps"], "release passed", report["exe_sha256"], flush=True)


if __name__ == "__main__":
    main()
