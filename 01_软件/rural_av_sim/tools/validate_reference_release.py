"""Verify frozen manual reference distances, CSV and live GUI reversal."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/参考距离校正_v0.5.3"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def run(exe, name, flags):
    output = RECORD / f"exe_{name}.json"
    subprocess.run([str(exe), *flags, "--out", str(output)], cwd=exe.parent, check=True, timeout=240,
                   env={**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["success"] and data["frozen"] and data["version"] == "0.5.3"
    return output, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    exe = args.exe.resolve()
    assert "151 passed" in (RECORD / "测试日志.txt").read_text(encoding="utf-8")
    report = {"version": "0.5.3", "test_count": 151, "scale": .55,
              "accuracy_measured": False, "runs": {}, "exe": str(exe)}
    source = json.loads((RECORD / "source_default.json").read_text(encoding="utf-8"))
    for mode, start, count, extra in (("default", 1184, 40, []),
                                      ("fast", 1206, 4, ["--fast"]),
                                      ("cpu", 1206, 4, ["--cpu"]),
                                      ("partial", 968, 4, [])):
        output, data = run(exe, mode, ["--self-test", str(VIDEO), "--start-frame", str(start), "--frames", str(count), *extra])
        assert len(data["frames"]) == count
        assert data["pipeline"]["obstacle_distance"]["reference_scale"] == .55
        observations = [ob for f in data["frames"] for ob in f["obstacle_ranges"]]
        with output.with_name(output.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        numeric = 0
        for ob, row in zip(observations, rows):
            assert float(row["distance_scale"]) == ob["distance_scale"] == .55
            assert row["distance_status"] == ob["distance_status"]
            assert (row["distance_m"] == "") == (ob["distance_m"] is None)
            if ob["distance_m"] is not None:
                numeric += 1
                assert abs(ob["distance_m"] - ob["distance_unadjusted_m"] * .55) < 1e-8
                assert abs(float(row["distance_m"]) - ob["distance_m"]) < .00501
                assert abs(float(row["distance_unadjusted_m"]) - ob["distance_unadjusted_m"]) < .000051
                assert "人工校正" in ob["distance_text"] and ob["distance_estimated"]
            else:
                assert row["distance_unadjusted_m"] == ""
        assert numeric
        if mode == "default":
            differences = []
            for a, b in zip(source["frames"], data["frames"]):
                assert a["frame"] == b["frame"] and a["status"] == b["status"]
                assert len(a["obstacle_ranges"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacle_ranges"], b["obstacle_ranges"]):
                    for key in ("cls", "track_id", "distance_status", "distance_source", "distance_target"):
                        assert x[key] == y[key]
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        differences.append(abs(x["distance_m"] - y["distance_m"]))
            report["source_exe_max_difference_m"] = max(differences, default=0.)
            assert report["source_exe_max_difference_m"] < .02
            graph, depth = data["pipeline"]["segmentation_inference"], data["pipeline"]["metric_depth"]
            assert graph["captured"] and not graph["error"]
            assert depth["sdpa_blocks"] == 12 and depth["depth_only"] and not depth["last_error"]
            assert depth["cuda_graph"]["captured"] and not depth["cuda_graph"]["error"]
        if mode == "partial":
            target = next(f for f in data["frames"] if f["frame"] == 969)
            assert any(o["distance_status"] == "partial" and o["distance_m"] is None for o in target["obstacle_ranges"])
        report["runs"][mode] = {"frames": count, "observations": len(observations), "numeric": numeric,
                                  "csv_and_scale_match": True}
        print(mode, report["runs"][mode], flush=True)
    _, gui = run(exe, "gui", ["--self-test-loading", str(VIDEO), "--seek-frame", "1207",
                              "--playback-frames", "16", "--verify-reference-scale"])
    assert gui["worker_stopped"] and gui["controls_enabled"] and gui["reference_action_available"]
    assert gui["reference_scale"] == .55 and "55.00%" in gui["reference_label"]
    assert all(gui["reference_roundtrip"].values()) and gui["playback"]["backward_seek_completed"]
    report["gui"] = gui
    import cv2
    video = next((RECORD / "导出检查").glob("*/annotated.mp4"))
    capture, frames = cv2.VideoCapture(str(video)), 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape[:2] == (720, 1280)
        frames += 1
    capture.release()
    assert frames == 32
    with video.with_name("obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric_rows = [row for row in rows if row["distance_m"]]
    assert numeric_rows and all(abs(float(row["distance_m"]) - .55 * float(row["distance_unadjusted_m"])) < .0051
                                for row in numeric_rows)
    report["export"] = {"folder": str(video.parent), "decoded_frames": frames, "numeric_scale_verified": True}
    report["exe_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    (RECORD / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GUI fps", gui["playback"]["fps"], "release passed", report["exe_sha256"], flush=True)


if __name__ == "__main__":
    main()
