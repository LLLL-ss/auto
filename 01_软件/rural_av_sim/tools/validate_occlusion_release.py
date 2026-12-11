"""Verify occluded-bus recovery, distance CSV, and playback in source or EXE."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/遮挡检测优化_v0.5.5"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    prefix = "exe" if args.exe else "source"
    entry = [str(args.exe.resolve())] if args.exe else [sys.executable, str(ROOT / "packaging/desktop_entry.py")]
    cwd = args.exe.resolve().parent if args.exe else ROOT
    env = {**os.environ, "PYTHONPATH": "" if args.exe else str(ROOT),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    report = dict(version="0.5.5", frozen=bool(args.exe), runs={})

    def run(name, flags):
        out = RECORD / f"{prefix}_{name}.json"
        subprocess.run([*entry, *flags, "--out", str(out)], cwd=cwd, env=env,
                       check=True, timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["version"] == "0.5.5" and data["frozen"] == bool(args.exe)
        return out, data

    for name, start, count, extra in (("default", 736, 48, []), ("fast", 736, 24, ["--fast"]),
                                       ("cpu", 736, 8, ["--cpu"])):
        out, data = run(name, ["--self-test", str(VIDEO), "--start-frame", str(start), "--frames", str(count), *extra])
        assert len(data["frames"]) == count
        observations = [ob for frame in data["frames"] for ob in frame["obstacle_ranges"]]
        assert observations and any(ob["distance_m"] is not None for ob in observations)
        tracking = data["pipeline"]["obstacle_tracking"]
        assert tracking["extra_network_passes"] == 0 and tracking["imgsz"] in (480, 640)
        if name != "cpu":
            assert tracking["inference"]["captured"] and tracking["fp16"]
            screenshot = next(frame for frame in data["frames"] if frame["frame"] == 750)
            buses = [ob for ob in screenshot["obstacle_ranges"]
                     if ob["cls"] == "bus" and ob["box"][0] < 400]
            assert len(buses) == 1 and buses[0]["detection_source"] == "detector", buses
            assert .1 < buses[0]["score"] < .35  # recovered real weak observation, original score retained
        else:
            assert data["device"] == "cpu" and not tracking["fp16"]
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        for ob, row in zip(observations, rows):
            assert ob["detection_source"] == row["detection_source"]
            assert abs(float(row["score"]) - ob["score"]) <= .00051
            assert (row["distance_m"] == "") == (ob["distance_m"] is None)
            assert row["x_m"] == row["y_m"] == ""
            if ob["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - ob["distance_m"]) <= .00501
                assert abs(ob["distance_m"] - ob["distance_unadjusted_m"] * ob["distance_scale"]) < 1e-8
            if ob["detection_source"] == "optical_flow":
                assert 0 < ob["observation_age_s"] <= .25 + 1e-8
                assert ob["distance_m"] is None and row["ttc_s"] == ""
        summary = dict(frames=count, observations=len(observations), csv_matches=True,
                       numeric_distances=sum(ob["distance_m"] is not None for ob in observations),
                       flow_observations=sum(ob["detection_source"] == "optical_flow" for ob in observations))
        if name != "cpu":
            summary["screenshot_750_bus_score"] = buses[0]["score"]
            summary["screenshot_750_bus_source"] = buses[0]["detection_source"]
        if args.exe:
            source = json.loads((RECORD / f"source_{name}.json").read_text(encoding="utf-8"))
            differences = []
            for a, b in zip(source["frames"], data["frames"]):
                assert len(a["obstacle_ranges"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacle_ranges"], b["obstacle_ranges"]):
                    assert x["cls"] == y["cls"] and x["detection_source"] == y["detection_source"]
                    assert abs(x["score"] - y["score"]) < .001
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        differences.append(abs(x["distance_m"] - y["distance_m"]))
            summary["source_max_distance_difference_m"] = max(differences, default=0.)
            assert max(differences, default=0.) < .02
        report["runs"][name] = summary
        print(prefix, name, summary, flush=True)
    if not args.no_gui:
        _, gui = run("gui", ["--self-test-loading", str(VIDEO), "--seek-frame", "750",
                             "--playback-frames", "16", "--verify-reference-scale"])
        assert gui["worker_stopped"] and gui["controls_enabled"] and all(gui["reference_roundtrip"].values())
        assert "客车" in gui["distance_details"]
        report["gui"] = gui
        print(prefix, "gui", dict(success=gui["success"], bus_visible=True,
                                   fps=gui["playback"]["fps"],
                                   backward_seek_completed=gui["playback"]["backward_seek_completed"],
                                   worker_stopped=gui["worker_stopped"]), flush=True)
    if args.exe:
        report["exe_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD / f"{prefix}_发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
