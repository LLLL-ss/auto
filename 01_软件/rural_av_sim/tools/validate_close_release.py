"""Verify close-range display in the source or frozen executable and its real Qt GUI."""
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
RECORD = ROOT.parents[1] / "07_整理记录/近距离显示修复_v0.5.4"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29729_1.mp4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    args = parser.parse_args()
    prefix = "exe" if args.exe else "source"
    entry = [str(args.exe.resolve())] if args.exe else [sys.executable, str(ROOT / "packaging/desktop_entry.py")]
    cwd = args.exe.resolve().parent if args.exe else ROOT
    env = {**os.environ, "PYTHONPATH": "" if args.exe else str(ROOT),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    report = dict(version="0.5.4", frozen=bool(args.exe), runs={})

    def run(name, flags):
        out = RECORD / f"{prefix}_{name}.json"
        subprocess.run([*entry, *flags, "--out", str(out)], cwd=cwd, env=env,
                       check=True, timeout=240, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["version"] == "0.5.4" and data["frozen"] == bool(args.exe)
        return out, data

    for name, start, count, extra in (("screenshot", 400, 48, []), ("side", 952, 32, []),
                                       ("bottom", 1605, 16, []), ("fast", 432, 8, ["--fast"]),
                                       ("cpu", 432, 4, ["--cpu"])):
        out, data = run(name, ["--self-test", str(VIDEO), "--start-frame", str(start), "--frames", str(count), *extra])
        assert len(data["frames"]) == count
        obs = [o for f in data["frames"] for o in f["obstacle_ranges"]]
        numeric = [o for o in obs if o["distance_m"] is not None]
        assert numeric and all("（" not in o["distance_text"] and "(" not in o["distance_text"] for o in obs)
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(obs)
        for o, row in zip(obs, rows):
            assert (row["distance_m"] == "") == (o["distance_m"] is None)
            assert row["distance_status"] == o["distance_status"]
            assert row["distance_target"] == o["distance_target"]
            if o["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - o["distance_m"]) < .00501
                assert abs(o["distance_m"] - o["distance_unadjusted_m"] * o["distance_scale"]) < 1e-8
        if name == "screenshot":
            frame = next(f for f in data["frames"] if f["frame"] == 436)
            cars = [o for o in frame["obstacle_ranges"] if o["cls"] == "car" and o["distance_m"] is not None]
            assert any(o["box"][2] >= 1278 and o["distance_status"] == "partial" for o in cars)
            assert any("地面法失效：接地点被另一目标遮挡" in o["distance_note"] for o in cars)
        if name == "side":
            assert any(o["distance_status"] == "partial" for o in numeric)
        if name == "bottom":
            assert any(o["box"][3] >= 717 and o["distance_target"] == "visible_surface" for o in numeric)
        report["runs"][name] = dict(frames=count, observations=len(obs), numeric=len(numeric), csv_matches=True)
        if args.exe:
            source = json.loads((RECORD / f"source_{name}.json").read_text(encoding="utf-8"))
            delta = []
            for a, b in zip(source["frames"], data["frames"]):
                assert a["frame"] == b["frame"] and len(a["obstacle_ranges"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacle_ranges"], b["obstacle_ranges"]):
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    assert x["distance_source"] == y["distance_source"]
                    if x["distance_m"] is not None:
                        delta.append(abs(x["distance_m"] - y["distance_m"]))
            report["runs"][name]["source_max_difference_m"] = max(delta, default=0.)
            assert max(delta, default=0.) < .02
        print(prefix, name, report["runs"][name], flush=True)
    if args.exe:
        _, gui = run("gui", ["--self-test-loading", str(VIDEO), "--seek-frame", "436",
                             "--playback-frames", "16", "--verify-reference-scale"])
        assert gui["worker_stopped"] and gui["controls_enabled"] and all(gui["reference_roundtrip"].values())
        assert gui["distance_list_text"] and "（" not in gui["distance_list_text"]
        assert "约 " in gui["distance_list_text"] and "人工校正" in gui["distance_details"]
        report["gui"] = gui
        report["exe_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD / f"{prefix}_验证汇总.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
