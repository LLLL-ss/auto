"""Validate installed EXE motion against source, three modes, and actual GUI playback."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/转向回正与显示优化_v0.5.7"
VIDEO = ROOT.parents[1] / "02_原始数据/行车录像/云E29415_1.mp4"
EXE = ROOT.parent / "自动驾驶视频分析.exe"


def main():
    report = dict(version="0.5.7", exe=str(EXE), sha256=hashlib.sha256(EXE.read_bytes()).hexdigest(), runs={})

    def run(label, flags):
        out = RECORD / f"exe_{label}.json"
        subprocess.run([str(EXE), *flags, "--out", str(out)], cwd=EXE.parent,
                       env={**os.environ, "PYTHONPATH": ""}, check=True, timeout=240,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["frozen"] and data["version"] == "0.5.7", data
        return data

    default = run("default", ["--self-test", str(VIDEO), "--start-frame", "0", "--frames", "689"])
    source = json.loads((RECORD / "after_云E29415_1_0.json").read_text(encoding="utf-8"))["frames"][:689]
    diffs = []
    for a, b in zip(source, default["frames"]):
        assert a["frame"] == b["frame"] and a["valid"] == b["vehicle_turn_valid"]
        assert a["direction"] == b["vehicle_turn_direction"]
        if a["valid"]:
            diffs.append(abs(a["angle"] - b["vehicle_turn_angle_deg"]))
    assert len(default["frames"]) == 689 and max(diffs, default=0.) < 1e-8
    target = default["frames"][688]
    assert target["vehicle_turn_direction"] == "straight" and target["vehicle_turn_angle_deg"] == 0.
    report["runs"]["default"] = dict(frames=689, source_max_angle_difference_deg=max(diffs),
        screenshot_direction=target["vehicle_turn_direction"], screenshot_angle=target["vehicle_turn_angle_deg"])
    print("default prefix and screenshot passed", flush=True)
    for mode in ("fast", "cpu"):
        data = run(mode, ["--self-test", str(VIDEO), "--start-frame", "672", "--frames", "24", f"--{mode}"])
        comparison = json.loads((RECORD/f"source_{mode}.json").read_text(encoding="utf-8"))
        assert len(data["frames"]) == len(comparison["frames"]) == 24
        for a, b in zip(comparison["frames"], data["frames"]):
            for key in ("vehicle_turn_valid", "vehicle_turn_direction"):
                assert a[key] == b[key]
            if a["vehicle_turn_valid"]:
                assert abs(a["vehicle_turn_angle_deg"]-b["vehicle_turn_angle_deg"]) < 1e-8
        report["runs"][mode] = dict(frames=24, source_matches=True)
        print(mode, "passed", flush=True)
    gui = run("gui", ["--self-test-loading", str(VIDEO), "--seek-frame", "672", "--playback-frames", "32"])
    assert gui["worker_stopped"] and gui["controls_enabled"] and gui["playback"]["backward_seek_completed"]
    before = json.loads((RECORD/"before_gui.json").read_text(encoding="utf-8"))
    report["gui"] = dict(fps=gui["playback"]["fps"], before_fps=before["playback"]["fps"],
                         maximum_processing_ms=max(r["proc_ms"] for r in gui["playback"]["frames"]),
                         before_maximum_processing_ms=max(r["proc_ms"] for r in before["playback"]["frames"]),
                         playback_frames=32, backward_seek_completed=True, worker_stopped=True)
    (RECORD / "发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
