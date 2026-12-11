"""Verify v0.9.0 source, installed executable, reference exports, and actual GUI."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT.parents[1]/"07_整理记录/转向响应与实时性_v0.9.0"
VIDEO = PROJECT.parents[1]/"02_原始数据/行车录像/云E29729_2.mp4"


def equivalent(a,b):
    for key in ["frame","status","road_geometry_source","reference_status","reference_reason",
                "path_reference_valid","front_wheel_reference_valid","command_reason","vehicle_turn_direction"]:
        assert a[key] == b[key], (key,a[key],b[key])
    for key in ["preview_bearing_deg","path_reference_deg","front_wheel_reference_deg","vehicle_turn_angle_deg"]:
        x,y = a[key],b[key]
        assert (math.isnan(x) and math.isnan(y)) or abs(x-y)<1e-7,(key,x,y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",type=Path)
    args = parser.parse_args()
    label = "exe" if args.exe else "source"
    entry = [str(args.exe.resolve())] if args.exe else [sys.executable,"-X","utf8",str(PROJECT/"packaging/desktop_entry.py")]
    cwd = args.exe.resolve().parent if args.exe else PROJECT
    env = {**os.environ,"PYTHONPATH":"" if args.exe else str(PROJECT),"PYTHONUTF8":"1"}
    report = {"version":"0.9.0","frozen":bool(args.exe),"cases":{}}
    for name,count,flags in [("default",20,[]),("fast",12,["--fast"]),("cpu",6,["--cpu"]),("turn",305,[])]:
        output = RECORD/f"{label}_{name}.json"
        video = PROJECT.parents[1]/"02_原始数据/行车录像/云E29415_1.mp4" if name=="turn" else VIDEO
        start = "384" if name=="turn" else "4000"
        subprocess.run([*entry,"--self-test",str(video),"--start-frame",start,"--frames",str(count),
                        "--out",str(output),*flags],cwd=cwd,env=env,check=True,timeout=300,
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        data = json.loads(output.read_text(encoding="utf-8"))
        assert data["success"] and data["version"]=="0.9.0" and data["frozen"]==bool(args.exe)
        assert len(data["frames"])==count
        assert data["pipeline"]["steering_reference"]["visible_path_only"] is True
        assert not any(r["front_wheel_reference_valid"] for r in data["frames"])
        if args.exe:
            source = json.loads((RECORD/f"source_{name}.json").read_text(encoding="utf-8"))
            for a,b in zip(source["frames"],data["frames"]): equivalent(a,b)
        report["cases"][name] = {"frames":count,"valid_path_reference_frames":sum(r["path_reference_valid"] for r in data["frames"]),
                                "source_matches":bool(args.exe)}
        if name=="turn":
            target = next(r for r in data["frames"] if r["frame"]==667)
            assert target["vehicle_turn_direction"]=="straight",target
        print(label,name,"passed",flush=True)
    output = RECORD/f"{label}_gui.json"
    subprocess.run([*entry,"--self-test-loading",str(VIDEO),"--seek-frame","4000","--playback-frames","8",
                    "--out",str(output)],cwd=cwd,env=env,check=True,timeout=300,
                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    gui = json.loads(output.read_text(encoding="utf-8"))
    assert gui["success"] and gui["controls_enabled"] and gui["worker_stopped"] and gui["playback"]["backward_seek_completed"]
    report["gui"] = {"loading":True,"playback_frames":8,"backward_seek":True,"worker_stopped":True}
    if args.exe: report["exe_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD/f"{label}_release_validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(label,"GUI passed",flush=True)


if __name__ == "__main__":
    main()
