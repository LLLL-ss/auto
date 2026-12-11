"""Check the final source/executable, including the actual GUI and exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
RECORD=PROJECT.parents[1]/"07_整理记录/道路几何与走廊优化_v0.7.0"
VIDEOS=PROJECT.parents[1]/"02_原始数据/行车录像"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",type=Path)
    args=parser.parse_args()
    label="exe" if args.exe else "source"
    entry=[str(args.exe.resolve())] if args.exe else [sys.executable,str(PROJECT/"packaging/desktop_entry.py")]
    cwd=args.exe.resolve().parent if args.exe else PROJECT
    env={**os.environ,"PYTHONPATH":"" if args.exe else str(PROJECT),"PYTHONIOENCODING":"utf-8"}
    report={"version":"0.7.0","frozen":bool(args.exe),"cases":{}}
    cases=[("turn","云E29415_1",8268,64,[]),
           ("straight","云E29729_2",4000,32,[]),
           ("fast","云E29415_1",8277,40,["--fast"]),
           ("cpu","云E29415_1",8288,8,["--cpu"])]
    for name,video,start,count,flags in cases:
        target=RECORD/f"{label}_{name}.json"
        subprocess.run([*entry,"--self-test",str(VIDEOS/f"{video}.mp4"),"--start-frame",str(start),
                        "--frames",str(count),"--out",str(target),*flags],cwd=cwd,env=env,
                       timeout=360,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        data=json.loads(target.read_text(encoding="utf-8"))
        assert data["success"] and data["version"]=="0.7.0" and data["frozen"]==bool(args.exe)
        assert len(data["frames"])==count
        assert data["pipeline"]["road_tracking"]["unobserved_corridor"] is False
        for row in data["frames"]:
            if row["status"]=="fail":assert row["corridor_px"] is None
            for key in ["ref_px","corridor_px"]:
                if row[key] is not None:assert np.isfinite(row[key]).all(),(name,row['frame'],key)
            if row["road_geometry_source"]=="motion_guided":assert row["confidence"]<=.4
        if args.exe:
            source=json.loads((RECORD/f"source_{name}.json").read_text(encoding="utf-8"))
            for a,b in zip(source["frames"],data["frames"]):
                for key in ["frame","status","road_reason","road_geometry_source","direction","motion_valid","vehicle_turn_direction"]:
                    assert a[key]==b[key],(name,a['frame'],key)
                for key in ["center_px","ref_px","corridor_px"]:
                    assert (a[key] is None)==(b[key] is None)
                    if a[key] is not None:assert np.allclose(a[key],b[key],atol=1e-7,equal_nan=True),(name,a['frame'],key)
        report["cases"][name]={"frames":count,"guided_frames":sum(r['road_geometry_source']=='motion_guided' for r in data['frames']),
            "curve_frames":sum(r['ref_px'] is not None for r in data['frames']),"source_matches":True if args.exe else None}
        print(label,name,report["cases"][name],flush=True)
    target=RECORD/f"{label}_gui.json"
    subprocess.run([*entry,"--self-test-loading",str(VIDEOS/"云E29415_1.mp4"),"--seek-frame","8293", "--playback-frames","20",
                    "--out",str(target)],cwd=cwd,env=env,timeout=300,check=True,
                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    gui=json.loads(target.read_text(encoding="utf-8"))
    assert gui['success'] and gui['worker_stopped'] and gui['controls_enabled'] and gui['playback']['backward_seek_completed']
    report['gui']={'success':True,'playback_frames':20,'backward_seek_completed':True,'fps':gui['playback']['fps']}
    if args.exe:report['sha256']=hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD/f'{label}_release_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(label,'GUI passed',flush=True)


if __name__=='__main__':main()
