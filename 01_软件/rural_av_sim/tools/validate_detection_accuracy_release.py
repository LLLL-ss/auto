"""Check installed/current-frame detection across GPU, CPU, fast mode and GUI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RECORD=ROOT.parents[1]/"07_整理记录/整体障碍物识别优化_v0.6.0"
VIDEOS=ROOT.parents[1]/"02_原始数据/行车录像"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",type=Path)
    args=parser.parse_args()
    prefix="exe" if args.exe else "source"
    entry=[str(args.exe.resolve())] if args.exe else [sys.executable,str(ROOT/"packaging/desktop_entry.py")]
    cwd=args.exe.resolve().parent if args.exe else ROOT
    env={**os.environ,"PYTHONPATH":"" if args.exe else str(ROOT)}
    report=dict(version="0.6.0",frozen=bool(args.exe),runs={})

    def run(name,flags):
        out=RECORD/f"{prefix}_{name}.json"
        subprocess.run([*entry,*flags,"--out",str(out)],cwd=cwd,env=env,check=True,timeout=300,
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        data=json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["version"]=="0.6.0" and data["frozen"]==bool(args.exe)
        return data

    cases=[("stones","云E29415_1",1344,64,[],1384),
           ("person","云E29415_2",6768,24,[],6785),
           ("bus","云E29729_1",736,24,[],750),
           ("truck","云E29415_1",672,32,[],688),
           ("fast","云E29415_1",1344,48,["--fast"],1384),
           ("cpu","云E29415_1",1376,12,["--cpu"],1384)]
    for name,video,start,count,flags,target in cases:
        data=run(name,["--self-test",str(VIDEOS/f"{video}.mp4"),"--start-frame",str(start),"--frames",str(count),*flags])
        assert len(data["frames"])==count
        target_row=next(row for row in data["frames"] if row["frame"]==target)
        obs=target_row["obstacle_ranges"]
        if name in ("stones","fast","cpu"):
            assert not any(ob["cls"] in {"cow","horse","sheep","dog"} for ob in obs),obs
        elif name=="person":
            assert any(o["cls"]=="person" and 680<o["box"][0]<740 for o in obs)
            assert not any(o["cls"]=="person" and 780<o["box"][0]<825 for o in obs)
        elif name=="bus":
            assert any(o["cls"]=="bus" and o["box"][0]<400 for o in obs)
        elif name=="truck":assert any(o["cls"]=="truck" for o in obs),obs
        if args.exe:
            source=json.loads((RECORD/f"source_{name}.json").read_text(encoding="utf-8"))
            for a,b in zip(source["frames"],data["frames"]):
                assert a["vehicle_turn_valid"]==b["vehicle_turn_valid"]
                assert a["vehicle_turn_direction"]==b["vehicle_turn_direction"]
                if a["vehicle_turn_valid"]:
                    assert abs(a["vehicle_turn_angle_deg"]-b["vehicle_turn_angle_deg"])<1e-7
                assert len(a["obstacle_ranges"])==len(b["obstacle_ranges"])
                for x,y in zip(a["obstacle_ranges"],b["obstacle_ranges"]):
                    for key in ("track_id","cls","score","box","detection_source","classification_source","original_cls"):
                        assert x[key]==y[key],(name,a["frame"],key,x[key],y[key])
        report["runs"][name]=dict(frames=count,target_frame=target,classes=[o["cls"] for o in obs],
                                 source_matches=True if args.exe else None,
                                 detector=data["pipeline"]["obstacle_tracking"])
        print(prefix,name,"passed",report["runs"][name]["classes"],flush=True)
    gui=run("gui",["--self-test-loading",str(VIDEOS/"云E29415_1.mp4"),"--seek-frame","1384","--playback-frames","20"])
    assert gui["worker_stopped"] and gui["controls_enabled"] and gui["playback"]["backward_seek_completed"]
    assert not any(o["cls"] in {"cow","horse","sheep","dog"} for o in gui["displayed_obstacles"])
    report["gui"]=dict(fps=gui["playback"]["fps"],worker_stopped=True,backward_seek_completed=True,screenshot_no_false_animals=True)
    if args.exe:report["exe_sha256"]=hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD/f"{prefix}_发布验证.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(prefix,"GUI",report["gui"],flush=True)


if __name__=="__main__":main()
