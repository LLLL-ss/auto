"""Replay actual models on identical positive/negative windows and retain reviewable results."""
from __future__ import annotations

import argparse
import gc
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import yaml
from ruralav.config import load_config
import ruralav.pipeline as pipeline_module
from ruralav.video import VideoSource
from ruralav.viz.render import DEFAULT_LAYERS,Renderer
from ruralav.export import ObstacleCSV,SteeringCSV

RECORD=ROOT.parents[1]/"07_整理记录/整体障碍物识别优化_v0.6.0"
VIDEOS=ROOT.parents[1]/"02_原始数据/行车录像"
WINDOWS=[("stones","云E29415_1",1344,96,1384),
         ("person","云E29415_2",6752,64,6785),
         ("bus","云E29729_1",704,80,750),
         ("rider","云E29729_1",944,64,970),
         ("truck","云E29415_1",656,64,688),
         ("other_hard","云E29729_2",13670,48,13694)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",choices=["before","after"],required=True)
    args=parser.parse_args()
    label=args.label
    cfg=load_config()
    if label=="before":
        cfg=yaml.safe_load((RECORD/"修改前_v0.5.7/configs/default.yaml").read_text(encoding="utf-8"))
        cfg["obstacles"]["tracker"]=str(RECORD/"修改前_v0.5.7/configs/bytetrack_occlusion.yaml")
        spec=importlib.util.spec_from_file_location("ruralav.perception._v057_obstacles",RECORD/"修改前_v0.5.7/ruralav/perception/obstacles.py")
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        pipeline_module.ObstacleDetector=old.ObstacleDetector
    pipe=None;report=dict(label=label,windows={});snapshots={}
    for name,video,start,count,target in WINDOWS:
        source=VideoSource(VIDEOS/f"{video}.mp4")
        pipe=None
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        # Rebuild per window: camera, self-calibration, distance origin and all
        # temporal state must correspond to this video and cold-start boundary.
        pipe=pipeline_module.Pipeline(cfg,VIDEOS/f"{video}.mp4",source.width,source.height)
        source.seek(start)
        renderer=Renderer(pipe.cfg,pipe.cam)
        writer=ObstacleCSV(RECORD/f"{label}_{name}_obstacles.csv")
        steering=SteeringCSV(RECORD/f"{label}_{name}_steering.csv")
        rows=[]
        try:
            for _ in range(count):
                idx,img=source.read();assert img is not None
                r=pipe.process(idx,source.time_of(idx),img)
                writer.write(r);steering.write(r)
                rows.append(dict(frame=idx,obstacles=[asdict(o) for o in r.obstacles],
                                 road_status=r.road.status,turn_angle=r.vehicle_turn.angle_deg,
                                 turn_valid=r.vehicle_turn.valid,direction=r.vehicle_turn.direction,timing=r.timing_ms))
                if idx==target:
                    vis=renderer.draw(img,r,{**DEFAULT_LAYERS,"hud":False,"bev":False})
                    cv2.imencode(".jpg",vis)[1].tofile(str(RECORD/f"{label}_{name}.jpg"))
                    snapshots[name]=(img,r)
        finally:
            source.close();writer.close();steering.close()
        report["windows"][name]=dict(video=video,start=start,count=count,target_frame=target,frames=rows,
                                    median_pipeline_ms=float(np.median([row["timing"]["pipeline"] for row in rows[8:]])))
        (RECORD/f"{label}_actual_windows.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print(label,name,"frames",count,"objects",sum(len(row["obstacles"]) for row in rows),
              "target",[(o["cls"],round(o["score"],2)) for row in rows if row["frame"]==target for o in row["obstacles"]],flush=True)
    report["pipeline"]=pipe.describe()
    (RECORD/f"{label}_actual_windows.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (RECORD/f"{label}_snapshots.pkl").open("wb") as handle:pickle.dump(snapshots,handle)


if __name__=="__main__":main()
