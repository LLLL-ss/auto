"""Run old/new road pipelines on shared current-frame model observations."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(PROJECT/"tools"))
from compare_recognition import old_class, metrics
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.pipeline import Pipeline
from ruralav.perception.motion import VisualMotionTracker
from ruralav.perception.surface import PavedSurfaceRecovery
from ruralav.planning.steering import SteeringEstimator
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer

RECORD = PROJECT.parents[1]/"07_整理记录/道路几何与走廊优化_v0.7.0"
VIDEOS = PROJECT.parents[1]/"02_原始数据/行车录像"


class FrameCache:
    def __init__(self,model):
        self.model=model
        self.work_size=model.work_size
        self.label=model.label
        self.clear()
    def clear(self):
        self.result=None
        self.context=None
    def predict(self,img):
        if self.result is None:
            self.result=self.model.predict(img)
            self.context=self.model.surface_context() if hasattr(self.model,"surface_context") else None
        return self.result
    def surface_context(self):return self.context


def load_old():
    backup=RECORD/"修改前_v0.6.0"
    old_ex=old_class(backup,"road_extract","RoadExtractor")
    old_tr=old_class(backup,"centerline","CenterlineTracker")
    spec=importlib.util.spec_from_file_location("ruralav._geometry_baseline_pipeline",backup/"ruralav/pipeline.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RoadExtractor,module.CenterlineTracker=old_ex,old_tr
    old_corr=old_class(backup,"obstacles","build_corridor")
    module.build_corridor=old_corr
    return module.Pipeline,old_ex,old_tr


def run(video,start,count,name,fast=False):
    cfg=load_config("configs/fast.yaml" if fast else None,overrides={"obstacles":{"enabled":False,"distance":{"method":"ground"}}})
    source=VideoSource(VIDEOS/f"{video}.mp4")
    new=Pipeline(cfg,source.path if hasattr(source,"path") else VIDEOS/f"{video}.mp4",source.width,source.height)
    new.metric_depth=None
    new.segmenter=FrameCache(new.segmenter)
    if new.refiner:new.refiner=FrameCache(new.refiner)
    old_type,old_ex,old_tr=load_old()
    old=old_type.__new__(old_type)
    old.__dict__=new.__dict__.copy()
    old.cam=copy.deepcopy(new.cam)
    old.extractor=old_ex(new.cfg,new.W,new.H,*new.segmenter.work_size)
    old.tracker=old_tr(new.cfg,old.cam)
    old.motion_tracker=VisualMotionTracker(new.cfg,old.cam)
    old.steer=SteeringEstimator(new.cfg,old.cam,None)
    old.fsm=AdvisoryFSM(new.cfg)
    renderers={"before":Renderer(old.cfg,old.cam),"after":Renderer(new.cfg,new.cam)}
    dest=RECORD/name;dest.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(dest/"comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),source.fps,(1920,540))
    source.seek(start)
    records={"before":[],"after":[]}
    center_steps={label:[] for label in records}
    previous={label:None for label in records}
    for k in range(count):
        idx,img=source.read()
        if img is None:break
        new.segmenter.clear()
        if new.refiner:new.refiner.clear()
        panels=[]
        for label,pipe in [("before",old),("after",new)]:
            result=pipe.process(idx,source.time_of(idx),img)
            g=result.road
            corr=result.corridor_px
            if g.center_px is None:
                support=math.nan
            else:
                p=pipe.previous_road_prob if label=="after" else pipe.segmenter.result
                points=g.center_px[np.isfinite(g.center_px).all(1)]
                uv=np.rint(points*[p.shape[1]/pipe.W,p.shape[0]/pipe.H]).astype(int)
                ok=(uv[:,0]>=0)&(uv[:,0]<p.shape[1])&(uv[:,1]>=0)&(uv[:,1]<p.shape[0])
                support=float(np.mean(ok)) if len(ok) else math.nan
                if ok.any():support*=float(np.mean(p[uv[ok,1],uv[ok,0]]>=.5))
            records[label].append(dict(frame=idx,clip=name,status=g.status,reason=g.reason,confidence=g.confidence,
                heading=result.steer.road_heading_deg,mask_support=support,refinement_attempted=result.timing_ms["refinement_attempted"],
                refinement_adopted=result.timing_ms["refinement_adopted"],road_ms=result.timing_ms["road"],
                corridor_visible=corr is not None,recovered=result.timing_ms.get("surface_recovered_fraction",0.),
                motion_compensated=result.timing_ms.get("road_motion_compensated",0)))
            visible=renderers[label].draw(img,result,{"corridor":True,"hud":False,"bev":False,"raw_points":False})
            cv2.putText(visible,f'{label} {idx} {g.status}  confidence {g.confidence:.2f}',(20,70),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,220,255),2)
            panels.append(cv2.resize(visible,(960,540)))
            if idx in [start,start+count//2,8293,8315,200,240,300]:
                cv2.imencode('.jpg',visible)[1].tofile(str(dest/f'{label}_{idx}.jpg'))
        writer.write(np.hstack(panels))
        if k%64==0:print(name,k,*(f'{label}: {records[label][-1]["status"]}' for label in records),flush=True)
    writer.release();source.close()
    report={"scope":"Shared real B0/B2 observations, independent road and motion states, no obstacle inference. No manual truth.",
            "video":video,"start":start,"count":count}
    for label,rows in records.items():
        report[label]={**metrics(rows),"corridor_without_geometry":sum(r['corridor_visible'] and r['status']=='fail' for r in rows),
                       "surface_recovered_frames":sum(r['recovered']>0 for r in rows),"motion_compensated_frames":sum(r['motion_compensated'] for r in rows)}
    (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (dest/"frames.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",default="云E29415_1")
    parser.add_argument("--start",type=int,default=8196)
    parser.add_argument("--count",type=int,default=224)
    parser.add_argument("--name",default="截图急弯")
    parser.add_argument("--fast",action="store_true")
    args=parser.parse_args();run(args.video,args.start,args.count,args.name,args.fast)
