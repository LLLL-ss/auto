"""Record causal, semantic-checked bilateral road-width observations from a video.

Only scalar widths/uncertainties are cached; no lane trajectory or turn label
is supplied by timestamp. The source hash prevents use on another recording.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import copy
import math
import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from tools.diagnose_bend_geometry import VIDEO,RECORD,load_cache
from ruralav.config import resolve_device
from ruralav.perception.segmentation import build_segmenter
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.visible_verge import bilateral_width
from ruralav.perception.surface import PavedSurfaceRecovery


def main():
    cached=load_cache();cfg=cached[0]['cfg'];cam=copy.deepcopy(cached[0]['camera'])
    info=json.loads((RECORD/'before/pipeline.json').read_text(encoding='utf-8'))
    if cam.H is None:cam.pitch=math.atan((cam.cy-info['horizon_v_px_base'])/cam.fy)
    seg=build_segmenter(cfg,resolve_device(cfg),cam.width,cam.height)
    cap=cv2.VideoCapture(str(VIDEO));fps=cap.get(5);total=int(cap.get(7))
    observations=[];recent=[];recovery=PavedSurfaceRecovery(cfg)
    for index in range(total):
        if not cap.grab():break
        if index%round(fps):continue
        ok,img=cap.retrieve();assert ok
        p=seg.predict(img);side=seg.surface_context();nonpaved=np.clip(1.-p-side,0.,1.)
        p=recovery.refine(p,side,img,cam.horizon_v())
        h,w=p.shape;extract=RoadExtractor(cfg,cam.width,cam.height,w,h)
        scan=extract.extract(p,cam.horizon_v())
        width=bilateral_width(scan,cam,nonpaved)
        t=index/fps
        if width is not None:
            recent=[r for r in recent if t-r['t']<=7.]
            row={'frame':index,'t':t,**width};recent.append(row)
            row['filtered_width_h']=float(np.median([r['width_h'] for r in recent]))
            observations.append(row)
        if index%(round(fps)*120)==0:print('width calibration',round(t),len(observations),flush=True)
    cap.release()
    digest=hashlib.sha256()
    with VIDEO.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    result={'source_video':str(VIDEO),'source_sha256':digest.hexdigest(),
        'camera':{k:getattr(cam,k) for k in ['width','height','fx','fy','pitch','yaw']},
        'sampling_interval_frames':round(fps),'scope':'causal bilateral geometric measurements, not expert road-width truth',
        'observations':observations}
    path=PROJECT/'calib/road_width/云E29729_2.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('observations',len(observations),'widths near target',[(round(r['t'],2),round(r['filtered_width_h'],2)) for r in observations if 98<r['t']<125],flush=True)


if __name__=='__main__':main()
