"""Compare v0.2.2 road-only output with streaming motion using identical cached segmentation."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_early_turn import PROJECT, cached_pipeline
from ruralav.config import load_config
from ruralav.perception.motion import VisualMotionTracker
from ruralav.viz.render import Renderer
from ruralav.viz.text import TextPainter


def metrics(rows):
    unknown=longest=run=0
    for r in rows:
        if r['direction']=='unknown':
            unknown+=1;run+=1;longest=max(longest,run)
        else:run=0
    return {'frames':len(rows),'unknown_frames':unknown,'longest_unknown_run':longest,
            'motion_valid_frames':sum(r['motion_valid'] for r in rows),
            'motion_direction_frames':sum(r['source']=='visual_motion' for r in rows),
            'road_fail_frames':sum(r['road_status']=='fail' for r in rows)}


def main():
    root=PROJECT.parents[1];out=root/'07_整理记录/转弯连续跟踪';out.mkdir(exist_ok=True)
    cache=root/'07_整理记录/识别优化_12秒/inputs.npz'
    with np.load(cache) as data:
        meta=json.loads(str(data['meta']));n=len(data['probs'])
        before,after=cached_pipeline(data,load_config()),cached_pipeline(data,load_config())
    before.motion_tracker=None;after.motion_tracker=VisualMotionTracker(after.cfg,after.cam)
    src=cv2.VideoCapture(meta['video']);fps=meta['fps']
    renderers=[Renderer(p.cfg,p.cam) for p in [before,after]]
    painter=TextPainter(after.cfg['render']['fonts'])
    video=out/'转弯信息_前后对比.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,400))
    rows={'before':[],'after':[]}
    try:
        for k in range(n):
            ok,img=src.read()
            if not ok:raise RuntimeError(k)
            panels=[]
            for label,p,rend in zip(['before','after'],[before,after],renderers):
                p.segmenter.k=p.refiner.k=p.detector.k=k
                r=p.process(k,k/fps,img)
                rows[label].append({'frame':k,'time':k/fps,'road_status':r.road.status,'road_heading':r.steer.road_heading_deg,
                                    'direction':r.steer.direction,'source':r.steer.direction_source,
                                    'motion_valid':r.motion.valid,'motion_direction':r.motion.direction,
                                    'motion_rate_deg_s':r.motion.yaw_rate_deg_s,'motion_angle_deg':r.motion.turn_angle_deg,
                                    'motion_ms':r.timing_ms['motion'],'n_inliers':r.motion.n_inliers})
                annotated=rend.draw(img,r)
                panels.append(cv2.resize(annotated,(640,360)))
                if label=='after' and k in [round(t*fps) for t in [12,14,16,18,20,22]]:
                    cv2.imencode('.jpg',annotated)[1].tofile(str(out/f'after_{round(k/fps):02d}s.jpg'))
            canvas=np.zeros((400,1280,3),np.uint8);canvas[40:]=np.hstack(panels)
            painter.panel(canvas,(0,0,1280,40),[(16,5,'修改前：仅道路模型',21,(255,255,255)),
                                               (656,5,'修改后：道路模型＋连续光流',21,(255,255,255))])
            writer.write(canvas)
            if k==round(16*fps):cv2.imencode('.jpg',canvas)[1].tofile(str(out/'16秒_前后对比.jpg'))
    finally:
        src.release();writer.release()
    report={'scope':'Same cached B0/B2/YOLO and actual continuous frames; motion is not road-center accuracy.',
            'before':metrics(rows['before']),'after':metrics(rows['after']),
            '12_to_22s':{label:metrics([r for r in records if 12<=r['time']<22]) for label,records in rows.items()},
            '14_to_22s':{label:metrics([r for r in records if 14<=r['time']<22]) for label,records in rows.items()},
            'road_state_mismatches':sum(a['road_status']!=b['road_status'] for a,b in zip(rows['before'],rows['after'])),
            'frames':rows}
    (out/'continuity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},ensure_ascii=False,indent=2),flush=True)
    for sec in range(12,24):
        rr=[r for r in rows['after'] if sec<=r['time']<sec+1]
        valid=[r for r in rr if r['motion_valid']]
        print(sec,'valid',len(valid),'/',len(rr),'direction',[r['direction'] for r in rr],
              'rate',round(float(np.median([r['motion_rate_deg_s'] for r in valid])),2) if valid else None,flush=True)


if __name__=='__main__':main()
