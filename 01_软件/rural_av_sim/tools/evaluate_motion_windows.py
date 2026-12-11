"""Run streaming motion on actual frames of the 28 established video windows."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_early_turn import PROJECT, cached_pipeline
from evaluate_turn_continuity import metrics
from ruralav.config import load_config
from ruralav.perception.motion import VisualMotionTracker


def main():
    root=PROJECT.parents[1];out=root/'07_整理记录/转弯连续跟踪'
    base=root/'07_整理记录/识别优化/对比验证/cache'
    refined=base.parents[1]/'精细模型验证/cache'
    windows=[];all_rows={'before':[],'after':[]};latency=[]
    for path in sorted(base.glob('*.npz')):
        with np.load(path) as a,np.load(refined/path.name) as b:
            meta=json.loads(str(a['meta']));boxes=json.loads(str(a['boxes']))
            objects=[[{'track_id':None,'cls':'car','score':1.,'box':box} for box in row] for row in boxes]
            data={'meta':a['meta'],'probs':a['probs'],'refined':b['probs'],'obstacles':json.dumps(objects)}
        # Cache metadata may retain the original import location; resolve the
        # exact basename in the collected raw-video directory.
        video=root/'02_原始数据/行车录像'/Path(meta['video']).name
        pipes=[cached_pipeline(data,load_config()),cached_pipeline(data,load_config())]
        pipes[0].motion_tracker=None
        pipes[1].motion_tracker=VisualMotionTracker(pipes[1].cfg,pipes[1].cam)
        cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,meta['start'])
        records={'before':[],'after':[]};mismatches=0
        try:
            for k in range(len(data['probs'])):
                ok,img=cap.read()
                if not ok:raise RuntimeError((video,k))
                for label,p in zip(['before','after'],pipes):
                    p.segmenter.k=p.refiner.k=p.detector.k=k
                    idx=meta['start']+k;r=p.process(idx,idx/meta['fps'],img)
                    records[label].append({'clip':path.stem,'frame':idx,'direction':r.steer.direction,
                                            'source':r.steer.direction_source,'motion_valid':r.motion.valid,
                                            'motion_direction':r.motion.direction,'motion_rate':r.motion.yaw_rate_deg_s,
                                            'road_status':r.road.status,'heading':r.steer.road_heading_deg})
                    if label=='after':latency.append(r.timing_ms['motion'])
                a,b=records['before'][-1],records['after'][-1]
                mismatches+=a['road_status']!=b['road_status'] or not np.isclose(a['heading'],b['heading'],equal_nan=True)
        finally:cap.release()
        w={'clip':path.stem,'group':'hard' if '_hard_' in path.stem else 'normal',
           'road_mismatches':mismatches,**{label:metrics(rows) for label,rows in records.items()}}
        windows.append(w)
        for label,rows in records.items():all_rows[label].extend(rows)
        print(path.stem,w['before']['unknown_frames'],'->',w['after']['unknown_frames'],flush=True)
    report={'scope':'28 independent actual-video windows; motion estimates have no ground-truth rotation labels.',
            'windows':windows,'road_mismatches':sum(w['road_mismatches'] for w in windows),
            'totals':{label:{'frames':len(rows),'unknown_frames':sum(r['direction']=='unknown' for r in rows),
                              'motion_valid_frames':sum(r['motion_valid'] for r in rows),
                              'motion_direction_frames':sum(r['source']=='visual_motion' for r in rows)}
                      for label,rows in all_rows.items()},
            'motion_ms_p50':float(np.percentile(latency,50)),'motion_ms_p95':float(np.percentile(latency,95)),
            'frames':all_rows}
    (out/'windows.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['frames','windows']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
