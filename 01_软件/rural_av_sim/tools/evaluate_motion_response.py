"""Compare release motion against the v0.3.1 backup on actual held-out frames.

Output continuity is an engineering measure, not rotation accuracy. No turn labels,
GPS/OSD labels, or precomputed yaw tracks enter the estimator.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from diagnose_motion_response import OUT, baseline_class
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.motion import VisualMotionTracker
from ruralav.types import Obstacle

ROOT = PROJECT.parents[1]


def summary(rows):
    longest = run = 0
    for r in rows[1:]:
        run = 0 if r['valid'] else run+1
        longest = max(longest,run)
    return {'frames':len(rows),'valid_frames':sum(r['valid'] for r in rows),
            'unavailable_after_first':sum(not r['valid'] for r in rows[1:]),
            'longest_unavailable_run':longest,
            'recovered_frames':sum('恢复' in r['note'] for r in rows),
            'ms_p50':float(np.percentile([r['ms'] for r in rows],50)),
            'ms_p95':float(np.percentile([r['ms'] for r in rows],95))}


def evaluate(label,video,first,last,fps,cam,obstacles=None):
    classes={'before':baseline_class(),'after':VisualMotionTracker}
    trackers={k:cls(load_config(),CameraModel(**cam)) for k,cls in classes.items()}
    rows={k:[] for k in trackers}
    cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    try:
        for idx in range(first,last):
            ok,img=cap.read()
            if not ok:raise RuntimeError((str(video),idx))
            obs=[Obstacle(**o) for o in obstacles[idx-first]] if obstacles else []
            for key,tracker in trackers.items():
                started=time.perf_counter();m=tracker.update(img,idx/fps,obs)
                rows[key].append({'frame':idx,'time':idx/fps,'valid':m.valid,'direction':m.direction,
                                  'rate':m.yaw_rate_deg_s,'angle':m.turn_angle_deg,'confidence':m.confidence,
                                  'n':m.n_tracks,'inliers':m.n_inliers,'note':m.note,
                                  'ms':1000*(time.perf_counter()-started)})
    finally:
        cap.release()
    report={'clip':label,'before':summary(rows['before']),'after':summary(rows['after']),'frames':rows}
    (OUT/f'comparison_{label}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},ensure_ascii=False),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--windows',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(2)
    reports=[]
    for label in ['reported','opening']:
        with np.load(OUT/f'{label}_tracks.npz') as data:meta=json.loads(str(data['meta']))
        obs=None
        if label=='opening':
            with np.load(ROOT/'07_整理记录/识别优化_12秒/inputs.npz') as data:
                obs=json.loads(str(data['obstacles']))
        reports.append(evaluate(label,Path(meta['video']),meta['first'],meta['last'],meta['fps'],meta['camera'],obs))
    if args.windows:
        for path in sorted((ROOT/'07_整理记录/识别优化/对比验证/cache').glob('*.npz')):
            with np.load(path) as data:
                meta=json.loads(str(data['meta']));boxes=json.loads(str(data['boxes']))
                count=len(data['probs'])
            obs=[[{'track_id':None,'cls':'car','score':1.,'box':box} for box in row] for row in boxes]
            video=ROOT/'02_原始数据/行车录像'/Path(meta['video']).name
            reports.append(evaluate(path.stem,video,meta['start'],meta['start']+count,meta['fps'],meta['camera'],obs))
    result={'scope':'Actual-frame continuity and runtime; no manually labeled yaw ground truth.',
            'clips':[{k:v for k,v in r.items() if k!='frames'} for r in reports]}
    (OUT/'motion_regression.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
