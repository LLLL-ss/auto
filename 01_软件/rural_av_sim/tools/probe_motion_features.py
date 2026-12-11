"""Compare spatial feature sampling and low-light contrast on the reported pan."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from diagnose_motion_response import OUT, baseline_class
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel

with np.load(OUT/'reported_tracks.npz') as data:
    meta = json.loads(str(data['meta']))
original = cv2.goodFeaturesToTrack


def spatial(image, maxCorners, qualityLevel, minDistance, mask, blockSize):
    h,w = image.shape
    result=[]
    for row in range(3):
        for col in range(4):
            y0,y1=round(row*h/3),round((row+1)*h/3)
            x0,x1=round(col*w/4),round((col+1)*w/4)
            points=original(image[y0:y1,x0:x1],max(12,round(maxCorners/12)),qualityLevel,7,
                            mask=mask[y0:y1,x0:x1],blockSize=blockSize)
            if points is not None:
                result.append(points+[x0,y0])
    return np.concatenate(result).astype(np.float32) if result else None


cv2.setNumThreads(2)
trackers={k:baseline_class()(load_config(),CameraModel(**meta['camera'])) for k in ['base','grid','contrast_grid']}
rows={k:[] for k in trackers}
clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
cap=cv2.VideoCapture(meta['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,meta['first'])
try:
    for idx in range(meta['first'],meta['last']):
        ok,img=cap.read();assert ok
        for key,tracker in trackers.items():
            cv2.goodFeaturesToTrack=original if key=='base' else spatial
            image=img
            if key=='contrast_grid':
                gray=clahe.apply(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
                image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            m=tracker.update(image,idx/meta['fps'])
            rows[key].append({'frame':idx,'valid':m.valid,'direction':m.direction,'rate':m.yaw_rate_deg_s,
                              'angle':m.turn_angle_deg,'n':m.n_tracks,'note':m.note})
        if idx%64==0:print(idx,{k:sum(r['valid'] for r in v) for k,v in rows.items()},flush=True)
finally:
    cap.release();cv2.goodFeaturesToTrack=original
(OUT/'features_probe.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
for k,rr in rows.items():
    print(k,'valid',sum(r['valid'] for r in rr),'/',len(rr),flush=True)
    print('fail',[(r['frame'],r['n'],r['note']) for r in rr if not r['valid']],flush=True)
