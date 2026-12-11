"""Probe larger LK patches and geometric outlier filtering on actual turn frames."""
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
    meta=json.loads(str(data['meta']))
cfg=load_config();cfg['motion_tracking']['smoothing_tau_s']=1e-6
cam=CameraModel(**meta['camera'])
tracker=baseline_class()(cfg,cam)
cv2.setNumThreads(2)
cap=cv2.VideoCapture(meta['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,7794)
prev=None;rows=[]
for idx in range(7794,7841):
    ok,img=cap.read();assert ok
    gray=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(640,360),interpolation=cv2.INTER_AREA)
    if prev is not None:
        mask=tracker._feature_mask();p0=[]
        for row in range(3):
            for col in range(4):
                y0,y1=round(row*360/3),round((row+1)*360/3)
                x0,x1=round(col*640/4),round((col+1)*640/4)
                pts=cv2.goodFeaturesToTrack(prev[y0:y1,x0:x1],50,.01,7,mask=mask[y0:y1,x0:x1],blockSize=5)
                if pts is not None:p0.append(pts+[x0,y0])
        p0=np.concatenate(p0).astype(np.float32)
        entry={'frame':idx}
        for win in [21,31,41]:
            opts={**tracker.lk,'winSize':(win,win),'maxLevel':4}
            p1,s1,_=cv2.calcOpticalFlowPyrLK(prev,gray,p0,None,**opts)
            back,s2,_=cv2.calcOpticalFlowPyrLK(gray,prev,p1,None,**opts)
            good=(s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm((back-p0)[:,0],axis=1)<.5)
            a,b=p0[good,0]*2,p1[good,0]*2
            keep=(b[:,0]>=0)&(b[:,0]<1280)&(b[:,1]>=0)&(b[:,1]<720)
            a,b=a[keep],b[keep]
            for hom in [False,True]:
                aa,bb=a,b
                if hom and len(a)>=30:
                    _,inlier=cv2.findHomography(a,b,cv2.RANSAC,2.,maxIters=500,confidence=.995)
                    if inlier is not None:aa,bb=a[inlier[:,0]>0],b[inlier[:,0]>0]
                m=tracker._fit(aa,bb,1/meta['fps'])
                entry[f'{win}_{hom}']={'n':len(aa),'valid':m.valid,'rate':m.yaw_rate_deg_s,'note':m.note}
        rows.append(entry)
    prev=gray
cap.release()
(OUT/'recovery_probe.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
for key in [f'{w}_{h}' for w in [21,31,41] for h in [False,True]]:
    print(key,'valid',sum(r[key]['valid'] for r in rows),'/',len(rows),flush=True)
    print('fail',[(r['frame'],r[key]['n'],r[key]['note']) for r in rows if not r[key]['valid']],flush=True)
for r in rows:
    print(r['frame'],{k:round(v['rate'],1) if v['valid'] else None for k,v in r.items() if k!='frame'},flush=True)
