"""Check current-frame visual yaw evidence on the opening turn, without OSD labels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from ruralav.geometry.camera import CameraModel
from ruralav.selfcalib.egomotion import egomotion
from ruralav.selfcalib.tracks import exclusion_mask


def main():
    root=PROJECT.parents[1]
    out=root/'07_整理记录/转弯连续跟踪'
    with np.load(root/'07_整理记录/识别优化_12秒/inputs.npz') as data:
        meta=json.loads(str(data['meta']));boxes=json.loads(str(data['obstacles']))
        probs=data['probs']
        cam=CameraModel(**meta['camera']);fps=meta['fps']
        src=cv2.VideoCapture(meta['video']);prev=None;rows=[]
        excl=exclusion_mask(640,360,meta['cfg']['selfcalib']['exclude_regions'])
        pu,pv=cam.ground_to_image([1e6],[0])
        for k in range(len(probs)):
            ok,img=src.read()
            gray=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(640,360),interpolation=cv2.INTER_AREA)
            if prev is not None:
                mask=np.zeros_like(gray);mask[50:310]=255;mask[excl]=0
                for o in boxes[k-1]:
                    x1,y1,x2,y2=(np.asarray(o['box'])/2).astype(int)
                    cv2.rectangle(mask,(x1-5,y1-5),(x2+5,y2+5),0,-1)
                p0=cv2.goodFeaturesToTrack(prev,400,.01,9,mask=mask,blockSize=5)
                if p0 is not None:
                    opts=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                    p1,s1,_=cv2.calcOpticalFlowPyrLK(prev,gray,p0,None,**opts)
                    pb,s2,_=cv2.calcOpticalFlowPyrLK(gray,prev,p1,None,**opts)
                    good=(s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm((pb-p0)[:,0],axis=1)<.5)
                    a,b=p0[good,0]*2,p1[good,0]*2
                    mid=(a+b)/2;d=b-a
                    if len(a)>=20:
                        tr={'n_frames':1,'frame':np.zeros(len(a),int),'u':mid[:,0],'v':mid[:,1],'du':d[:,0],'dv':d[:,1]}
                        em=egomotion(tr,cam.fx,cam.cx,cam.cy,pu[0],pv[0],min_inliers=25,max_sd_omega=.0015)
                        ar=np.rint(a/2).astype(int);br=np.rint(b/2).astype(int)
                        inside=(ar[:,0]>=0)&(ar[:,0]<640)&(ar[:,1]>=0)&(ar[:,1]<360)&(br[:,0]>=0)&(br[:,0]<640)&(br[:,1]>=0)&(br[:,1]<360)
                        ids=np.flatnonzero(inside)
                        ids=ids[(probs[k-1,ar[ids,1],ar[ids,0]]>.7)&(probs[k,br[ids,1],br[ids,0]]>.7)]
                        x0,y0=cam.image_to_ground(a[ids,0],a[ids,1]);x1,y1=cam.image_to_ground(b[ids,0],b[ids,1])
                        keep=np.isfinite(x0)&np.isfinite(x1)&(x0>4)&(x0<30)&(x1>4)&(x1<30)
                        omega=em['omega'][0];c,s=np.cos(omega),np.sin(omega)
                        tx=c*x0[keep]+s*y0[keep]-x1[keep];ty=-s*x0[keep]+c*y0[keep]-y1[keep]
                        step=float(np.median(tx)) if len(tx)>=8 else float('nan')
                        spread=float(np.median(np.hypot(tx-step,ty-np.median(ty)))) if len(tx)>=8 else float('nan')
                        rows.append({'frame':k,'t':k/fps,'yaw_deg_s':float(np.degrees(em['omega'][0])*fps),
                                     'q_deg_s':float(np.degrees(em['q'][0])*fps),'inliers':int(em['n_inlier'][0]),
                                     'valid':bool(em['valid'][0]),'sigma_px':float(em['sigma_px'][0]),
                                     'sd_deg_s':float(np.degrees(em['sd_omega'][0])*fps),'forward_step_h':step,'spread_h':spread,'road_features':len(tx)})
            prev=gray
    (out/'motion_probe.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    for sec in range(10,25):
        rr=[r for r in rows if sec<=r['t']<sec+1]
        vv=[r['yaw_deg_s'] for r in rr if r['valid']]
        print(sec,'valid',len(vv),'/',len(rr),'median',round(float(np.median(vv)),2) if vv else None,
              'sigma',round(float(np.median([r['sd_deg_s'] for r in rr])),2),
              'step',round(float(np.nanmedian([r['forward_step_h'] for r in rr])),3),
              'spread',round(float(np.nanmedian([r['spread_h'] for r in rr])),3),flush=True)


if __name__=='__main__':main()
