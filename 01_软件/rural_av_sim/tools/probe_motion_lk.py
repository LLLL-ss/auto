"""Compare LK initializations on the reported fast pan (engineering diagnostic)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.motion import VisualMotionTracker

root = PROJECT.parents[1]
out = root/'07_整理记录/转向响应与掉线修复'
with np.load(out/'reported_tracks.npz') as data:
    meta = json.loads(str(data['meta']))
cam = CameraModel(**meta['camera'])
tracker = VisualMotionTracker(load_config(), cam)
cap = cv2.VideoCapture(meta['video'])
cap.set(cv2.CAP_PROP_POS_FRAMES, 7795)
previous = None
cv2.setNumThreads(2)
rows = []
for idx in range(7795, 7842):
    ok, img = cap.read()
    assert ok
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (640,360), interpolation=cv2.INTER_AREA)
    if previous is not None:
        points = cv2.goodFeaturesToTrack(previous,400,.01,9,mask=tracker._feature_mask(),blockSize=5)
        a0, b0 = previous[50:310].astype(np.float32), gray[50:310].astype(np.float32)
        shift, response = cv2.phaseCorrelate(a0, b0, cv2.createHanningWindow((640,260),cv2.CV_32F))
        item = {'frame':idx, 'features':len(points), 'phase_shift':shift, 'phase_response':response}
        for mode, seed in [('none',None),('phase',np.array(shift,np.float32)),('fixed',np.array([-35.,0.],np.float32))]:
            kwargs = {} if seed is None else {'flags':cv2.OPTFLOW_USE_INITIAL_FLOW}
            initial = None if seed is None else points+seed
            p1,s1,_ = cv2.calcOpticalFlowPyrLK(previous,gray,points,initial,**tracker.lk,**kwargs)
            back,s2,_ = cv2.calcOpticalFlowPyrLK(gray,previous,p1,points.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**tracker.lk)
            good = (s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm((back-points)[:,0],axis=1)<.5)
            a,b=points[good,0]*2,p1[good,0]*2
            keep=(b[:,0]>=0)&(b[:,0]<1280)&(b[:,1]>=0)&(b[:,1]<720)
            m=tracker._fit(a[keep],b[keep],1/meta['fps'])
            item[mode] = {'tracks':int(sum(keep)), 'valid':m.valid, 'rate':m.yaw_rate_deg_s, 'note':m.note}
        rows.append(item)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    previous = gray
cap.release()
(out/'lk_probe.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
