"""Replay cached exact observations through the new parametric geometry only."""
from __future__ import annotations

import copy
import math
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.diagnose_bend_geometry import RECORD,VIDEO,load_cache,save_image
from ruralav.perception.visible_verge import VisibleVergeTracker
from ruralav.perception.obstacles import build_corridor
from ruralav.viz.render import _polyline


def main(label='geometry_preview'):
    rows=load_cache();contexts=np.load(RECORD/'nonpaved_context.npz')['nonpaved']
    cfg=copy.deepcopy(rows[0]['cfg'])
    cfg['road']['visible_verge']={'enabled':True,'width_history':'calib/road_width/云E29729_2.json','width_max_age_s':30.}
    cam=copy.deepcopy(rows[0]['camera'])
    info=json.loads((RECORD/'before/pipeline.json').read_text(encoding='utf-8'))
    cam.pitch=math.atan((cam.cy-info['horizon_v_px_base'])/cam.fy)
    tracker=VisibleVergeTracker(cfg,cam,VIDEO)
    out=RECORD/label;out.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(VIDEO));cap.set(1,rows[0]['frame'])
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),cap.get(5),(960,540))
    result=[]
    for i,r in enumerate(rows):
        ok,img=cap.read();assert ok
        paved=1.-contexts[i].astype(np.float32)
        evidence=np.maximum(r['prob'].astype(np.float32),.7*(paved>.85))
        g=tracker.update(r['road'],r['motion'],paved,evidence,r['t'])
        if not tracker.handled:g=r['road_after']
        corridor=build_corridor(g,tracker.cam,cfg,None)
        mask=g.support_mask if g.support_mask is not None else r['mask']
        painted=img.copy();large=cv2.resize(mask,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)>0
        painted[large]=(painted[large]*.75+np.array([60,200,60])*.25).astype(np.uint8)
        if corridor is not None:
            layer=painted.copy();cv2.fillPoly(layer,[corridor.astype(np.int32)],(255,160,60))
            painted=cv2.addWeighted(layer,.14,painted,.86,0)
            n=len(corridor)//2;_polyline(painted,corridor[:n],(255,160,60),1);_polyline(painted,corridor[n:],(255,160,60),1)
        for pts,color in [(g.visible_edge_px,(0,190,255)),(g.center_px,(255,255,0)),(g.ref_px,(255,0,255))]:
            _polyline(painted,pts,color,2)
        cv2.putText(painted,f'{r["t"]:.2f}s {g.geometry_source}',(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(20,20,255),2)
        writer.write(cv2.resize(painted,(960,540)))
        if r['frame']%16==4:save_image(out/f'{r["frame"]:05d}.jpg',cv2.resize(painted,(960,540)))
        result.append({'frame':r['frame'],'t':r['t'],'source':g.geometry_source,'reason':g.reason,'width':g.width,
                       'parts':g.conf_parts,'corridor_valid':None if corridor is None else Polygon(corridor).is_valid,
                       'reference':None if g.ref_px is None else g.ref_px.tolist()})
    writer.release();cap.release()
    (out/'frames.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    from collections import Counter
    print(Counter(r['source'] for r in result),'invalid corridors',sum(r['corridor_valid'] is False for r in result),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--label',default='geometry_preview');a=p.parse_args();main(a.label)
