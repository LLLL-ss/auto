"""Replay contiguous windows with the default GUI model and a one-frame lookahead."""
import os,sys,csv,math,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent; P=R.parent.parent; A=P/'01_软件'/'rural_av_sim'
os.environ['RURALAV_RESOURCE_DIR']=str(A);sys.path.insert(0,str(A));os.chdir(A)
def main():
 from ruralav import config
 from ruralav.pipeline import Pipeline
 from ruralav.video import VideoSource
 from ruralav.viz.render import Renderer
 import cv2
 import torch
 torch.manual_seed(0);np.random.seed(0)
 v=next((P/'02_原始数据'/'行车录像').glob('*29415_1.mp4')); src=VideoSource(v); pipe=Pipeline(config.load_config(),v,src.width,src.height,front_process=True)
 renderer=Renderer(config.load_config(),pipe.cam) if '--images' in sys.argv else None
 print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu','fps',src.fps,flush=True)
 with (R/(sys.argv[1]+'.csv')).open('x',encoding='utf-8-sig',newline='') as out:
  w=csv.writer(out); w.writerow('frame t road source age unverified valid dir angle raw target conf reason yaw yawstd pconf pred_state px_near px_mid px_far total_ms road_ms label evidence guarded seg_ms plan_ms'.split());
  for first,end in [(12420,12580),(14455,14740),(2850,2970)]:
   pipe.reset();src.seek(first);idx,img=src.read()
   while idx<=end and img is not None:
    ni,nimg=src.read(); ts=src.time_of(idx);st=time.perf_counter();res=pipe.process(idx,ts,img,(ni,src.time_of(ni),nimg) if idx-first>=8 else None);ms=(time.perf_counter()-st)*1000
    g=res.road_guidance;u=res.vehicle_turn;p=res.prediction;c=getattr(res.road,'display_center_px',None); c=res.road.center_px if c is None else c
    vals=[math.nan]*3
    if c is not None and len(c)>1:
     q=c[np.argsort(c[:,1])];vals=np.interp(np.array([.85,.70,.55])*src.height,q[:,1],q[:,0],left=np.nan,right=np.nan)
    w.writerow([idx,ts,res.road.status,g.source,g.observation_age_s,int(g.pavement_unverified),int(u.valid),u.direction,u.angle_deg,u.raw_angle_deg,u.filter_target_deg,u.confidence,u.confidence_reason,p.yaw_rate_deg_s,p.yaw_rate_std_deg_s,p.confidence,p.motion_observation_status,*vals,ms,res.timing_ms.get('road',math.nan),getattr(u,'direction_text',u.direction),u.evidence_score,int(p.wiper_guard_active),res.timing_ms.get('segment'),res.timing_ms.get('plan')])
    if renderer and idx in (2907,12502,14590,14658):
     frame=renderer.draw(img,res,{'centerline':True},ms)
     cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tofile(str(R/f'{sys.argv[1]}_{idx}.jpg'))
    if idx in (12502,14590): print(idx,res.timing_ms, u, g.reason,flush=True)
    idx,img=ni,nimg
   out.flush()
 src.close();pipe.close()
if __name__=='__main__': main()

