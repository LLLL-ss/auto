"""Detector-only timing: exclude decode/wiper and disk I/O, synchronize GPU, alternate AB/BA."""
from pathlib import Path
import os,json,time,sys,argparse,subprocess
R=Path(__file__).resolve().parent;APP=R.parents[1]/'01_软件/rural_av_sim';os.environ.update(RURALAV_RESOURCE_DIR=str(APP),OMP_NUM_THREADS='1');sys.path.insert(0,str(APP));os.chdir(APP)
if __name__=='__main__':
 if len(sys.argv)==1:
  (R/'speed').mkdir(exist_ok=True)
  for j,k in enumerate(['0019','0020','0022','0023']):
   for z in ([832,1280] if j%2==0 else [1280,832]):subprocess.run([sys.executable,'-u',__file__,k,str(z)],check=True)
 else:
  import torch,numpy as np
  from ruralav.config import load_config,resolve_device
  from ruralav.video import VideoSource
  from ruralav.perception.obstacles import ObstacleDetector
  from ruralav.perception.wiper import WiperOcclusion
  k=sys.argv[1];z=int(sys.argv[2]);cfg=load_config('configs/kitti_20110926_cam02_ground.yaml',overrides={'obstacles':{'imgsz':z}});assert resolve_device(cfg)=='cuda';torch.manual_seed(0);np.random.seed(0);src=VideoSource(R/'四段新视频'/f'KITTI_{k}.mp4');d=ObstacleDetector(cfg,'cuda');w=WiperOcclusion(cfg,src.width,src.height);ms=[]
  try:
   for i in range(64):
    j,im=src.read();assert i==j and im is not None;t=src.time_of(i);o=w.update(im,t);torch.cuda.synchronize();start=time.perf_counter();d.detect(im,t,occlusion_mask=o.mask if o.active else None);torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-start))
  finally:src.close()
  (R/'speed'/f'{k}-{z}.json').write_text(json.dumps(ms),'utf8');print(k,z,'median_ms',round(float(np.median(ms[16:])),2),flush=True)
