"""Full RGB pipeline. Labels only loaded by the separate scorer after inference."""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time,subprocess
R=Path(__file__).resolve().parent;P=R.parents[1];APP=P/'01_软件/rural_av_sim';os.environ.update(RURALAV_RESOURCE_DIR=str(APP),PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1');os.chdir(APP)
p=argparse.ArgumentParser(); p.add_argument('arm',choices=['old','new','default']); p.add_argument('key',nargs='?'); args=p.parse_args(); keys=['0035','0039','0046','0052']; data=R/'data'; out=Path(os.environ.get('REPLAY_OUTPUT_ROOT',R/'runs'))/args.arm
if not args.key:
 for k in keys:subprocess.run([sys.executable,'-u',__file__,args.arm,k],check=True)
 # Score only after the candidate code is frozen.
 sys.exit(0)
k=args.key
if k=='0029':  # Historical development case; never pooled with the four new drives.
 data=R.parent/'车辆跟踪四片验证_v0.31.3_20261121'/'full_data';out=out.parent/'development'/args.arm
else: assert k in keys
code=R/'reference_code' if args.arm=='old' else APP;sys.path.insert(0,str(code));from ruralav import config,__version__;from ruralav.pipeline import Pipeline;from ruralav.video import VideoSource;from ruralav.viz.render import Renderer;from ruralav.export import ObstacleCSV
from functools import partial
import cv2,torch,numpy as np
assert __version__==('0.31.3' if args.arm=='old' else '0.31.4');torch.manual_seed(0);np.random.seed(0);loc=out/k;loc.mkdir(parents=True,exist_ok=False);video=data/f'KITTI_{k}.mp4';meta=json.loads((data/f'{k}_source.json').read_text('utf8'));assert hashlib.sha256(video.read_bytes()).hexdigest()==meta['mp4_sha256'];src=VideoSource(video);cfg=config.load_config('configs/kitti_20110926_cam02_ground.yaml',overrides={'obstacles':{'distance':{'reference_scale':1.0},'imgsz':832,**({'observed_vehicle_width':True} if args.arm=='new' else {})}});cfg['camera']['auto_horizon_dir']=str(out/'horizon_cache');pipe=Pipeline(cfg,video,src.width,src.height,front_process=False);desc=pipe.describe();assert desc['device']=='cuda' and pipe.profile=='默认' and not pipe.selfcal and not pipe.cam.calibrated;ren=Renderer(cfg,pipe.cam);writer=ObstacleCSV(loc/'objects.csv');assert src.frame_count==meta['frames'][1]-meta['frames'][0]+1
from ruralav.perception.detection_trace import DetectionTrace
trace=DetectionTrace(loc/'detector.jsonl',pipe.detector.names);pipe.detector.detect=partial(pipe.detector.detect,trace=trace)
(loc/'runtime.json').write_text(json.dumps({'version':__version__,'observed_vehicle_width':bool(getattr(pipe.detector,'observed_vehicle_width',False)),'background_shift':bool(getattr(pipe.detector,'background_shift',None)),'device':desc['device'],'imgsz':pipe.detector.imgsz,'K':pipe.cam.K.tolist(),'height':pipe.ranger.height_m,'reference_scale':pipe.ranger.reference_scale,'video_sha256':meta['mp4_sha256'],'weights_sha256':hashlib.sha256((APP/'models/yolo/yolo26m.pt').read_bytes()).hexdigest(),'fps':src.fps,'start':meta['frames'][0]},indent=2),'utf8');timings=[]
try:
 with (loc/'frames.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow('clip_frame source_frame road corridor turn_valid advice objects valid_ranges'.split())
  for i in range(src.frame_count):
   idx,img=src.read();assert idx==i and img is not None;t=src.time_of(i);start=time.perf_counter();res=pipe.process(i,t,img);torch.cuda.synchronize();timings.append((time.perf_counter()-start)*1e3);writer.write(res);w.writerow([i,meta['frames'][0]+i,res.road.status,int(res.road_guidance.valid),int(res.vehicle_turn.valid),res.advisory.state,len(res.obstacles),sum(o.distance_valid for o in res.obstacles)]);
   if i==32:cv2.imencode('.jpg',ren.draw(img,res))[1].tofile(str(loc/'frame32.jpg'))
  assert src.read()[1] is None
finally:
 if trace is not None:trace.close()
 writer.close();pipe.close();src.close()
(loc/'shift_counts.json').write_text(json.dumps(getattr(getattr(pipe.detector,'background_shift',None),'applied_frames',0)))
(loc/'latency_ms.json').write_text(json.dumps(timings),'utf8');print('finished',args.arm,k,flush=True)
