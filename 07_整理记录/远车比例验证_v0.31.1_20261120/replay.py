from pathlib import Path
import argparse,csv,hashlib,json,os,subprocess,sys
R=Path(__file__).resolve().parent;P=R.parents[1];APP=P/'01_软件/rural_av_sim'; GROUPS={'development':('四序列验证_v0.31.0_20261120',['0009','0013','0018','0056'],64),'fresh':(R,['0014','0017','0051','0059'],64),'holdout':('四视频测距证据_v0.30.0_20261120',['0001','0005','0011','0015'],48)}
p=argparse.ArgumentParser();p.add_argument('group',choices=GROUPS);p.add_argument('arm',choices=['old','new','default']);p.add_argument('key',nargs='?');args=p.parse_args();folder,keys,count=GROUPS[args.group]; data=R/'fresh_data' if args.group=='fresh' else R.parent/folder/'KITTI';out=Path(os.environ.get('REPLAY_OUTPUT_ROOT', R))/args.group/args.arm; cache=out/'horizon_cache'; version='0.31.0' if args.arm=='old' else '0.31.1';os.environ.update(RURALAV_RESOURCE_DIR=str(APP),PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1');os.chdir(APP)
if not args.key:
 for k in keys:subprocess.run([sys.executable,'-u',__file__,args.group,args.arm,k],check=True)
 subprocess.run([sys.executable,str(data/'evaluate.py'),str(out)],check=True);sys.exit(0)
k=args.key;assert k in keys;code=(R/'old_code') if args.arm=='old' else APP;sys.path.insert(0,str(code));from ruralav import config,__version__;from ruralav.pipeline import Pipeline;from ruralav.video import VideoSource;from ruralav.viz.render import Renderer;from ruralav.export import ObstacleCSV
import cv2,torch,numpy as np
assert __version__==version and Path(config.__file__).resolve().is_relative_to(code);torch.manual_seed(0);np.random.seed(0);video=data/f'KITTI_{k}.mp4';meta=json.loads((data/f'{k}_source.json').read_text('utf8'));assert hashlib.sha256(video.read_bytes()).hexdigest()==meta['mp4_sha256'];src=VideoSource(video);cfg=config.load_config('configs/kitti_20110926_cam02_ground.yaml',overrides={'obstacles':{'distance':{'reference_scale':1.0}}});cfg['camera']['auto_horizon_dir']=str(cache);cfg['obstacles']['distance']['track_consistency']['taper_borrowed_depth']=args.arm=='new';loc=out/k;loc.mkdir(parents=True,exist_ok=False);pipeline=Pipeline(cfg,video,src.width,src.height,front_process=False);ren=Renderer(cfg,pipeline.cam);w=ObstacleCSV(loc/'objects.csv');desc=pipeline.describe();assert desc['device']=='cuda' and pipeline.profile=='默认' and not pipeline.selfcal and not pipeline.cam.calibrated
(loc/'runtime.json').write_text(json.dumps(dict(version=version,taper_borrowed_depth=(args.arm=='new'),device=desc['device'],K=pipeline.cam.K.tolist(),height=pipeline.ranger.height_m,horizon=pipeline.cam.horizon_v(),auto_horizon=cfg['camera']['auto_horizon'],dynamic_horizon=pipeline.dyn,reference_scale=pipeline.ranger.reference_scale,video_sha256=meta['mp4_sha256'],fps=src.fps,frames=src.frame_count),ensure_ascii=False,indent=2),'utf8');assert src.frame_count==count
try:
 with (loc/'frames.csv').open('w',newline='',encoding='utf8') as f:
  writer=csv.writer(f);writer.writerow('clip_frame source_frame road corridor turn_valid advice objects valid_ranges'.split())
  for i in range(count):
   idx,img=src.read();assert idx==i and img is not None;res=pipeline.process(i,src.time_of(i),img);w.write(res);writer.writerow([i,meta['frames'][0]+i,res.road.status,int(res.road_guidance.valid),int(res.vehicle_turn.valid),res.advisory.state,len(res.obstacles),sum(o.distance_valid for o in res.obstacles)])
   if i==32:cv2.imencode('.jpg',ren.draw(img,res))[1].tofile(str(loc/'frame32.jpg'))
  assert src.read()[1] is None
finally:w.close();pipeline.close();src.close()
print('finished',args.group,args.arm,k,flush=True)


