"""Execute from this record folder. Per-video A/B, serial GPU, unchanged GUI settings."""
import csv,sys,os,json,time,math,zlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent; P=R.parent.parent; A=P/'01_软件'/'rural_av_sim'; V=P/'02_原始数据'/'行车录像'
WINDOWS={
'29415_1':[('gentle',12420,12580,[12502]),('exit',14455,14740,[14590,14658]),('straight',2850,2970,[2907]),('rider',3260,3324,[3292,3305])],
'29415_2':[('passing',360,423,[399,405]),('debris',2040,2143,[2101])],
'29729_1':[('signal',1780,1875,[1818,1847])],
'29729_2':[('rural',4664,4759,[4724])]}
os.environ['RURALAV_RESOURCE_DIR']=str(A);sys.path.insert(0,str(A));os.chdir(A)
def run(key,mode):
 from ruralav import __version__,config
 from ruralav.pipeline import Pipeline
 from ruralav.video import VideoSource
 from ruralav.viz.render import Renderer
 import torch,cv2
 torch.manual_seed(0);np.random.seed(0)
 cfg=config.load_config('configs/fast.yaml' if mode=='fast' else None); video=next(V.glob('*'+key+'.mp4'));src=VideoSource(video); pipe=Pipeline(cfg,video,src.width,src.height,front_process=True);render=Renderer(cfg,pipe.cam);dest=R/mode;dest.mkdir(exist_ok=True); (R/'raw').mkdir(exist_ok=True)
 desc=pipe.describe();meta={k:desc[k] for k in ('profile','device','segmenter','refiner','turn_specialist','detector','metric_depth')}; meta.update(version=__version__,device_name=torch.cuda.get_device_name(0),fps=src.fps,detector_size=pipe.cfg['obstacles']['imgsz'],base_input=pipe.cfg['segmentation']['segformer']['input_size'],hazard_size=pipe.cfg['obstacles']['hazards']['imgsz'] if 'hazards' in pipe.cfg['obstacles'] else None,frontend=pipe._remote is not None);(dest/f'{key}_runtime.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
 with (dest/f'{key}.csv').open('x',newline='',encoding='utf-8-sig') as file:
  w=csv.writer(file);w.writerow('video scene frame t crc warm ms road valid direction label angle confidence raw corridor source age verified mid_x advice light rawlight b2_try b2_use b2_ms specialist road_pixels objects'.split())
  for scene,start,end,shots in WINDOWS[key]:
   pipe.reset();src.seek(start); i,img=src.read();masks=[]
   for expected in range(start,end+1):
    assert i==expected and img is not None
    ni,nimg=src.read();t=src.time_of(i);nixt=(ni,src.time_of(ni),nimg) if i-start>=8 else None; st=time.perf_counter();res=pipe.process(i,t,img,nixt);ms=1000*(time.perf_counter()-st)
    g=res.road_guidance;turn=res.vehicle_turn;c=res.road.display_center_px if res.road.display_center_px is not None else res.road.center_px;mid=math.nan
    if c is not None and len(c)>1:
     q=c[np.argsort(c[:,1])];mid=np.interp(.70*src.height,q[:,1],q[:,0],left=np.nan,right=np.nan)
    mask=cv2.resize((res.road_mask!=0).astype('uint8'),(320,180),interpolation=cv2.INTER_NEAREST) if res.road_mask is not None else np.zeros((180,320),np.uint8);masks.append(np.packbits(mask,axis=1));tm=res.timing_ms
    objs=[dict(cls=o.cls,box=list(map(lambda x:round(float(x),1),o.box)),source=o.detection_source,d=round(o.distance_m,1) if o.distance_valid else None,depth=bool(math.isfinite(o.distance_depth_m)),conf=round(float(o.score),3)) for o in res.obstacles];sig=res.signal
    w.writerow([key,scene,i,t,zlib.crc32(memoryview(img)),int(i-start<16),ms,res.road.status,int(turn.valid),turn.direction,turn.direction_text,turn.angle_deg,turn.confidence,turn.raw_angle_deg,int(g.valid),g.source,g.observation_age_s,int(g.valid and not g.pavement_unverified and g.observation_age_s==0),mid,res.advisory.state,sig.state if sig else 'none',sig.raw_state if sig else 'none',tm.get('refinement_attempted',0),tm.get('refinement_adopted',0),tm.get('refinement',0),tm.get('turn_specialist_attempted',0),int(mask.sum()),json.dumps(objs,ensure_ascii=False,allow_nan=False)])
    if i in shots:
     jpg=lambda path,img:cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,93])[1].tofile(str(path));jpg(dest/f'{key}_{i}.jpg',render.draw(img,res,{'centerline':True},ms));jpg(R/'raw'/f'{key}_{i}.jpg',img)
    i,img=ni,nimg
   np.savez_compressed(dest/f'{scene}_mask.npz',bits=np.stack(masks),first=start);file.flush();print(mode,key,scene,end-start+1,flush=True)
 meta.update(frontend_at_end=pipe._remote is not None,last_depth_error=getattr(pipe.metric_depth,'last_error',None));(dest/f'{key}_runtime.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8');pipe.close();src.close()
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
