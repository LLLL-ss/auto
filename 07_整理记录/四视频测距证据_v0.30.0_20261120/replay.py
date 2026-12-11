"""Paired fresh GPU inference. Example: python replay.py before (or after). No cached detections."""
from pathlib import Path
import argparse, csv, json, math, os, subprocess, sys, tempfile, zipfile, zlib
R=Path(__file__).resolve().parent; P=R.parent.parent; APP=P/'01_软件'/'rural_av_sim'; VIDEO=P/'02_原始数据'/'行车录像'
# (first, inclusive last); 16 frames at each start are warm-up. Last window of 29729_2 reproduces the previous truck check.
WINDOWS={'29415_1':[(668,779),(15970,16097)],'29415_2':[(11586,11713),(11868,11979)],'29729_1':[(5930,6057),(6620,6731)],'29729_2':[(13762,13889),(4664,4759)]}

def run(stage,key,mode,source):
    os.environ['RURALAV_RESOURCE_DIR']=str(APP);os.chdir(APP);sys.path.insert(0,str(source));import numpy as np, cv2, torch
    from ruralav import config,__version__
    from ruralav.video import VideoSource
    from ruralav.pipeline import Pipeline
    from ruralav.export import ObstacleCSV
    from ruralav.viz.render import Renderer
    assert __version__=={'before':'0.29.0','after':'0.30.0'}[stage]; assert torch.cuda.is_available()
    torch.manual_seed(0);np.random.seed(0);v=next(VIDEO.glob('*'+key+'.mp4'));src=VideoSource(v); cfg=config.load_config('configs/fast.yaml' if mode=='fast' else None)
    out=R/stage/mode/key;out.mkdir(parents=True,exist_ok=True);p=Pipeline(cfg,v,src.width,src.height,front_process=False); render=Renderer(cfg,p.cam);obs=ObstacleCSV(out/'objects.csv');desc=p.describe();(out/'runtime.json').write_text(json.dumps({'version':__version__,'fps':src.fps,'frames':src.frame_count,'gpu':torch.cuda.get_device_name(0),**{k:desc[k] for k in ('device','profile','detector','metric_depth','segmenter','refiner')}},ensure_ascii=False,default=str,indent=2),encoding='utf-8')
    try:
        with (out/'frames.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow('window frame warm crc32 objects road turn angle_deg advisory'.split())
            for start,end in WINDOWS[key]:
                p.reset();src.seek(start)
                for n in range(start,end+1):
                    i,img=src.read();assert i==n and img is not None,(v,n,i);r=p.process(i,src.time_of(i),img);obs.write(r)
                    w.writerow([start,i,int(i-start<16),zlib.crc32(memoryview(img)),len(r.obstacles),r.road.status,r.vehicle_turn.direction,r.vehicle_turn.angle_deg,r.advisory.state]);
                    if i in {start+60,end}: cv2.imencode('.jpg',render.draw(img,r))[1].tofile(str(out/f'{i}.jpg'))
                f.flush();print(stage,mode,key,start,end,flush=True)
    finally: obs.close();p.close();src.close()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['before','after']);parser.add_argument('worker',nargs='*');args=parser.parse_args()
    if args.worker: run(args.stage,args.worker[0],args.worker[1],Path(args.worker[2]));return
    with tempfile.TemporaryDirectory() as tmp:
        source=APP
        if args.stage=='before':
            with zipfile.ZipFile(R/'v0.29.0_修改前.zip') as z:z.extractall(tmp)
            source=Path(tmp)
        for key in WINDOWS:
            for mode in ('normal','fast'):
                subprocess.run([sys.executable,'-u',__file__,args.stage,key,mode,str(source)],check=True)
if __name__=='__main__':main()
