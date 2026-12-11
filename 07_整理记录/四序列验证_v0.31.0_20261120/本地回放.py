"""Offline release smoke: fresh inference, compare identical decoded frames to v0.30.0 rows."""
import csv, json, os, subprocess, sys, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "四视频测距证据_v0.30.0_20261120"
PROJECT = BASE.parent.parent
APP = PROJECT/'01_软件/rural_av_sim'
WINDOWS = {'29415_1': (668, 728), '29415_2': (11586, 11646), '29729_1': (5930, 5990), '29729_2': (4664, 4724)}


def run(key, mode):
    import cv2, numpy as np, torch
    os.chdir(APP); sys.path.insert(0, str(APP))
    from ruralav import __version__, config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    from ruralav.export import ObstacleCSV
    assert __version__ == '0.31.0' and torch.cuda.is_available()
    torch.manual_seed(0); np.random.seed(0)
    video = PROJECT/f'02_原始数据/行车录像/云E{key}.mp4'
    src = VideoSource(video); cfg = config.load_config('configs/fast.yaml' if mode == 'fast' else None)
    out = HERE/'回放'/mode/key; out.mkdir(parents=True, exist_ok=True)
    a,b=WINDOWS[key]; old=BASE/'after'/mode/key
    with (old/'frames.csv').open(encoding='utf8') as f: frames={int(row['frame']):row for row in csv.DictReader(f)}
    with (old/'objects.csv').open(encoding='utf-8-sig') as f: base={(int(row['frame']),row['track_id'],row['cls'],row['x1'],row['y1'],row['x2'],row['y2']):row for row in csv.DictReader(f) if a<=int(row['frame'])<=b}
    p=Pipeline(cfg,video,src.width,src.height,front_process=False); render=Renderer(cfg,p.cam); objects=ObstacleCSV(out/'objects.csv'); count=hints=0
    try:
        p.reset();src.seek(a)
        for k in range(a,b+1):
            idx,img=src.read(); assert idx==k and zlib.crc32(memoryview(img))==int(frames[k]['crc32'])
            res=p.process(idx,src.time_of(idx),img);objects.write(res); count+=len(res.obstacles)
            for ob in res.obstacles:
                assert ob.distance_display_text == ob.distance_text
                hints+=bool(ob.distance_caveat)
            rendered=render.draw(img,res)
            if idx==b: cv2.imencode('.jpg', rendered)[1].tofile(str(out/f'{b}.jpg'))
    finally: objects.close();p.close();src.close()
    with (out/'objects.csv').open(encoding='utf-8-sig') as f: fresh={(int(row['frame']),row['track_id'],row['cls'],row['x1'],row['y1'],row['x2'],row['y2']):row for row in csv.DictReader(f)}
    paired=base.keys()&fresh.keys(); example=[{k:v for k,v in row.items() if k in ('frame','cls','distance_m','distance_caveat')} for key_,row in fresh.items() if key_[0]==b]
    stats={'version':__version__,'video':key,'mode':mode,'start':a,'end':b,'frames':b-a+1,'objects':count,'has_diagnostic':hints,'paired':len(paired),'only_old':len(base.keys()-fresh.keys()),'only_new':len(fresh.keys()-base.keys()),'paired_radial_changes_csv_precision':sum(base[k]['distance_m']!=fresh[k]['distance_m'] for k in paired),'last_frame':example}
    (out/'核对.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8'); print(stats,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1: run(*sys.argv[1:])
    else:
        for key,mode in [*((k,'normal') for k in WINDOWS),('29729_2','fast')]:
            subprocess.run([sys.executable,'-u',__file__,key,mode],check=True)

