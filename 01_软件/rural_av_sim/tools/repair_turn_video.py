"""Exact-frame road-mask diagnostics and continuous turn regression for v0.9.2."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
ROOT=PROJECT.parents[1]
RECORD=ROOT/'07_整理记录/弯道专项修复_v0.9.2_20261108'
VIDEO=ROOT/'02_原始数据/行车录像/云E29729_2.mp4'


def save_image(path,img):
    path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode(path.suffix,img)[1].tofile(str(path))


def diagnose(index):
    from ruralav.config import load_config,apply_camera_profile,resolve_device
    from ruralav.perception.segmentation import build_segmenter,build_refiner,build_turn_specialist
    cfg,_=apply_camera_profile(load_config(),VIDEO);device=resolve_device(cfg)
    cap=cv2.VideoCapture(str(VIDEO));cap.set(1,index);ok,img=cap.read();cap.release()
    if not ok:raise RuntimeError('Cannot decode diagnostic frame')
    out=RECORD/f'diagnose_{index}';out.mkdir(parents=True,exist_ok=True)
    npz={};tiles=[];summaries={}
    for name,factory in [('base',build_segmenter),('B2',build_refiner),('specialist',build_turn_specialist)]:
        model=factory(cfg,device,img.shape[1],img.shape[0])
        if model is None:continue
        p=model.predict(img);context=model.surface_context()
        semantic=model._scene_probabilities.float().cpu().numpy()
        ids=model.model.config.id2label
        npz[name]=p.astype(np.float16);npz[name+'_sidewalk']=context.astype(np.float16)
        npz[name+'_semantic']=semantic.astype(np.float16)
        small=cv2.resize(img,(640,360));colored=small.copy();mask=p>=.5
        colored[mask]=(colored[mask]*.65+np.array([60,200,60])*.35).astype(np.uint8)
        cv2.putText(colored,name,(14,40),cv2.FONT_HERSHEY_SIMPLEX,1,(30,30,255),2)
        tiles.append(colored)
        # The clear foreground patch and the vegetation just above its verge.
        stats={}
        for region,(a,b,c,d) in {'foreground_hole':(.48,.83,.82,.97),'upper_road':(.4,.66,.7,.76),'vegetation':(.3,.48,.55,.58)}.items():
            h,w=semantic.shape[1:];values=semantic[:,int(b*h):int(d*h),int(a*w):int(c*w)].mean((1,2))
            stats[region]=sorted([(str(ids.get(i,ids.get(str(i),i))),round(float(v),4)) for i,v in enumerate(values)],key=lambda x:-x[1])[:6]
        summaries[name]=stats
        del model
    np.savez_compressed(out/'semantic.npz',**npz)
    save_image(out/'models.jpg',np.vstack(tiles))
    (out/'regions.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=False,indent=2),flush=True)


def replay(label,start=292.,end=312.,warmup=0,config=None):
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    src=VideoSource(VIDEO);pipe=Pipeline(load_config(config),VIDEO,src.width,src.height)
    out=RECORD/label;out.mkdir(parents=True,exist_ok=True)
    renderer=Renderer(pipe.cfg,pipe.cam);rows=[]
    first,last=round(start*src.fps),round(end*src.fps)
    src.seek(max(0,first-warmup))
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),src.fps,(960,540))
    for _ in range(last-max(0,first-warmup)):
        idx,img=src.read()
        if img is None:raise RuntimeError('Unexpected EOF')
        result=pipe.process(idx,src.time_of(idx),img)
        if idx<first:continue
        g=result.road
        row={'frame':idx,'t':result.t_s,'status':g.status,'reason':g.reason,'confidence':g.confidence,
             'parts':g.conf_parts,'timing':result.timing_ms,'motion_rate':result.motion.yaw_rate_deg_s,
             'center':None if g.center_px is None else g.center_px.tolist(),
             'reference':None if g.ref_px is None else g.ref_px.tolist(),
             'corridor':None if result.corridor_px is None else result.corridor_px.tolist()}
        row['path_model']=g.path_model;row['width']=g.width
        if g.path_camera is not None:
            row['path_projection']={k:getattr(g.path_camera,k) for k in ['width','height','fx','fy','cx','cy','pitch','yaw','height_m']}
            row['path_projection'].update(calibrated=g.path_camera.calibrated,
                H=None if g.path_camera.H is None else np.asarray(g.path_camera.H).tolist(),
                dist=None if g.path_camera.dist is None else np.asarray(g.path_camera.dist).tolist())
            row['reference_ground']=g.ref_ground.tolist()
            row['center_ground']=g.center_ground.tolist()
        mask=result.road_mask
        if mask is not None:
            row['near_road_fraction']=float(mask[int(.78*mask.shape[0]):int(.97*mask.shape[0]),int(.35*mask.shape[1]):int(.85*mask.shape[1])].mean())
        rows.append(row)
        visual=renderer.draw(img,result,{'bev':False})
        writer.write(cv2.resize(visual,(960,540)))
        if idx%16==1 or idx in [4833,4828,4840]:
            save_image(out/f'{idx:05d}.jpg',cv2.resize(visual,(960,540)))
            if mask is not None:save_image(out/f'{idx:05d}_mask.png',mask*255)
        if len(rows)%64==0:print(label,idx,flush=True)
    writer.release();src.close()
    (out/'frames.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    (out/'pipeline.json').write_text(json.dumps(pipe.describe(),ensure_ascii=False,indent=2),encoding='utf-8')
    print(label,len(rows),'complete',flush=True)


def scan_video():
    """Scan the entire source at one-second spacing for semantic repair candidates.

    This is a mask diagnostic, not a substitute for continuous pipeline replay.
    It deliberately reports candidate evidence without claiming ground truth.
    """
    from ruralav.config import load_config,apply_camera_profile,resolve_device
    from ruralav.perception.segmentation import build_segmenter,build_turn_specialist
    from ruralav.perception.surface import PavedSurfaceRecovery
    cfg,_=apply_camera_profile(load_config(),VIDEO);device=resolve_device(cfg)
    cap=cv2.VideoCapture(str(VIDEO));fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width,height=int(cap.get(3)),int(cap.get(4))
    primary=build_segmenter(cfg,device,width,height);specialist=build_turn_specialist(cfg,device,width,height)
    recovery=PavedSurfaceRecovery(cfg);rows=[];candidates=[]
    for idx in range(total):
        if not cap.grab():break
        if idx%round(fps):continue
        ok,img=cap.retrieve()
        if not ok:raise RuntimeError('Cannot retrieve full-video diagnostic frame')
        prob=primary.predict(img);s=primary.surface_context()
        prob=recovery.refine(prob,s,img,.473*height)
        suspect=recovery.needs_near_review(prob,s)
        fraction=0.;after=prob
        if suspect:
            hint=specialist.predict(img)
            after=recovery.recover_near(prob,s,hint,img,.473*height)
            fraction=recovery.last_near_fraction
            candidates.append((fraction,idx,img.copy(),prob.copy(),after.copy()))
        rows.append({'frame':idx,'t':idx/fps,'near_review':suspect,'recovered_fraction':fraction})
        if len(rows)%120==0:print('full-video scan',len(rows),'samples',flush=True)
    cap.release()
    chosen=[]
    for item in sorted(candidates,key=lambda x:-x[0]):
        if all(abs(item[1]-old[1])/fps>10 for old in chosen):chosen.append(item)
        if len(chosen)==12:break
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    sheets=[]
    for k,(fraction,idx,img,before,after) in enumerate(chosen):
        pair=Image.new('RGB',(1280,400),'white');draw=ImageDraw.Draw(pair)
        draw.text((10,5),f'{idx/fps:.1f}秒 / 第{idx}帧 · 语义候选检查 · 修补{fraction:.1%}',font=font,fill='black')
        for n,p in enumerate([before,after]):
            small=cv2.resize(img,(640,360));m=p>=.5
            small[m]=(small[m]*.65+np.array([60,200,60])*.35).astype(np.uint8)
            pair.paste(Image.fromarray(cv2.cvtColor(small,cv2.COLOR_BGR2RGB)),(n*640,40))
        pair.save(RECORD/f'scan_{idx:05d}.jpg',quality=92);sheets.append(pair)
    for offset in range(0,len(sheets),4):
        sheet=Image.new('RGB',(1280,400*len(sheets[offset:offset+4])),'white')
        for j,pair in enumerate(sheets[offset:offset+4]):sheet.paste(pair,(0,j*400))
        sheet.save(RECORD/f'全视频候选复查_{offset//4+1}.jpg',quality=90)
    report={'source_video':str(VIDEO),'video_frames':total,'fps':fps,'sampling':'one frame per approximately one second',
        'samples':len(rows),'candidate_samples':sum(r['near_review'] for r in rows),
        'repaired_samples':sum(r['recovered_fraction']>0 for r in rows),'rows':rows,
        'scope':'current-model semantic candidate scan; not expert ground truth; not continuous pipeline output'}
    (RECORD/'full_video_scan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k!='rows'},flush=True)


def regression(label):
    import tools.turn_scene_experiment as experiment
    experiment.RECORD=RECORD
    experiment.WINDOWS=[w for w in experiment.WINDOWS if w[0]!='bend_300']
    experiment.WINDOWS+=[('target4833',292.,312.),('bend_057',53.,61.),('bend_623',619.,627.),
                         ('bend_648',644.,652.),('bend_774',770.,778.),('bend_950',946.,954.)]
    experiment.run(label)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['diagnose','replay','scan','regression'])
    p.add_argument('--frame',type=int,default=4833);p.add_argument('--label',default='before')
    p.add_argument('--start',type=float,default=292.);p.add_argument('--end',type=float,default=312.)
    p.add_argument('--warmup',type=int,default=0);p.add_argument('--config');args=p.parse_args()
    RECORD.mkdir(parents=True,exist_ok=True)
    if args.action=='diagnose':diagnose(args.frame)
    elif args.action=='scan':scan_video()
    elif args.action=='regression':regression(args.label)
    else:replay(args.label,args.start,args.end,args.warmup,args.config)
