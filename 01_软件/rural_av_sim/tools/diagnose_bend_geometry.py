"""Cache exact current observations for geometry-only debugging of 106–124s."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import pickle
import shutil
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
ROOT=PROJECT.parents[1]
RECORD=ROOT/'07_整理记录/弯道几何修复_v0.9.3_20261108'
VIDEO=ROOT/'02_原始数据/行车录像/云E29729_2.mp4'


def save_image(path,img):
    path.parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode(path.suffix,img)[1].tofile(str(path))


def capture(start=106.,end=124.,warmup_s=6.):
    if (RECORD/'observations.pkl.gz').exists() or (RECORD/'before/frames.json').exists():
        raise FileExistsError('修改前观测已保存；请使用新的记录目录，不能覆盖原始对照')
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    RECORD.mkdir(parents=True,exist_ok=True)
    backup=RECORD/'修改前'
    if not (backup/'ruralav').exists():
        shutil.copytree(PROJECT/'ruralav',backup/'ruralav',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(PROJECT/'configs',backup/'configs')
        shutil.copy2(PROJECT/'README.md',backup/'README.md')
        shutil.copy2(ROOT/'README_项目总览.md',backup/'README_项目总览.md')
    src=VideoSource(VIDEO);pipe=Pipeline(load_config(),VIDEO,src.width,src.height)
    renderer=Renderer(pipe.cfg,pipe.cam)
    class Spy:
        def __init__(self,inner):self.inner=inner;self.road=None;self.transform=None
        def reset(self):self.inner.reset()
        def update(self,road,motion,transform,prob,t):
            self.road=copy.deepcopy(road);self.transform=None if transform is None else transform.copy()
            return self.inner.update(road,motion,transform,prob,t)
    spy=Spy(pipe.turn_path);pipe.turn_path=spy
    first,last=round(start*src.fps),round(end*src.fps)
    src.seek(max(0,round((start-warmup_s)*src.fps)))
    out=RECORD/'before';out.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),src.fps,(960,540))
    records=[];brief=[]
    while src.next_idx<last:
        idx,img=src.read()
        if img is None:raise RuntimeError('Unexpected EOF')
        result=pipe.process(idx,src.time_of(idx),img)
        if idx<first:continue
        records.append({'frame':idx,'t':result.t_s,'road':spy.road,'motion':copy.deepcopy(result.motion),
            'transform':spy.transform,'camera':copy.deepcopy(pipe.cam),
            'prob':pipe.previous_road_prob.astype(np.float16),'mask':result.road_mask,
            'road_after':copy.deepcopy(result.road),'steer':copy.deepcopy(result.steer),
            'corridor':result.corridor_px,'cfg':pipe.cfg if not records else None})
        row={'frame':idx,'t':result.t_s,'status':result.road.status,'reason':result.road.reason,
             'raw_width':spy.road.width,'raw_parts':spy.road.conf_parts,
             'raw_coef':None if spy.road.coef is None else spy.road.coef.tolist(),
             'width':result.road.width,'x_near':result.road.x_near,'x_far':result.road.x_far,
             'coef':None if result.road.coef is None else result.road.coef.tolist(),
             'ref_coef':None if result.road.ref_coef is None else result.road.ref_coef.tolist(),
             'parts':result.road.conf_parts,'motion_rate':result.motion.yaw_rate_deg_s}
        brief.append(row)
        painted=renderer.draw(img,result,{'bev':False});writer.write(cv2.resize(painted,(960,540)))
        if idx%16==4 or abs(result.t_s-round(result.t_s))<.025:
            save_image(out/f'{idx:05d}.jpg',cv2.resize(painted,(960,540)))
        if len(records)%64==0:print('capture',idx,flush=True)
    writer.release();src.close()
    with gzip.open(RECORD/'observations.pkl.gz','wb',compresslevel=3) as f:pickle.dump(records,f,protocol=4)
    (out/'frames.json').write_text(json.dumps(brief,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'pipeline.json').write_text(json.dumps(pipe.describe(),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Captured',len(records),'exact frames',flush=True)


def load_cache():
    # Created by capture() in this task from local native dataclasses only.
    with gzip.open(RECORD/'observations.pkl.gz','rb') as f:return pickle.load(f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['capture'])
    p.add_argument('--start',type=float,default=106.);p.add_argument('--end',type=float,default=124.)
    p.add_argument('--warmup-s',type=float,default=6.);a=p.parse_args()
    capture(a.start,a.end,a.warmup_s)
