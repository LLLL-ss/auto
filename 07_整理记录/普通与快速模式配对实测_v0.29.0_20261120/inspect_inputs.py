from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import sys,os,json,cv2,numpy as np
from study import R,P,A,V,WINDOWS
from ruralav.video import VideoSource
from ruralav import config
cfg=config.load_config();fast=config.load_config('configs/fast.yaml'); report={}
for key,windows in WINDOWS.items():
 video=next(V.glob('*'+key+'.mp4'));sc=VideoSource(video);v,p=config.apply_camera_profile(cfg,video);f,_=config.apply_camera_profile(fast,video)
 def flat(tree,pre=''):
  if isinstance(tree,dict): return {path:value for k,v in tree.items() for path,value in flat(v,pre+'.'+k if pre else k).items()}
  return {pre:tree}
 b,c=flat(v),flat(f);report[key]={'profile':p,'different':{k:[b.get(k),c.get(k)] for k in sorted(set(b)|set(c)) if b.get(k)!=c.get(k)}}
 for scene,start,end,shots in windows:
  for idx in shots:
   sc.seek(idx);i,im=sc.read();assert i==idx; im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);im=Image.fromarray(im).resize((640,360));(R/'unmarked').mkdir(exist_ok=True);im.save(R/'unmarked'/f'{key}_{idx}.jpg',quality=94)
 sc.close()
(R/'effective_diff.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print(report)
files=[(key,idx) for key,windows in WINDOWS.items() for scene,start,end,shots in windows for idx in shots];font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
for j in range(0,len(files),4):
 out=Image.new('RGB',(1280,784),'white');draw=ImageDraw.Draw(out)
 for n,(v,i) in enumerate(files[j:j+4]):
  x=n%2*640;y=n//2*392;im=Image.open(R/'unmarked'/f'{v}_{i}.jpg');out.paste(im,(x,y+32));draw.text((x+4,y+5),f'{v} frame {i} | coordinates across 640 x 360',fill='black',font=font)
  for sx in range(50,640,50):draw.line([(x+sx,y+32),(x+sx,y+36)],fill='white');draw.text((x+sx-7,y+16),str(sx),fill='black')
  for sy in range(50,360,50):draw.text((x+2,y+32+sy),str(sy),fill='white',stroke_width=1,stroke_fill='black')
 out.save(R/f'unmarked{j//4+1}.jpg',quality=93)
