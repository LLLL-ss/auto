from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import cv2,sys
from compare import R,read
sys.path.insert(0,str(R/'fresh_data'));from evaluate import annotations, iou
k='0059';t=12;gt=annotations(k);obs=read(R/'fresh/default'/k/'objects.csv');cap=cv2.VideoCapture(str(R/'fresh_data'/f'KITTI_{k}.mp4'));out=Image.new('RGB',(1050,382),'#16212b');draw=ImageDraw.Draw(out);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17);draw.text((10,8),'KITTI 0059 | Missing match: reference #12 (magenta)   /   accepted vehicle detections (cyan)',font=font,fill='white');frames=(50,65,81)
for j,n in enumerate(frames):
 f=n-24;cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;im=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));_,box,near,far=next(g for g in gt[n] if g[0]==t);active=[o for o in obs if o['frame']==str(f) and o['cls'] in ('car','truck','bus') and o['detection_source']=='detector'];ds=[[float(o[m]) for m in ('x1','y1','x2','y2')] for o in active];d=ImageDraw.Draw(im)
 for b in ds:d.rectangle(b,outline='#00d8c0',width=1)
 d.rectangle(box,outline='#ff40de',width=1);cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2;l=int(cx)-70;u=int(cy)-56;out.paste(im.crop((l,u,l+140,u+112)).resize((350,280),resample=Image.Resampling.NEAREST),(j*350,46));draw.text((j*350+9,332),f'frame {n}  |  box {box[3]-box[1]:.1f} px high',font=font,fill='white');draw.text((j*350+9,356),f'{near:.1f}-{far:.1f} m  |  best IoU {max([iou(box,b) for b in ds] or [0]):.2f}',font=font,fill='#94ded3')
cap.release();out.save(R/'0059远车漏配.jpg',quality=94)
