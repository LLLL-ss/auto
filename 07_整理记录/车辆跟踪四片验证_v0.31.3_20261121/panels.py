"""Representative frames, fixed before inspecting the complete-run scores."""
from pathlib import Path
import csv,sys
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'data'));import evaluate as ev
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)

def image(p,i):
    cap=cv2.VideoCapture(str(p));cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read();cap.release();assert ok
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))

def tag(d,pt,text,fill='white',size=16):d.text(pt,text,font=font(size),fill=fill)

def save_panels():
    sheet=Image.new('RGB',(1260,520),'#132431');d=ImageDraw.Draw(sheet);tag(d,(12,8),'四段独立录像｜每段取全程中点，绿色为当帧合格车辆标注（并非所有真实车辆）',size=22)
    for j,(k,n) in enumerate([('0027',94),('0028',215),('0029',215),('0032',195)]):
        img=image(R/'full_data'/f'KITTI_{k}.mp4',n);dr=ImageDraw.Draw(img);gt=ev.annotations(k).get(n,[])
        for tid,box,*_ in gt:dr.rectangle(tuple(map(round,box)),outline='#62f79d',width=3)
        x=10+625*(j%2);y=50+232*(j//2);tag(d,(x,y),f'KITTI {k}  /  源帧 {n}  /  合格车辆 {len(gt)}');sheet.paste(img.resize((615,186),Image.Resampling.LANCZOS),(x,y+26))
    sheet.save(R/'四段全片抽查.jpg',quality=91)
    prev=R.parent/'远处小车排查_v0.31.2_20261120';ev.LABELS=prev/'四段新视频/labels';k='0022';n=47;i=n-24
    img=image(prev/'四段新视频/KITTI_0022.mp4',i);box=next(o[1] for o in ev.annotations(k)[n] if o[0]==2)
    sheet=Image.new('RGB',(1200,330),'#132431');d=ImageDraw.Draw(sheet);tag(d,(12,8),'开发反例：同一辆车、同一帧｜源帧 47，绿=官方车框，橙=当帧车辆检测输出',size=21)
    for j,(lab,p) in enumerate([('旧版：邻车有框，这辆车漏配',prev/'fresh/normal/0022'),('开补偿：出现当帧框，但还没有稳定编号',R/'dev/new/0022')]):
        t=img.copy();dr=ImageDraw.Draw(t);obs=[x for x in ev.rows(p/'objects.csv') if int(x['frame'])==i and x['cls'] in ('car','truck','bus') and x['detection_source']=='detector'];
        for x in obs:dr.rectangle(tuple(float(x[z]) for z in ('x1','y1','x2','y2')),outline='#ffa236',width=2)
        dr.rectangle(tuple(box),outline='#52fcb7',width=1);crop=t.crop((178,142,442,265)).resize((568,256),Image.Resampling.NEAREST);x=10+j*600;tag(d,(x,45),lab);sheet.paste(crop,(x,70))
    sheet.save(R/'开发反例对照.jpg',quality=93)
if __name__=='__main__':save_panels()
