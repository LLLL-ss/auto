"""Panels are sourced from decoded input frames and matched IDs, never synthetic images."""
from compare import R,B,read,index
import json,cv2
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17);TITLE=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',19)
def panel(data,k,frame,track,old,new,label):
 a,b=[index(v)[(k,frame,track)] for v in (old,new)]
 meta=json.loads((data/f'{k}_source.json').read_text('utf8'));f=frame-meta['frames'][0];cap=cv2.VideoCapture(str(data/f'KITTI_{k}.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();cap.release();assert ok
 ob=next(o for o in read(new/k/'objects.csv') if o['track_id']==b['det_track'] and int(o['frame'])==f);im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));box=[float(ob[z]) for z in ['x1','y1','x2','y2']];d=ImageDraw.Draw(im);d.rectangle(box,outline='#00f8cd',width=4);cx=(box[0]+box[2])/2;d.line([(cx,max(1,box[1]-30)),(cx,box[1])],fill='#00f8cd',width=3)
 out=Image.new('RGB',(700,291),'#15212b');out.paste(im.resize((700,212)),(0,36));d=ImageDraw.Draw(out);d.text((10,7),f'{label}  |  KITTI {k}  frame {frame}  ref #{track}',fill='white',font=TITLE);d.text((10,256),f"Ref {float(b['nearest']):.1f}-{float(b['furthest']):.1f} m    Default {float(a['estimate']):.1f} m    Experiment {float(b['estimate']):.1f} m",fill='#a6efe4',font=FONT);return out
def save(ps,path):
 out=Image.new('RGB',(1400,291*((len(ps)+1)//2)),'#15212b');
 for i,im in enumerate(ps):out.paste(im,(i%2*700,i//2*291))
 out.save(path,quality=91)
if __name__=='__main__':
 d=R/'fresh';rows=read(d/'paired.csv');ps=[]
 for k in sorted({r['key'] for r in rows}):
  # Valid labelled frame closest to clip midpoint, ties -> earlier frame, then lowest label ID.
  candidates=[r for r in rows if r['key']==k];x=min(candidates,key=lambda r:(abs(int(r['frame'])-56),int(r['frame']),int(r['gt_track'])));ps.append(panel(R/'fresh_data',k,int(x['frame']),int(x['gt_track']),d/'default',d/'new','New clip'))
 save(ps,R/'四个新视频.jpg');h=R/'holdout';save([panel(B.parent,'0056',67,3,B,R/'development/new','Improves'),panel(R.parent/'四视频测距证据_v0.30.0_20261120/KITTI','0015',61,6,h/'old',h/'new','Regresses')],R/'同一规则的正反例.jpg')

