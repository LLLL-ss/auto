from score import *
from PIL import Image,ImageDraw,ImageFont
import cv2
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16);big=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',18)
def imgat(p,f):
 cap=cv2.VideoCapture(str(p));cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();cap.release();assert ok;return Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
ev.LABELS=O/'fresh_data/labels';gt=ev.annotations('0059');out=Image.new('RGB',(1080,575),'#15232c');dr=ImageDraw.Draw(out);dr.text((8,7),'KITTI 0059 / car #12     Magenta: reference    Amber: best model vehicle box    Cyan: matched displayed box',font=font,fill='white')
for i,(arm,size) in enumerate([('normal',832),('detail',1280)]):
 tr=records(R/'case'/arm,'0059');
 for j,n in enumerate([50,68,78]):
  f=n-24;b=next(x[1] for x in gt[n] if x[0]==12);g=gt[n];idx=next(h for h,v in enumerate(g) if v[0]==12);frame=imgat(O/'fresh_data/KITTI_0059.mp4',f);cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2;l,u=int(cx)-64,int(cy)-36;im=frame.crop((l,u,l+128,u+72)).resize((360,202),Image.Resampling.NEAREST);d=ImageDraw.Draw(im)
  def rect(box,color):d.rectangle([(box[0]-l)*360/128,(box[1]-u)*202/72,(box[2]-l)*360/128,(box[3]-u)*202/72],outline=color,width=2)
  rect(b,'#ff4ddb');st=tr[f];ds=cars(st['model']);ov,ind=max((ev.iou(b,x['box']),pos) for pos,x in enumerate(ds));
  if ov>.1:rect(ds[ind]['box'],'#ffbb3f')
  es=cars(st['pipeline']);ei=matched(g,es).get(idx)
  if ei is not None:rect(es[ei]['box'],'#00e4e4')
  x=j*360;y=37+i*269;out.paste(im,(x,y+24));dr.text((x+8,y),f'{size} px | source frame {n}',font=big,fill='white');dr.text((x+8,y+231),f'model IoU {ov:.2f} | displayed match: {"yes" if ei is not None else "no"}',font=font,fill='#a8e8db')
out.save(R/'0059阶段对照.jpg',quality=94)
ev.LABELS=R/'四段新视频/labels';summary=json.loads((R/'fresh.json').read_text('utf8'));out=Image.new('RGB',(1320,504),'#15232c');dr=ImageDraw.Draw(out)
for i,k in enumerate(ev.KEYS):
 x=i%2*660;y=i//2*252;im=Image.open(R/'fresh/normal'/k/'frame32.jpg').convert('RGB');d=ImageDraw.Draw(im);start=json.loads((R/'四段新视频'/f'{k}_source.json').read_text('utf8'))['frames'][0];
 for _,box,_,_ in ev.annotations(k).get(start+32,[]):d.rectangle(tuple(box),outline='#ff4ddb',width=2)
 out.paste(im.resize((660,200)),(x,y+42));c=summary['normal'][k]['counts'];e=summary['detail'][k]['counts'];label=f"matched {c['matched']} vs {e['matched']} / {c['eligible']}" if c['eligible'] else 'no eligible vehicle labels';dr.text((x+6,y+6),f'KITTI {k} | frame {start+32} | clip: {label}',font=big,fill='white')
out.save(R/'四个新片抽查.jpg',quality=90)
