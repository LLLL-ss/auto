import csv,sys,ast
from pathlib import Path
import cv2
from PIL import Image,ImageDraw,ImageFont
from score import R,ev,PREV
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
C=ev.rows(R/'corrections.csv'); P=ev.rows(R/'paired.csv');
def panel(k,n,dev=False):
 root=PREV/'full_data' if dev else R/'data';ev.LABELS=(PREV/'data' if dev else root)/'labels';cap=cv2.VideoCapture(str(root/f'KITTI_{k}.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,n);ok,im=cap.read();cap.release();assert ok
 src=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));gt=ev.annotations(k).get(n,[]);fix=next((x for x in C if x['drive']==k and int(x['frame'])==n),None);draw=ImageDraw.Draw(src)
 if fix:
  old,new=map(ast.literal_eval,(fix['old_box'],fix['new_box']));tid=int(fix['gt_id']) if fix['gt_id'] else None;text=f'旧框 / 修正框'+(' / 标注框' if tid is not None else '；无合格配对标注');
  for idx,b,*_ in gt:
   if idx==tid:draw.rectangle(b,outline='#62e7a1',width=2)
  draw.rectangle(old,outline='#ffd457',width=3);draw.rectangle(new,outline='#5ed9ff',width=2)
  l,t,r,b=new;cx,cy=(l+r)/2,(t+b)/2;wid=max(235,(r-l)*1.65,(b-t)*2.5);hei=wid*175/350; x=max(0,min(src.width-wid,cx-wid/2));y=max(0,min(src.height-hei,cy-hei/2)); crop=src.crop((round(x),round(y),round(x+wid),round(y+hei))).resize((350,175))
 else:
  text='没有触发修正；绿色为合格标注';
  for _,b,*_ in gt:draw.rectangle(b,outline='#62e7a1',width=3)
  if gt:
   _,bb,*_=max(gt,key=lambda g:(g[1][2]-g[1][0])*(g[1][3]-g[1][1])); cx,cy=(bb[0]+bb[2])/2,(bb[1]+bb[3])/2; wid=max(240,(bb[2]-bb[0])*1.7,(bb[3]-bb[1])*2.7);hei=wid/2; x=max(0,min(src.width-wid,cx-wid/2));y=max(0,min(src.height-hei,cy-hei/2));crop=src.crop((round(x),round(y),round(x+wid),round(y+hei))).resize((350,175))
  else: crop=src.resize((350,106))
 out=Image.new('RGB',(960,235),'#111925');d=ImageDraw.Draw(out);out.paste(src.resize((575,174)),(10,47));out.paste(crop,(600,47));d.text((10,9),f'KITTI {k} · 第 {n} 帧',font=font,fill='white');d.text((268,12),text,font=small,fill='#c3d4df');return out
if __name__=='__main__':
 out=Image.new('RGB',(960,980),'#111925');d=ImageDraw.Draw(out);d.text((12,4),'四条新录像   |   黄：旧跟踪框    蓝：开启本帧车宽修正    绿：有资格评分的真值',font=font,fill='white');
 for j,(k,n) in enumerate([('0035',114),('0039',367),('0046',66),('0052',23)]):out.paste(panel(k,n),(0,36+j*235))
 out.save(R/'四片对照.jpg',quality=91);panel('0029',119,True).save(R/'旧片复现.jpg',quality=92)
