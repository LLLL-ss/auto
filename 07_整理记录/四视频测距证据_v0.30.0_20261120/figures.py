from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
r=Path(__file__).resolve().parent
font=lambda n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
im=Image.new('RGB',(1220,435),'#f3f6f7');g=ImageDraw.Draw(im);g.text((18,8),'同一辆货车，为什么显示两个距离？',font=font(26),fill='#172e36');g.text((18,50),'云E29729_2 · 第 4724 帧 · v0.30.0 · 两边使用相同的 55% 人工参考比例',font=font(16),fill='#394e57');
for x,mode,title,source,caption in [(16,'normal','普通模式','本帧采纳深度模型；地面读数被拒绝。','滤波前 40.88 m → 跟踪后 37.52 m → 显示 20.6 m'),(618,'fast','快速模式','本帧采纳地面读数；跟踪器限制了单帧下降量。','滤波前 72.64 m → 跟踪后 95.73 m → 显示 52.6 m')]:
    src=Image.open(r/'after'/mode/'29729_2/4724.jpg');im.paste(src.crop((280,135,866,395)),(x,105));g.text((x,77),title,font=font(18),fill='#164d5b');g.text((x,374),source,font=font(17),fill='#132c33');g.text((x,403),caption,font=font(15),fill='#344d56')
im.save(r/'红货车同帧对照.jpg',quality=95)
im=Image.new('RGB',(960,2*305),'white');g=ImageDraw.Draw(im)
for idx,(key,frame) in enumerate([('29415_1',16030),('29415_2',11928),('29729_1',5990),('29729_2',13822)]):
    x,y=idx%2*480,idx//2*305;g.text((x+10,y+4),f'云E{key} · 第 {frame} 帧 · 普通模式',font=font(17),fill='#172e36');im.paste(Image.open(r/'after/normal'/key/f'{frame}.jpg').resize((480,270),Image.Resampling.LANCZOS),(x,y+33))
im.save(r/'四视频样帧.jpg',quality=94)
