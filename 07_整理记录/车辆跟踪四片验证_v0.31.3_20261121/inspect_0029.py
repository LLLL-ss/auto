from panels import *

def review():
    k='0029';v=R/'full_data'/f'KITTI_{k}.mp4'; truth=ev.annotations(k);sheet=Image.new('RGB',(1480,544),'#132431');d=ImageDraw.Draw(sheet);tag(d,(12,8),'KITTI 0029｜绿=合格标注，橙=车辆检测（数字为跟踪编号，—为未编号）。只显示车辆。',size=21)
    for i,n in enumerate((296,299)):
        for j,arm in enumerate(('old','new')):
            im=image(v,n);dr=ImageDraw.Draw(im);obs=[o for o in ev.rows(R/'full'/arm/k/'objects.csv') if int(o['frame'])==n and o['cls'] in {'car','truck','bus'} and o['detection_source']=='detector'];
            for o in obs:
                box=[float(o[x]) for x in ('x1','y1','x2','y2')];dr.rectangle(box,outline='#ffab49',width=3);dr.text((box[0],max(0,box[1]-20)),o['track_id'] or '—',font=font(18),fill='#ffab49',stroke_width=1,stroke_fill='black')
            for tid,box,*_ in truth.get(n,[]):dr.rectangle(box,outline='#70ffc0',width=2)
            x=10+734*j;y=43+248*i;tag(d,(x,y),f'{"旧版" if arm=="old" else "开补偿"}  /  源帧 {n}  /  输出 {len(obs)}');sheet.paste(im.resize((718,217),Image.Resampling.LANCZOS),(x,y+25))
    sheet.save(R/'0029交会对照.jpg',quality=92)
if __name__=='__main__':review()
