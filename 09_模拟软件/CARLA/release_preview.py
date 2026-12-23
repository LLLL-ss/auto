"""Make local QC thumbnails outside the upload packages."""
from build_rural_route_split import DATA,AUDIT,put,encode,read
import cv2,numpy as np
import json
root=DATA/'training_release_v2'
cards=[]
for path in ('road/mixed_ai','obstacle'):
    folder=root/path
    for row in read(folder/'annotation_manifest.csv'):
        sid=row['sample_id']
        image=cv2.imread(str(folder/row['image']))
        orig=image.copy()
        h,w=orig.shape[:2]
        if path=='obstacle':
            key='异物检测'
            names=[]
            for l in (folder/row['label']).read_text().splitlines():
                k,x,y,u,v=map(float,l.split())
                names.append(['落石','堆积物','其他'][int(k)])
                cv2.rectangle(image,(round((x-u/2)*w),round((y-v/2)*h)),(round((x+u/2)*w),round((y+v/2)*h)),(0,220,255),3)
            note=' · '.join(names) or '弱背景'
        else:
            key='实拍道路' if row['domain']=='real_rural' else 'CARLA 道路'
            mask=cv2.imread(str(folder/row['mask']),0)
            layer=image.copy()
            layer[mask==1]=(84,225,37)
            layer[mask==255]=(161,67,159)
            image=cv2.addWeighted(image,.63,layer,.37,0)
            note='路面 {:.0%} · 忽略 {:.0%}'.format((mask==1).mean(),(mask==255).mean())
        thumb='preview/'+sid+'.jpg'
        v=cv2.resize(np.hstack([orig,image]),(960,round(h*480/w)),interpolation=cv2.INTER_AREA)
        put(AUDIT/thumb,encode(v,'.jpg'))
        cards.append(dict(k=key,s=row['split'],id=sid,group=row['route_group'],note=note,img=thumb,full='../training_release_v2/'+path+'/'+row['image'],label='../training_release_v2/'+path+'/'+(row.get('mask') or row['label'])))
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练数据 v2 · 逐图核对</title>
<style>body{font:16px/1.5 system-ui,"Microsoft YaHei";max-width:1550px;margin:auto;padding:20px;background:#f3f6f7;color:#132c36}header{position:sticky;top:0;background:#f3f6f7;padding:12px 0;z-index:1}h1{font-size:25px;margin:0}select,input{padding:9px;border:1px solid #ced8df;border-radius:6px;max-width:100%;margin-right:10px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,615px),1fr));gap:18px}article{background:white;border-radius:10px;overflow:hidden}article p{padding:0 15px;overflow-wrap:anywhere}img{display:block;width:100%}a{color:#07695a}small{color:#44626b}b{color:#005747}</style>
<h1>训练数据 v2 · 逐图核对</h1><p>左侧为入包图像，右侧为弱标注。绿色表示路面，紫色为忽略区域，黄色框表示异物。单击图像查看大图。此处不展示测试集。</p>
<header><select id="kind"><option value="">全部任务</option><option>实拍道路</option><option>异物检测</option><option>CARLA 道路</option></select><select id="part"><option value="">全部分区</option><option value="train">训练</option><option value="val">内部验证</option></select><input id="query" placeholder="地图、路段、类别或编号"><b id="count"></b></header><main></main>
<script>const data=CARDS;const get=s=>document.querySelector(s);
function draw(){const items=data.filter(r=>(!get('#kind').value||get('#kind').value===r.k)&&(!get('#part').value||get('#part').value===r.s)&&[r.id,r.note,r.group].join(' ').toLowerCase().includes(get('#query').value.toLowerCase().trim()));get('#count').textContent=items.length+' 张';get('main').innerHTML=items.map(r=>'<article><p><b>'+r.k+' · '+r.group+'</b>　'+(r.s==='val'?'内部验证':'训练')+'　'+r.note+'</p><a target="_blank" href="'+r.img+'"><img loading="lazy" alt="'+r.id+'" src="'+r.img+'"></a><p><small>'+r.id+'</small>　<a target="_blank" href="'+r.full+'">入包图</a>　<a target="_blank" href="'+r.label+'">标签</a></p></article>').join('')}
document.querySelectorAll('select,input').forEach(e=>e.oninput=draw);draw()</script></html>"""
put(AUDIT/'index.html',html.replace('CARDS',json.dumps(cards,ensure_ascii=False)).encode())
print('previews',len(cards))
