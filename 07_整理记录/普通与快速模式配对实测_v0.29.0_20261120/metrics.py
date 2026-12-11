import json,math
from pathlib import Path
import numpy as np, pandas as pd
from study import WINDOWS
R=Path(__file__).resolve().parent
MODES=('normal','fast'); IDX=['video','scene','frame']; out={}; data={}; masks={}
GT=json.loads((R/'visual_checks.json').read_text('utf-8'))
points=[];checked=[];framecheck=[]
for mode in MODES:
 rows=[];m={};summ=[];tags={}
 for video,windows in WINDOWS.items():
  df=pd.read_csv(R/mode/(video+'.csv'),keep_default_na=False,na_values=['nan','NaN'],dtype={'video':str});rows.append(df)
  for scene,first,end,shots in windows:
   z=np.load(R/mode/(scene+'_mask.npz'));assert int(z['first'])==first;m[scene]=(first,np.unpackbits(z['bits'],axis=-1));assert len(m[scene][1])==end-first+1
   part=df[df.scene==scene];assert list(part.frame)==list(range(first,end+1));tags.update({video+'_'+str(i):(scene,i) for i in shots});good=part[part.warm==0]; assert len(good)==len(part)-16
   summ.append({'video':video,'scene':scene,'n':len(good),'fps':1000/good.ms.mean(),'p50':good.ms.median(),'p95':good.ms.quantile(.95),'b2':int(good.b2_try.sum()),'verified':int(good.verified.sum()),'steer_valid':int(good.valid.sum()),'low_steer':int(((good.confidence<.5)&good.valid.eq(1)).sum()),'red':int((good.light=='red').sum()),'direction':good.direction.value_counts().to_dict(),'advice':good.advice.value_counts().to_dict()})
 d=pd.concat(rows,ignore_index=True).set_index(IDX).sort_index();data[mode]=d;masks[mode]=m;good=d[d.warm==0];sg=good.reset_index();j=sg.groupby(['video','scene']).mid_x.diff().abs();objs=good.objects.apply(json.loads);depth_n=objs.map(lambda o:sum(b['depth'] for b in o));
 for tag,(pos,neg) in GT['road_points'].items():
  scene,i=tags[tag];first,arr=m[scene];mask=arr[i-first]
  for target,pts in [(1,pos),(0,neg)]:
   for x,y in pts:points.append(dict(mode=mode,tag=tag,x=x,y=y,truth=target,result=int(mask[y//2,x//2])))
 def iou(a,b):
  l,t=np.maximum(a[:2],b[:2]);r,bt=np.minimum(a[2:],b[2:]);inter=max(0,r-l)*max(0,bt-t);return inter/max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
 for tag,targets in GT['object_checks'].items():
  scene,i=tags[tag];video=tag.rsplit('_',1)[0];oa=json.loads(d.loc[(video,scene,i),'objects'])
  for desc,cls,box in targets:
   eligible=[(iou(np.asarray(box)*2,o['box']),o) for o in oa if o['cls'] in (('car','truck','bus') if cls=='vehicle' else (cls,))];score,o=max(eligible,key=lambda z:z[0]) if eligible else (0,{})
   checked.append(dict(mode=mode,tag=tag,target=desc,hit=int(score>=.4),iou=score,cls=o.get('cls'),source=o.get('source'),distance=o.get('d') if score>=.4 else None))
 for tag,(scene,i) in tags.items():
  video=tag.rsplit('_',1)[0];v=d.loc[(video,scene,i)];framecheck.append([mode,tag,v['label'],round(v.angle,2),v.confidence,v.source,v.verified,v.advice,v.light,','.join(sorted(set(o['cls'] for o in json.loads(v.objects))))]);
 out[mode]=dict(total=len(d),n=len(good),fps=1000/good.ms.mean(),p50=good.ms.median(),p95=good.ms.quantile(.95),b2=int(good.b2_try.sum()),adopt=int(good.b2_use.sum()),verified=int(good.verified.sum()),steer_valid=int(good.valid.sum()),low_steer=int(((good.confidence<.5)&good.valid.eq(1)).sum()),depth_frame=int((depth_n>0).sum()),frames_obj=int(objs.map(bool).sum()),by_scene=summ)
 a=d.xs('exit',level='scene').reset_index().set_index('frame').loc[14654:14690];ix=a[a.valid.eq(1)&a.angle.abs().le(2)].index[0];out[mode]['exit_frame']=int(ix);out[mode]['exit_seconds']=a.t[ix]-a.t[14654];out[mode]['gentle']=d.xs('gentle',level='scene').reset_index().set_index('frame').loc[12485:12519].direction.value_counts().to_dict()
assert data['normal'].index.equals(data['fast'].index);assert (data['normal'].crc==data['fast'].crc).all();assert (data['normal'].t==data['fast'].t).all()
a,b=[data[m][lambda d:d.warm==0] for m in MODES];ok=a.valid.eq(1)&b.valid.eq(1);dd=(a.angle-b.angle).abs(); joints=(a.mid_x.groupby(level=['video','scene']).diff().abs(),b.mid_x.groupby(level=['video','scene']).diff().abs());use=joints[0].notna()&joints[1].notna();out['paired']=dict(both=int(ok.sum()),direction_agree=int((a.direction[ok]==b.direction[ok]).sum()),med_angle=dd[ok].median(),q90_angle=dd[ok].quantile(.9),advice_agree=int((a.advice==b.advice).sum()),mid_pairs=int(use.sum()),jump90=[x[use].quantile(.90) for x in joints],mid_visible=[int(x.mid_x.notna().sum()) for x in (a,b)]);
points=pd.DataFrame(points);checked=pd.DataFrame(checked);points['correct']=(points.truth==points.result);points.to_csv(R/'路面点核对.csv',index=False,encoding='utf-8-sig');checked.to_csv(R/'目标可见性核对.csv',index=False,encoding='utf-8-sig');pd.DataFrame(framecheck,columns='mode tag label angle confidence source verified advice light classes'.split()).to_csv(R/'关键帧.csv',index=False,encoding='utf-8-sig');
print(points.groupby(['mode','truth']).correct.agg(['sum','count']));print(checked.pivot(index=['tag','target'],columns='mode',values=['hit','distance']).to_string());print(pd.DataFrame(framecheck).to_string(index=False,header=False));
for mode in MODES:
 v=out[mode];v['road_probes']={str(t):int(points[(points['mode']==mode)&(points.truth==t)].correct.sum()) for t in [0,1]};v['objects_hit']=int(checked[checked['mode']==mode].hit.sum());print(mode,{k:x for k,x in v.items() if k!='by_scene'});print(pd.DataFrame(v['by_scene'])[['scene','n','fps','b2','verified','red']].round(2).to_string(index=False))
print('paired',out['paired']);(R/'metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda v:v.item()),encoding='utf-8')
