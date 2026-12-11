"""Paired errors against the interval spanned by the annotated footprint, not point error."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,sys,numpy as np
R=Path(__file__).resolve().parent
B=R.parent/'四序列验证_v0.31.0_20261120/KITTI/geometry'
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(path):
 rows=read(path/'footprint_matches.csv'); d={(r['key'],int(r['source_frame']),int(r['gt_track'])):r for r in rows};assert len(d)==len(rows);return d
def agg(rows):
 if not rows:return {'n':0}
 res={'n':len(rows),'tracks':len({(r['key'],r['gt_track']) for r in rows})}
 for arm in ['old','new']:
  e=[r[arm+'_error'] for r in rows];res[arm]={'median':round(float(np.median(e)),3),'p90':round(float(np.percentile(e,90)),3),'within':sum(v==0 for v in e),'too_close':sum(r[arm+'_m']<r['nearest'] for r in rows)}
 d=[r['delta'] for r in rows];res.update(better=sum(x<0 for x in d),worse=sum(x>0 for x in d),better_1m=sum(x< -1 for x in d),worse_1m=sum(x>1 for x in d),worst=max(rows,key=lambda r:r['delta']),best=min(rows,key=lambda r:r['delta']));return res

def score(group):
 old=B if group=='development' else R/group/'old';new=R/group/'new';a,b=index(old),index(new);common=sorted(a.keys() & b.keys());rows=[]
 for key in common:
  x,y=a[key],b[key];assert (x['nearest'],x['furthest'])==(y['nearest'],y['furthest']);rows.append(dict(key=key[0],frame=key[1],gt_track=key[2],nearest=float(x['nearest']),furthest=float(x['furthest']),old_m=float(x['estimate']),new_m=float(y['estimate']),old_error=float(x['outside_error_m']),new_error=float(y['outside_error_m']),delta=round(float(y['outside_error_m'])-float(x['outside_error_m']),3),old_source=x['source'],new_source=y['source']))
 coverage={};controls={};agreement={};fields=['ref_instances','matched','with_range']
 for mode,path in [('old',old),('new',new)]:
  ext=json.loads((path/'external_summary.json').read_text('utf8'));coverage[mode]={f:sum(obj[f] for obj in ext.values()) for f in fields}
 for k in ext:
  p,q=[json.loads((v/k/'runtime.json').read_text('utf8')) for v in (old,new)];assert p['K']==q['K'] and p.get('range_height_m',p.get('height'))==q['height'] and p['reference_scale']==q['reference_scale']==1.;assert p['frames']==q['frames'] and p['fps']==q['fps']
  if 'horizon' in p:assert p['horizon']==q['horizon'] and p['auto_horizon']==q['auto_horizon'] and p['dynamic_horizon']==q['dynamic_horizon']
  x,y=[read(v/k/'frames.csv') for v in (old,new)];controls[k]={f:sum(i[f]!=j[f] for i,j in zip(x,y)) for f in x[0]}
  x,y=[read(v/k/'objects.csv') for v in (old,new)];fs=['frame','track_id','cls','x1','y1','x2','y2','detection_source','score']; agreement[k]=len(x)==len(y) and all(all(i[f]==j[f] for f in fs) for i,j in zip(x,y))
 result={'coverage':coverage,'lost':sorted(a.keys()-b.keys()),'gained':sorted(b.keys()-a.keys()),'all':agg(rows),'near':agg([r for r in rows if r['nearest']<=45]),'far':agg([r for r in rows if r['nearest']>45]),'sequences':{k:agg([r for r in rows if r['key']==k]) for k in ext},'frame_field_changes':controls,'same_detection_rows':agreement}
 if group=='development':result['example']=next(r for r in rows if (r['key'],r['frame'],r['gt_track'])==('0056',67,3))
 with (R/group/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (R/group/'paired.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8');print(group,coverage,'lost/gained',len(result['lost']),len(result['gained']));
 for part in ['all','near','far']:
  s=result[part];print(part, {k:v for k,v in s.items() if k not in ['best','worst']})
 if 'example' in result:print(result['example'])
 return result
if __name__=='__main__':
 for g in (sys.argv[1:] or ['development','holdout','fresh']): score(g)
