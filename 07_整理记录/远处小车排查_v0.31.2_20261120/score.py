"""Stagewise evidence and paired evaluation; truth never read during inference."""
from pathlib import Path
import sys,json,csv,statistics,collections
from itertools import groupby
import numpy as np
R=Path(__file__).resolve().parent;O=R.parent/'远车比例验证_v0.31.1_20261120';sys.path.insert(0,str(R/'四段新视频'));import evaluate as ev
VEH={'car','truck','bus'};stages=['model','screened','distinct','association','tracked','emitted','pipeline'];dump=lambda p,x:p.write_text(json.dumps(x,indent=2,ensure_ascii=False),'utf8')
def csvout(p,rows):
 if not rows: return
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def records(root,k):
 tr=[json.loads(s) for s in (root/k/'detector.jsonl').read_text('utf8').splitlines()];assert [row['frame'] for row in tr]==list(range(64)); obs=collections.defaultdict(list)
 for x in ev.rows(root/k/'objects.csv'):
  if x['cls'] in VEH and x['detection_source']=='detector':obs[int(x['frame'])].append(dict(box=[float(x[s]) for s in ['x1','y1','x2','y2']],cls=x['cls'],track_id=x['track_id'],score=float(x['score'])))
 for row in tr:row['pipeline']=obs[row['frame']]
 return tr

def cars(items): return [x for x in items if x['cls'] in VEH and x.get('source','detector')=='detector']
def matched(gt,ds):
 a={};b=set()
 for ov,i,j in sorted(((ev.iou(g[1],x['box']),i,j) for i,g in enumerate(gt) for j,x in enumerate(ds)),reverse=True):
  if ov<.5:break
  if i in a or j in b:continue
  a[i]=j;b.add(j)
 return a

def case():
 ev.LABELS=O/'fresh_data/labels';gt=ev.annotations('0059');stats={};rows=[]
 for arm in ['normal','detail']:
  p=R/'case'/arm
  if not (p/'0059/latency_ms.json').exists():continue
  tr=records(p,'0059');results=collections.defaultdict(list)
  for n in range(50,82):
   g=gt[n];i=next(i for i,x in enumerate(g) if x[0]==12);row={'arm':arm,'source_frame':n};st=tr[n-24]
   for name in stages:
    ds=cars(st[name]);idx=matched(g,ds);j=idx.get(i);ov,best=max([(ev.iou(g[i][1],x['box']),pos) for pos,x in enumerate(ds)],default=(0.,None));row[name+'_best_iou']=round(ov,4);row[name+'_matched']=int(j is not None);results[name].append(int(j is not None))
    if name=='model':row['best_raw_score']=None if best is None or not ov else ds[best]['score']
    if name=='pipeline':row['detector_track_id']=ds[j]['track_id'] if j is not None else None
   pool=st['association']; vids=[p for p,x in enumerate(pool) if x['cls'] in VEH]; val=matched(g,[pool[p] for p in vids]).get(i);inp=vids[val] if val is not None else None
   row['matched_raw_score']=st['distinct'][inp]['score'] if inp is not None else None
   row['association_score']=pool[inp]['association_score'] if inp is not None else None
   row['returned_for_input']=any(x['input_index']==inp for x in st['tracked']) if inp is not None else None
   any_ov,any_cls=max([(ev.iou(g[i][1],x['box']),x['cls']) for x in st['model']],default=(0.,''));row['any_class_best_iou']=round(any_ov,4);row['any_class_best']=any_cls;rows.append(row)
  loss=results['pipeline'];stats[arm]={'stage_matches':{s:sum(n) for s,n in results.items()},'longest_miss':max([sum(1 for _ in seg) for val,seg in groupby(loss) if not val] or [0]),'matched_wrongclass_only':int(sum(o['any_class_best_iou']>=.5 and not o['model_matched'] for o in rows if o['arm']==arm))}
 print(stats);dump(R/'case.json',stats);csvout(R/'case_frames.csv',rows)

def fresh():
 ev.LABELS=R/'四段新视频/labels';old=R/'fresh/old';normal=R/'fresh/normal';detail=R/'fresh/detail';keys=ev.KEYS;rows=[];results={};pack={};gt_size={};default_same=True
 for arm,fold in [('normal',normal),('detail',detail)]:
  arm_df={};summary={};lookup=collections.defaultdict(list)
  for k in keys:
   gt=ev.annotations(k);tr=records(fold,k);frm=ev.rows(fold/k/'frames.csv');T=[];counts=collections.Counter();sz=collections.Counter();lat=json.loads((fold/k/'latency_ms.json').read_text('utf8'))[16:];assert len(lat)==48
   if arm=='normal':
    for f in ['frames.csv','objects.csv']:
     assert (old/k/f).read_bytes()==(normal/k/f).read_bytes(),f'{k}/{f} not identical'
   for frame in frm[16:]:
    n=int(frame['source_frame']);g=gt.get(n,[]);st=tr[int(frame['clip_frame'])];ds=cars(st['pipeline']);ix=matched(g,ds);counts.update(eligible=len(g),matched=len(ix),output=len(ds),unmatched_output=len(ds)-len(ix));
    for name in stages:
     mm=matched(g,cars(st[name]));counts['match_'+name]+=len(mm)
    for i,(tid,box,lo,hi) in enumerate(g):
     key=(k,n,tid);h=box[3]-box[1];gt_size[key]=h;arm_df[key]=i in ix;lookup[(k,tid)].append((n,i in ix));sz['tiny' if h<=32 else 'other']+=1;sz['matched_tiny' if h<=32 else 'matched_other']+=int(i in ix)
   ext=json.loads((fold/'external_summary.json').read_text('utf8'))[k];assert (counts['eligible'],counts['matched'])==(ext['ref_instances'],ext['matched']);summary[k]=dict(counts=counts,sizes=sz,latency_median_ms=round(statistics.median(lat),2),latency_p90_ms=round(float(np.percentile(lat,90)),2),ranges=ext['with_range']);
  for k in keys:
   worst=(0,None,None,None)
   for (seq,tid),items in lookup.items():
    if seq!=k:continue
    length=0;previous=-2
    for n,found in items:
     length=0 if found else length+1 if n==previous+1 else 1;previous=n
     if length>worst[0]:worst=(length,tid,n-length+1,n)
   summary[k]['longest_miss']={'length':worst[0],'track':worst[1],'from':worst[2],'to':worst[3]}
  pack[arm]=arm_df;results[arm]=summary
 assert pack['normal'].keys()==pack['detail'].keys();
 for k,n,t in sorted(pack['normal']):
  key=(k,n,t);rows.append(dict(key=k,source_frame=n,gt_track=t,height_px=round(gt_size[key],2),tiny=int(gt_size[key]<=32),normal=int(pack['normal'][key]),detail=int(pack['detail'][key])))
 for arm,fold in [('normal',normal),('detail',detail)]:
  d=results[arm];cnt=sum((collections.Counter(s['counts']) for s in d.values()),collections.Counter());sz=sum((collections.Counter(s['sizes']) for s in d.values()),collections.Counter());l=[x for k in keys for x in json.loads((fold/k/'latency_ms.json').read_text('utf8'))[16:]];d['total']={'counts':cnt,'sizes':sz,'median_pipeline_ms':round(statistics.median(l),2),'p90_pipeline_ms':round(float(np.percentile(l,90)),2)}
 def distances(fold):return {(x['key'],x['source_frame'],x['gt_track']):float(x['outside_error_m']) for x in ev.rows(fold/'footprint_matches.csv')}
 qa,qb=distances(normal),distances(detail);both=sorted(qa.keys()&qb.keys());results['range']={'old':len(qa),'new':len(qb),'common':len(both),'median':[float(np.median([q[t] for t in both])) for q in (qa,qb)],'p90':[float(np.percentile([q[t] for t in both],90)) for q in (qa,qb)]};results['paired']={'gained':sum(x['detail']>x['normal'] for x in rows),'lost':sum(x['normal']>x['detail'] for x in rows),'same':sum(x['normal']==x['detail'] for x in rows),'tracks':len({(x['key'],x['gt_track']) for x in rows})};print(json.dumps({a:results[a]['total'] for a in ('normal','detail')}));print(results['range'],results['paired']);dump(R/'fresh.json',results);csvout(R/'fresh_pairs.csv',rows)
if __name__=='__main__':
 if 'case' in sys.argv:case()
 if 'fresh' in sys.argv:fresh()

