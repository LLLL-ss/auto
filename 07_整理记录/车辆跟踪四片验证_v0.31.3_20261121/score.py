"""Paired end-to-end checks; labels are used only in this scoring process."""
import csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'data'));import evaluate as ev
PREV=R.parent/'远处小车排查_v0.31.2_20261120'
rows=[]

def check(key, group, base, new):
    gt=ev.annotations(key); both={}; data={}; runtime=[]
    for arm,folder in [('old',base),('new',new)]:
        loc=folder/key; obs=defaultdict(list); frames=ev.rows(loc/'frames.csv'); assert len(frames)==(len(ev.rows(base/key/'frames.csv')) if group=='full' else 64)
        rt=json.loads((loc/'runtime.json').read_text()); runtime.append(rt)
        for o in ev.rows(loc/'objects.csv'):
            if o['cls'] in {'car','truck','bus'} and o['detection_source']=='detector':obs[int(o['frame'])].append(o)
        trace=[json.loads(x) for x in (loc/'detector.jsonl').read_text().splitlines()];assert len(trace)==len(frames)
        c=Counter(eligible=0,hits=0,outputs=0,unmatched=0,id_switch=0,id_pairs=0,tiny=0,tiny_hits=0,with_id=0);hits={};timeline={};longest=0;errors={}
        for f in frames[16:]:
            n=int(f['source_frame']);i=int(f['clip_frame']);g=gt.get(n,[]);ds=obs[i];boxes=[[float(o[k]) for k in ('x1','y1','x2','y2')] for o in ds];a={};b=set()
            for overlap,j,k in sorted(((ev.iou(x[1],y),j,k) for j,x in enumerate(g) for k,y in enumerate(boxes)),reverse=True):
                if overlap<.5:break
                if j not in a and k not in b:a[j]=k;b.add(k)
            c.update(eligible=len(g),hits=len(a),outputs=len(ds),unmatched=len(ds)-len(a))
            for j,(tid,box,lo,hi) in enumerate(g):
                found=j in a;detid=ds[a[j]]['track_id'] if found else ''; prev,prior,miss=timeline.get(tid,(-2,'',0));miss=0 if found else (miss+1 if prev==n-1 else 1);longest=max(longest,miss);tiny=box[3]-box[1]<=32
                if prev==n-1 and prior and detid:c['id_pairs']+=1;c['id_switch']+=int(prior!=detid)
                c.update(tiny=int(tiny),tiny_hits=int(tiny and found),with_id=int(bool(detid)))
                timeline[tid]=(n,detid,miss); hits[n,tid]=(found,detid)
                if found and ds[a[j]]['distance_valid']=='1':
                    o=ds[a[j]];assert o['distance_origin']=='camera_ground';v=float(o['distance_m']);errors[n,tid]=max(lo-v,v-hi,0.)
        both[arm]=hits;data[arm]=dict(counts=dict(c),worst_gap=longest,tracks=len(timeline),range_count=len(errors),range_errors=errors,median_ms=round(float(np.median(json.loads((loc/'latency_ms.json').read_text())[16:])),2),shift_frames=json.loads((loc/'shift_counts.json').read_text()) if (loc/'shift_counts.json').is_file() else 0)
        if arm=='old':oldraw=[r['model'] for r in trace];oldframes=frames
        else:assert [r['model'] for r in trace]==oldraw and [f['source_frame'] for f in frames]==[f['source_frame'] for f in oldframes]
    assert all(runtime[0][k]==runtime[1][k] for k in ('K','height','reference_scale','video_sha256','weights_sha256','imgsz','fps','start'))
    a,b=both.values();assert a.keys()==b.keys()
    for n,t in sorted(a):rows.append(dict(group=group,drive=key,source_frame=n,gt_track=t,old=int(a[n,t][0]),new=int(b[n,t][0]),old_id=a[n,t][1],new_id=b[n,t][1]))
    data['gained']=sum(b[x][0] and not a[x][0] for x in a);data['lost']=sum(a[x][0] and not b[x][0] for x in a)
    qa,qb=[data[k].pop('range_errors') for k in ('old','new')];common=sorted(qa.keys()&qb.keys());data['paired_ranges']={k:[q[x] for x in common] for k,q in [('old',qa),('new',qb)]};return data

def main():
    ev.LABELS=PREV/'四段新视频/labels';dev=check('0022','dev',PREV/'fresh/normal',R/'dev/new')
    ev.LABELS=R/'data/labels';fresh={k:check(k,'fresh',R/'fresh/old',R/'fresh/new') for k in ev.KEYS}
    res=dict(dev=dev,fresh=fresh);
    if 'full' in sys.argv:
        res['full']={k:check(k,'full',R/'full/old',R/'full/new') for k in ev.KEYS}
        for k,v in res['full'].items():
            expected=json.loads((R/'full_data'/f'{k}_source.json').read_text())['frames'];assert expected[0]==0 and expected[1]+1==len(ev.rows(R/'full/new'/k/'frames.csv'));print('full',k,v['old']['counts'],v['new']['counts'],v['new']['shift_frames'])
    (R/'metrics.json').write_text(json.dumps(res,indent=2),'utf8');
    with (R/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k,v in [('dev',dev),*fresh.items()]:
        print(k,[(x,v[x]['counts'],v[x]['worst_gap'],v[x]['shift_frames']) for x in ('old','new')],v['gained'],v['lost'])
if __name__=='__main__':main()
