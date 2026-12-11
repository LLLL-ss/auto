"""Compare full frame identity; then score non-warm frames only. Distances are not ground truth."""
import csv,json,statistics
from pathlib import Path
from collections import Counter
from replay import WINDOWS, R

def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def box(o):return tuple(float(o[k]) for k in ('x1','y1','x2','y2'))
def iou(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return i/max(1e-10,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def identity(o):return tuple(o[k] for k in ('frame','track_id','cls','x1','y1','x2','y2'))
def main():
    report={};example={}; examples=[]
    for key,windows in WINDOWS.items():
        expected=[str(i) for a,b in windows for i in range(a,b+1)]; kept={str(i) for a,b in windows for i in range(a+16,b+1)}; ref=None; d={};groups={}
        for mode in ['normal','fast']:
            records={}
            for stage in ['before','after']:
                loc=R/stage/mode/key;frames=rows(loc/'frames.csv'); assert [f['frame'] for f in frames]==expected
                fingerprint=[f['crc32'] for f in frames];assert ref is None or ref==fingerprint;ref=fingerprint
                assert [f['frame'] for f in frames if f['warm']=='0']==[n for n in expected if n in kept]
                info=json.loads((loc/'runtime.json').read_text(encoding='utf8'));assert info['device']=='cuda' and info['version']==({'before':'0.29.0','after':'0.30.0'}[stage]);obs=rows(loc/'objects.csv'); count=Counter(o['frame'] for o in obs);assert all(count[f['frame']]==int(f['objects']) for f in frames)
                records[stage]=([f for f in frames if f['frame'] in kept],[o for o in obs if o['frame'] in kept]);
            (a,old),(b,new)=records.values(); assert list(map(identity,new))==list(map(identity,old));v=[o for o in new if o['distance_valid']=='1'];bad=lambda o:bool(o['distance_ground_m']) and '本帧接地点不可用' in o['distance_note'];
            d[mode]={'frames':len(b),'objects':len(new),'valid':len(v),'badge':sum(bool(o['distance_caveat']) for o in v),'badges':dict(Counter(o['distance_caveat'] for o in v if o['distance_caveat'])),'conflict':sum(o['distance_conflict']=='1' for o in v),'limited':sum(o['distance_limited']=='1' for o in v),'false_missing_old':sum(map(bad,old)),'false_missing_new':sum(map(bad,new)),'advisory_changed':sum(x['advisory']!=y['advisory'] for x,y in zip(a,b)),'direction_changed':sum(x['turn']!=y['turn'] for x,y in zip(a,b)),'road_changed':sum(x['road']!=y['road'] for x,y in zip(a,b)),'radial_changed_001m':sum(x['distance_m']!=y['distance_m'] for x,y in zip(old,new)),'xy_changed_001m':sum(any(x[k]!=y[k] for k in ['distance_forward_m','distance_lateral_m']) for x,y in zip(old,new))};groups[mode]={}
            for o in v:groups[mode].setdefault(o['frame'],[]).append(o)
            if key=='29729_2':example[mode]=next(o for o in v if o['frame']=='4724' and o['cls']=='truck' and float(o['x1'])<500)
        diffs=[]
        for n in kept:
            left,right=groups['normal'].get(n,[]),groups['fast'].get(n,[]); usedL=set();usedR=set()
            pairs=sorted(((iou(box(o),box(k)),i,j) for i,o in enumerate(left) for j,k in enumerate(right) if o['cls']==k['cls']),reverse=True)
            for v,i,j in pairs:
                if v<.7:break
                if i in usedL or j in usedR:continue
                usedL.add(i);usedR.add(j);x,y=left[i],right[j];delta=abs(float(x['distance_m'])-float(y['distance_m']));diffs.append(delta)
                if delta>=10:examples.append((key,int(n),x['cls'],round(v,3),x['distance_m'],y['distance_m'],round(delta,2)))
        d['both_modes']={'pairs':len(diffs),'median_abs_diff_m':round(statistics.median(diffs),3) if diffs else None,'diff_ge10m':sum(x>=10 for x in diffs)};report[key]=d
    (R/'summary.json').write_text(json.dumps({'windows':WINDOWS,'videos':report,'truck_4724':example},ensure_ascii=False,indent=2),encoding='utf-8');
    with (R/'模式相差至少10米.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['video','frame','class','IoU','normal_m','fast_m','abs_diff_m']);w.writerows(sorted(examples))
    for k,d in report.items():print(k,d)
    for m,o in example.items():print(m,{k:o[k] for k in ('distance_m','distance_observation_m','distance_unadjusted_m','distance_caveat','distance_note','distance_lateral_m')})
if __name__=='__main__':main()
