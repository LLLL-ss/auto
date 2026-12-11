"""Frozen paired RGB pipeline outputs vs independent KITTI tracklets. Never loaded by runtime."""
import csv,json,os,sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent; sys.path.insert(0,str(R/'data')); import evaluate as ev
RUNS=Path(os.environ.get('REPLAY_OUTPUT_ROOT',R/'runs'))
PREV=R.parent/'车辆跟踪四片验证_v0.31.3_20261121'

def match(gt, objects, limit):
    pairs = sorted(((ev.iou(g[1], o[0]), j, k) for j,g in enumerate(gt) for k,o in enumerate(objects)), reverse=True)
    by_truth={}; used=set()
    for val,j,k in pairs:
        if val < limit:break
        if j not in by_truth and k not in used:by_truth[j]=(k,val);used.add(k)
    return by_truth

def readarm(folder):
    rt=json.loads((folder/'runtime.json').read_text('utf8'));frames=ev.rows(folder/'frames.csv');obs=defaultdict(list)
    for o in ev.rows(folder/'objects.csv'):
        if o['cls'] in {'car','bus','truck'} and o['detection_source']=='detector':
            obs[int(o['frame'])].append(([float(o[k]) for k in ('x1','y1','x2','y2')],o))
    trace=[json.loads(x) for x in (folder/'detector.jsonl').read_text('utf8').splitlines()];assert len(trace)==len(frames)==len(json.loads((folder/'latency_ms.json').read_text('utf8')))
    return rt,frames,obs,trace

def writecsv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def score(key,development=False):
    base=RUNS/'development' if development else RUNS;data=R/'data' if not development else PREV/'full_data';ev.LABELS=(PREV/'data' if development else data)/'labels';truth=ev.annotations(key)
    bundle=[readarm(base/a/key) for a in ('old','new')]; (rt,frames,_,_), (rt2,ff,_,_)=bundle
    assert not rt['background_shift'] and not rt2['background_shift'] and rt2['observed_vehicle_width']
    assert (rt['version'],rt2['version'])==('0.31.3','0.31.4') and all(rt[k]==rt2[k] for k in ('K','fps','start','imgsz','height','reference_scale','weights_sha256','video_sha256'))
    source=json.loads((data/f'{key}_source.json').read_text('utf8'));N=source['frames'][1]+1;assert N==len(frames)==len(ff) and rt['start']==0
    hist=[{},{}];counts=[Counter(),Counter()];paired=[];changes=[]; switches=[{},{}]; frame_changes=Counter(); truth_ids=set(); changed_ids=set()
    for i in range(N):
        assert i==int(frames[i]['clip_frame'])==int(ff[i]['source_frame']); assert bundle[0][-1][i]['model']==bundle[1][-1][i]['model']
        os=[e[2][i] for e in bundle];gt=truth.get(i,[]);maps=[match(gt,ds,.5) for ds in os]
        for j,(box,o) in enumerate(os[1]):
            if o['detector_width_used']!='1':continue
            matchj=next((jgt for jgt,(idx,_) in maps[1].items() if idx==j),None); orig=next((b for b,v in os[0] if v['track_id']==o['track_id']),None);changed_ids.add(o['track_id']); changes.append(dict(drive=key,frame=i,scored=int(i>=16),id=o['track_id'],gt_id=gt[matchj][0] if matchj is not None else '',best_gt_iou=round(max((ev.iou(g[1],box) for g in gt),default=0),4),old_box=orig,new_box=box))
        if i<16:continue
        for k in ['road','corridor','turn_valid','advice','objects','valid_ranges']:
            frame_changes[k]+=int(frames[i][k]!=ff[i][k]);
        for arm,(ds,M) in enumerate(zip(os,maps)):
            c=counts[arm]; hist_a=hist[arm]; c.update(gt=len(gt),hit50=len(M),hit75=len(match(gt,ds,.75)),unmatched=len(ds)-len(M),outputs=len(ds));
            for j,(tid,box,*_) in enumerate(gt):
                id_=ds[M[j][0]][1]['track_id'] if j in M else ''; old=hist_a.get(tid)
                if old and old[0]==i-1 and old[1] and id_:switches[arm][i,tid]=(old[1]!=id_)
                hist_a[tid]=(i,id_); truth_ids.add(tid)
        for j,(tid,box,lo,hi) in enumerate(gt):
            out=dict(drive=key,frame=i,gt_id=tid,small=int(box[3]-box[1]<=32))
            for arm,title in enumerate(('old','new')):
                k,v=maps[arm].get(j,(-1,0.)); o=os[arm][k][1] if k>=0 else {};m=float(o['distance_m']) if o.get('distance_valid')=='1' else None
                out.update({title+'_hit':int(k>=0),title+'_iou':round(v,6),title+'_id':o.get('track_id',''),title+'_range_error':round(max(lo-m,m-hi,0.),4) if m is not None else ''})
            paired.append(out)
    common=switches[0].keys() & switches[1].keys(); err=lambda arm:[x[arm+'_range_error'] for x in paired if x['old_range_error']!='' and x['new_range_error']!=''];
    result=dict(frames=N,scored_frames=N-16,tracks=len(truth_ids),old=dict(counts[0]),new=dict(counts[1]),gained=sum(x['new_hit']>x['old_hit'] for x in paired),lost=sum(x['old_hit']>x['new_hit'] for x in paired),changed_all=len(changes),changed_scored=sum(x['scored'] for x in changes),changed_matched=sum(x['scored'] and x['gt_id']!='' for x in changes),changed_tracks=len(changed_ids),common_id_pairs=len(common),switches=[sum(v[k] for k in common) for v in switches],scored_frame_differences=dict(frame_changes))
    for arm in ('old','new'):
        ious=[x[arm+'_iou'] for x in paired if x['old_hit'] and x['new_hit']];errors=err(arm);result[arm].update(common_iou_median=round(float(np.median(ious)),5) if ious else None,common_range_median=round(float(np.median(errors)),4) if errors else None,common_range_count=len(errors),small_hits=sum(x['small'] and x[arm+'_hit'] for x in paired),small_gt=sum(x['small'] for x in paired))
    return result,paired,changes

if __name__=='__main__':
    results={}; P=[]; C=[]
    for k in [*ev.KEYS,'0029']:
        z,p,c=score(k,k=='0029');results[k]=z; P+=p; C+=c;print(k,json.dumps(z))
    (R/'metrics.json').write_text(json.dumps(results,indent=2),'utf8');writecsv(R/'paired.csv',P,P[0].keys());writecsv(R/'corrections.csv',C,['drive','frame','scored','id','gt_id','best_gt_iou','old_box','new_box'])
