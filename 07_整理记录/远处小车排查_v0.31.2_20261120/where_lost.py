"""For each unpaired eligible label, follow the winning raw candidate into the tracker."""
from score import *
ev.LABELS=R/'四段新视频/labels';rows=[]
for arm in ['normal','detail']:
 for k in ev.KEYS:
  root=R/'fresh'/arm;tr=records(root,k);gt=ev.annotations(k)
  for fr in ev.rows(root/k/'frames.csv')[16:]:
   n=int(fr['source_frame']);st=tr[int(fr['clip_frame'])];g=gt.get(n,[]);vs=[j for j,x in enumerate(st['association']) if x['cls'] in VEH];am=matched(g,[st['association'][p] for p in vs]);fm=matched(g,cars(st['pipeline']));
   for i,(tid,box,lo,hi) in enumerate(g):
    if i in fm:continue
    j=vs[am[i]] if i in am else None;linked=[t for t in st['tracked'] if t['input_index']==j] if j is not None else [];ov=max([ev.iou(t['box'],box) for t in linked] or [0]);group='no matching association box' if j is None else 'matching input, no track returned' if not linked else 'track geometry below 0.5' if ov<.5 else 'later assignment/classification';rows.append(dict(arm=arm,key=k,source_frame=n,gt_track=tid,cause=group,input_score=None if j is None else st['distinct'][j]['score'],association_score=None if j is None else st['association'][j]['association_score'],returned_iou=round(ov,5)))
csvout(R/'新片漏配定位.csv',rows)
for arm in ['normal','detail']:
 print(arm,collections.Counter(x['cause'] for x in rows if x['arm']==arm));print([(x['source_frame'],x['gt_track'],round(x['input_score'] or 0,2),round(x['association_score'] or 0,2)) for x in rows if x['arm']==arm])
