"""Count missing vehicle detections separately from bad ranges in the four new sequences."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
from compare import R,read
sys.path.insert(0,str(R/'fresh_data'));from evaluate import annotations,KEYS,iou
result={}
for k in KEYS:
 gt=annotations(k);loc=R/'fresh/default'/k; frames=read(loc/'frames.csv')[16:];objects=read(loc/'objects.csv');counts=Counter();missing=defaultdict(list)
 for f in frames:
  n=int(f['source_frame']);G=gt.get(n,[]);ds=[o for o in objects if o['frame']==f['clip_frame'] and o['cls'] in ('car','truck','bus') and o['detection_source']=='detector'];bs=[[float(o[c]) for c in ('x1','y1','x2','y2')] for o in ds];used=set();used_box=set()
  for ov,i,j in sorted(((iou(g[1],b),i,j) for i,g in enumerate(G) for j,b in enumerate(bs)),reverse=True):
   if ov<.5:break
   if i in used or j in used_box:continue
   used.add(i);used_box.add(j)
  counts['eligible']+=len(G);counts['match']+=len(used)
  for i,(track,box,nearest,furthest) in enumerate(G):
   if i in used:continue
   counts['miss']+=1;counts['miss_far' if nearest>45 else 'miss_near']+=1;missing[track].append({'frame':n,'nearest':round(nearest,2),'height_px':round(box[3]-box[1],1),'best_vehicle_iou':round(max([iou(box,b) for b in bs] or [0]),3)})
 check=json.loads((loc.parent/'external_summary.json').read_text('utf8'))[k];assert counts['eligible']==check['ref_instances'] and counts['match']==check['matched'];result[k]={'counts':dict(counts),'unmatched_by_label':dict(missing)};print(k,dict(counts),{t:len(v) for t,v in missing.items()})
(R/'fresh/漏配核查.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
