"""Check the release configuration (no experimental override) vs the restored preceding version."""
import csv,json,sys
from collections import Counter
from pathlib import Path
from itertools import zip_longest
from score import R,RUNS,ev
out={}
for k in ev.KEYS:
 a,b=(RUNS/arm/k for arm in ('old','default'));rt=[json.loads((f/'runtime.json').read_text('utf8')) for f in (a,b)];assert rt[1]['observed_vehicle_width']==False and rt[0]['video_sha256']==rt[1]['video_sha256'];s={}
 for fn in ('frames.csv','objects.csv'):
  left,right=ev.rows(a/fn),ev.rows(b/fn);assert len(left)==len(right);diff=Counter();
  for x,y in zip(left,right):
   assert set(y)==set(x)|({'detector_width_used'} if fn=='objects.csv' else set())
   if fn=='objects.csv': assert y['detector_width_used']=='0'
   diff.update(i for i in x if x[i]!=y[i]);
  s[fn]={'rows':len(left),'differences_by_old_column':dict(diff)}
 def records(p):
  with p.open(encoding='utf8') as f:
   for line in f:yield json.loads(line)
 count=0
 for x,y in zip_longest(records(a/'detector.jsonl'),records(b/'detector.jsonl')):
  for o in y['emitted']:assert o.pop('detector_width_used') is False
  assert x==y;count+=1
 s['identical_trace_frames_excluding_new_field']=count;out[k]=s
print(json.dumps(out,indent=2)); (R/'default-check.json').write_text(json.dumps(out,indent=2),'utf8')
