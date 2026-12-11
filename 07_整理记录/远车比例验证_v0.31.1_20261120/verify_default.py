"""Audit every default export field, not just the scored vehicles; preserve warning counts."""
from collections import Counter
from compare import R,B,read,index
import json,sys

def run(group):
 old=B if group=='development' else R/group/'old';v=R/group/'default';result={}
 for key in json.loads((v/'external_summary.json').read_text('utf8')):
  left,right=read(old/key/'objects.csv'),read(v/key/'objects.csv');assert len(left)==len(right);diff=Counter();warn=0
  for x,y in zip(left,right):
   assert set(x)==set(y);diff.update(k for k in x if x[k]!=y[k]);warn+=int('属外推' in y['distance_note'])
  assert set(diff)<= {'distance_note'}, (group,key,diff)
  frames=read(old/key/'frames.csv');assert frames==read(v/key/'frames.csv')
  result[key]={'frames':len(frames),'all_object_rows':len(left),'warnings':warn,'changed_fields':dict(diff)}
 assert index(old)==index(v);(v/'default_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8');print(group,result)
if __name__=='__main__':
 for g in (sys.argv[1:] or ['development','holdout','fresh']):run(g)
