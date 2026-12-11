"""Per-miss diagnostics. A nearest candidate is evidence, not a causal assignment."""
from score import R,RUNS,ev,writecsv
import csv,json
from collections import Counter

def main():
 rows=[]
 for k in ev.KEYS:
  gt=ev.annotations(k);d=RUNS/'new'/k; tr=[json.loads(x) for x in (d/'detector.jsonl').read_text('utf8').splitlines()]
  for o in ev.rows(R/'paired.csv'):
   if o['drive']!=k or o['new_hit']=='1':continue
   n,t=map(int,(o['frame'],o['gt_id'])); box=next(b for tid,b,*_ in gt[n] if tid==t); frame=tr[n]; vehicle=lambda o:o['cls'] in {'car','truck','bus'}; c=sorted(((ev.iou(box,v['box']),i) for i,v in enumerate(frame['association']) if vehicle(v)),reverse=True); val,i=c[0] if c else (0,None);raw=max((ev.iou(box,v['box']) for v in frame['model'] if vehicle(v)),default=0);cause='no_aligned_model_box' if raw<.5 else 'no_aligned_input' if val<.5 else frame['association'][i]['tracker_status'];rows.append(dict(drive=k,frame=n,gt_track=t,gt_height=round(box[3]-box[1],2),best_model_iou=round(raw,4),best_input_iou=round(val,4),stage=cause))
 writecsv(R/'剩余漏配.csv',rows,rows[0].keys());print(Counter(x['stage'] for x in rows))
if __name__=='__main__':main()
