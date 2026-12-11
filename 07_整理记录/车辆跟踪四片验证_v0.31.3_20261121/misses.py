"""For the default-equivalent 0032 frames, find the reference target's best matching input.
Diagnostic maximum is descriptive, not an alternative to one-to-one final scoring.
"""
from pathlib import Path
import json,csv,sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'data'));import evaluate as ev

def run():
    pairs=ev.rows(R/'paired.csv');out=[]
    for k in ev.KEYS:
        gt=ev.annotations(k);trace=[json.loads(x) for x in (R/'full/new'/k/'detector.jsonl').read_text().splitlines()]
        for row in pairs:
            if row['group']!='full' or row['drive']!=k or row['new']!='0':continue
            n=int(row['source_frame']);tid=int(row['gt_track']);box=next(x[1] for x in gt[n] if x[0]==tid);st=trace[n];items=[o for o in st['association'] if o['cls'] in ('car','bus','truck')];best=max(items,key=lambda o:ev.iou(o['box'],box),default=None);over=ev.iou(best['box'],box) if best else 0.;out.append(dict(sequence=k,frame=n,track=tid,height_px=round(box[3]-box[1],2),best_assoc_iou=round(over,3),status=best['tracker_status'] if over>=.5 else 'no_matching_vehicle_input',shift_px=st['background_shift_px']))
    with (R/'全程漏配.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(out)
if __name__=='__main__':run()
