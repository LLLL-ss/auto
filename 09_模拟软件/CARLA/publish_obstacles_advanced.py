"""Filter cached AWS Quick obstacle responses and publish anonymized YOLO pairs."""
from collections import Counter,defaultdict
from itertools import combinations
import json
from build_rural_route_split import (Path,HAZARD,read,write,require,sha,AUDIT,FLAGS,
                                    SPLIT,rects,profile,encode,masked,put)
from review_obstacles_advanced import SRC,OUT as REVIEW,read_rows,NAMES
OUT=AUDIT/'obstacle'
YAML="""train: images/train
val: images/val
names:
  0: rock
  1: debris
  2: object
"""

def overlap(a,b):
    x,y,u,v=a;l,t,r,d=b
    return max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
def iou(a,b):
    i=overlap(a,b)
    return i/(overlap(a,a)+overlap(b,b)-i)
def pixel(box):
    return [v*scale for v,scale in zip(box,(1280,720,1280,720))]
def yolo(obj):
    x,y,u,v=obj['bbox']
    return f"{NAMES[obj['class']]} {(x+u)/2:.8f} {(y+v)/2:.8f} {u-x:.8f} {v-y:.8f}"
def validate(buf,expected):
    lines=buf.decode('ascii').splitlines()
    require(len(lines)==expected,'box count')
    for line in lines:
        c,x,y,w,h=line.split()
        x,y,w,h=map(float,(x,y,w,h))
        require(int(c) in (0,1,2) and 0<w<=1 and 0<h<=1 and x>=w/2-1e-7 and x<=1-w/2+1e-7 and
                y>=h/2-1e-7 and y<=1-h/2+1e-7,line)
def label_bytes(objects):
    lines=[yolo(o) for o in objects]
    buf=('\n'.join(lines)+('\n' if lines else '')).encode('ascii')
    validate(buf,len(lines))
    return buf

def main():
    meta={Path(x['image']).name:x for x in read(HAZARD/'annotation_manifest.csv')}
    reviews=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf8'))
    rows=read_rows()
    require(len(rows)==len(reviews)==822,'input count')
    decisions=[];positives=Counter();candidates=defaultdict(list);inputs={};totals=Counter()
    for i,(row,b) in enumerate(zip(rows,reviews,strict=True)):
        split=row['split'];p=row['path'];info=meta[p.name];route=info['route_group']
        require(split==b['split']==SPLIT[route] and p.name==b['image'] and b['provider']=='aws-quick/advanced' and not b['human_verified'],p.name)
        accepted=b['accepted'];source=row['boxes']
        sid=f'obs_{i:04}'
        rec=dict(sample_id=sid,source=p.name,source_sha256=info['source_sha256'],frame=info['frame'],route=route,split=split,
                 selection=info['selection'],proposed=len(source),accepted=len(accepted),min_iou='',decision='unconfirmed')
        decisions.append(rec);inputs[sid]=(p,accepted)
        group=(split,route)
        if not accepted:
            other=HAZARD/'yolo_terra_big3/labels'/split/(p.stem+'.txt')
            if not source and info['selection']=='uniform_background' and other.is_file() and not other.read_text(encoding='utf8').strip():
                other_img=HAZARD/'yolo_terra_big3/images'/split/p.name
                require(sha(p.read_bytes())==sha(other_img.read_bytes()),p)
                candidates[group].append(rec);rec['decision']='weak_background_reserve'
            continue
        labels=label_bytes(accepted)
        put(AUDIT/'all_accepted_local'/split/(sid+'.txt'),labels)
        totals.update(o['class'] for o in accepted)
        boxes=[pixel(o['bbox']) for o in accepted]
        scores=[iou(box,pixel(source[o['number']-1]['bbox'])) for box,o in zip(boxes,accepted)]
        rec['min_iou']=round(min(scores),5)
        if any(overlap(u,v)>0 for u in boxes for v in rects(profile(p.name))):rec['decision']='masked_osd'
        elif any(min(x,y,1280-u,720-v)<2 or min(u-x,v-y)<6 for x,y,u,v in boxes):rec['decision']='edge_or_tiny'
        elif any(iou(a,b)>.65 for a,b in combinations(boxes,2)):rec['decision']='duplicate_boxes'
        elif min(scores)<.35:rec['decision']='localization_conflict'
        else:
            rec['decision']='positive';positives[group]+=1
    require(totals==Counter(rock=179,debris=88,object=2),'accepted labels')
    for key,items in candidates.items():
        n=min(positives[key],len(items))
        items.sort(key=lambda r:(r['source_sha256'],int(r['frame'])))
        for j in range(n):
            items[(2*j+1)*len(items)//(2*n)]['decision']='weak_background'
    rows=[];counts=Counter()
    for rec in decisions:
        if rec['decision'] not in ('positive','weak_background'):continue
        split=rec['split'];sid=rec['sample_id']
        path,objects=inputs[sid]
        jpg=encode(masked(path.read_bytes(),profile(path.name)),'.jpg')
        txt=label_bytes(objects)
        counts.update((split,o['class']) for o in objects)
        row=dict(sample_id=sid,split=split,route_group=rec['route'],osd=profile(path.name),image=f'images/{split}/{sid}.jpg',
                 label=f'labels/{split}/{sid}.txt',image_sha256=sha(jpg),label_sha256=sha(txt),
                 boxes=len(objects),kind=rec['decision'],provider='sol+advanced' if objects else 'sol+terra_empty',
                 **FLAGS)
        if not objects:row['annotation_status']='ai_weak_background'
        put(OUT/row['image'],jpg);put(OUT/row['label'],txt)
        rows.append(row)
    write(AUDIT/'obstacle_decisions.csv',decisions)
    write(OUT/'annotation_manifest.csv',rows)
    put(OUT/'data.yaml',YAML.encode())
    print('review',totals,'decisions',Counter(x['decision'] for x in decisions))
    print('release',counts,Counter((x['split'],x['kind']) for x in rows))
if __name__=='__main__':main()
