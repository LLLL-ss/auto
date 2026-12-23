"""Route-aware rural mask export using only locally cached RGB models and weak labels."""
import bisect,csv,hashlib,json,os
from collections import defaultdict,Counter
from pathlib import Path
import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
DATA=PROJECT/'datasets'
AUDIT=DATA/'training_audit_v2'
RURAL=PROJECT/'02_原始数据/乡村道路标注候选_v0.8.0'
HAZARD=PROJECT/'02_原始数据/路面异物标注候选_v0.24.0'
SRC=RURAL/'advanced_road_v1'
OUT=AUDIT/'rural_ai'
SPLIT={'R1':'train','R3a':'train','R3b':'val','R2':'holdout','R3c':'holdout'}
RECTS=((0,0,1280,96),(1024,80,1280,144),(0,616,544,720))
SIDE=(0,272,240,352)
def profile(name):
    # Of the two recording layouts only one overlays a turn indicator on the left.
    return 'turn' if Path(name).name.startswith('云E29729_') else 'base'
FLAGS=dict(annotation_status='ai_visual_checked',human_verified='false',training_ready='false',use_for_control='false')

def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(data):return hashlib.sha256(data).hexdigest()
def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
def encode(im,fmt):
    ok,b=cv2.imencode(fmt,im,[cv2.IMWRITE_JPEG_QUALITY,96] if fmt=='.jpg' else [cv2.IMWRITE_PNG_COMPRESSION,4])
    require(ok,fmt)
    return b.tobytes()
def rects(layout):return RECTS+(SIDE,) if layout=='turn' else RECTS
def hide(a,value,layout):
    for x,y,u,v in rects(layout):a[y:v,x:u]=value
    return a
def masked(buf,layout):
    a=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    require(a.shape==(720,1280,3),'unexpected camera size')
    return hide(a,18,layout)

def route_table():
    groups=defaultdict(list)
    for x in read(HAZARD/'annotation_manifest.csv'):
        groups[x['source_sha256']].append((int(x['frame']),x['route_group']))
    for a in groups.values():a.sort()
    table={}
    for x in read(RURAL/'annotation_manifest.csv'):
        group=groups[x['source_sha256']]
        n=int(x['frame'])
        j=bisect.bisect_left(group,(n,''))
        around=group[max(0,j-1):j+1]
        f,route=min(around,key=lambda z:abs(z[0]-n))
        if abs(f-n)>100 or (n!=f and len(set(v for k,v in around))>1):route='boundary'
        table[x['image']]=(x,route,f)
    return table

def evidence(rows):
    os.environ['USE_TF']=os.environ['USE_FLAX']='0'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    base=PROJECT/'01_软件/rural_av_sim/models'
    dirs=[base/f'segformer-b{k}-finetuned-cityscapes-1024-1024' for k in (2,0)]
    models=[SegformerForSemanticSegmentation.from_pretrained(str(p),local_files_only=True).eval().to(device=device,dtype=dtype) for p in dirs]
    require(all(m.config.id2label[0]=='road' for m in models),'class 0')
    mean,std=[torch.tensor(a,device=device,dtype=dtype)[None,:,None,None] for a in ((.485,.456,.406),(.229,.224,.225))]
    with torch.inference_mode():
        for j in range(0,len(rows),6):
            chunk=rows[j:j+6]
            imgs=[masked((SRC/a['image']).read_bytes(),profile(a['image'])) for a,b in chunk]
            x=torch.from_numpy(np.stack(imgs)).to(device=device,dtype=dtype).permute(0,3,1,2)
            x=(x[:,[2,1,0]]/255-mean)/std
            probs=[]
            for idx,(m,size) in enumerate(zip(models,[(448,800),(384,672)])):
                z=F.interpolate(x,size=size,mode='bilinear',align_corners=False)
                pred=m(pixel_values=z.flip(-1) if idx else z).logits
                if idx:pred=pred.flip(-1)
                p=pred.float().softmax(1)[:,0]
                probs.append((255*p).round().byte().cpu().numpy())
            for i,(a,b) in enumerate(chunk):
                dest=AUDIT/'local_evidence_osd3'/(b['image_sha256']+'.npz')
                dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,b2=probs[0][i],b0=probs[1][i])
            print('RGB',j+len(chunk),len(rows),device,flush=True)

def main():
    cv2.setNumThreads(1)
    table=route_table()
    records=[];jobs=[]
    for i,a in enumerate(read(SRC/'annotation_manifest.csv')):
        x,route,f=table[a['image']]
        require(a['source_video']==x['source_video'] and a['frame']==x['frame'],a)
        split=SPLIT.get(route,'boundary')
        rec=dict(source=a['image'],source_sha256=x['source_sha256'],frame=x['frame'],nearest_frame=f,route=route,
                 split=split,decision=split,sample_id=f'rural_{i:04}',quality='',road_ratio='',ignore_ratio='',agreement='')
        records.append(rec)
        if split not in ('train','val'):continue
        b=json.loads((SRC/a['label']).read_text(encoding='utf8'))
        require(b['provider']=='aws-quick/advanced' and b['image_sha256']==sha((SRC/a['image']).read_bytes()) and
                b['mask_sha256']==sha((SRC/a['mask']).read_bytes()),a)
        rec['quality']=b['scene_quality']
        if b['scene_quality']=='invalid':
            rec['decision']='invalid';continue
        jobs.append((a,b,rec))
    require(len(records)==len(table)==156,'rural rows')
    def cache(b):return AUDIT/'local_evidence_osd3'/(b['image_sha256']+'.npz')
    missing=[(a,b) for a,b,rec in jobs if not cache(b).exists()]
    if missing:evidence(missing)
    rows=[]
    for a,b,rec in jobs:
        layout=profile(a['image'])
        im=masked((SRC/a['image']).read_bytes(),layout)
        orig=cv2.imdecode(np.frombuffer((SRC/a['mask']).read_bytes(),np.uint8),0)
        with np.load(cache(b)) as data:
            p,q=[cv2.resize(data[key],(1280,720)) for key in ('b2','b0')]
        valid=hide(np.ones(orig.shape,bool),False,layout)
        core=cv2.erode(orig,np.ones((11,11),np.uint8))==1
        away=cv2.dilate(orig,np.ones((23,23),np.uint8))==0
        lab=np.full_like(orig,255)
        lab[core & (p>=204) & (q>=179) & valid]=1
        lab[away & (p<=25) & (q<=38) & valid]=0
        ratio=(lab==1).mean()
        agreement=(lab==1).sum()/max(1,(core & valid).sum())
        rec.update(road_ratio=round(ratio,5),ignore_ratio=round((lab==255).mean(),5),agreement=round(agreement,5))
        if ratio<.02 or (lab==0).mean()<.12 or agreement<.30:
            rec['decision']='weak_agreement';continue
        sid=rec['sample_id'];split=rec['split']
        jp=encode(im,'.jpg');png=encode(lab,'.png')
        row=dict(sample_id=sid,split=split,domain='real_rural',route_group=rec['route'],osd=layout,
                 image=f'{split}/images/{sid}.jpg',mask=f'{split}/masks/{sid}.png',
                 image_sha256=sha(jp),mask_sha256=sha(png),provider=b['provider'],**FLAGS)
        put(OUT/row['image'],jp);put(OUT/row['mask'],png)
        rows.append(row);rec['decision']='keep'
    write(OUT/'annotation_manifest.csv',rows)
    write(AUDIT/'rural_decisions.csv',records)
    print(Counter(r['decision'] for r in records),Counter(r['route_group'] for r in rows))

if __name__=='__main__':main()
