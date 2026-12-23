"""Local-only privacy pass over exported training candidates. No cloud services."""
import os,json
from collections import Counter
from build_rural_route_split import PROJECT,AUDIT,read,sha,put,cv2,require,encode,hide
os.environ['YOLO_AUTOINSTALL']='false'

def regions():
    import torch
    from ultralytics import YOLO
    weights=PROJECT/'01_软件/rural_av_sim/models/yolo/yolo26m.pt'
    model=YOLO(str(weights))
    device=0 if torch.cuda.is_available() else 'cpu'
    tasks=[]
    for k in ('rural_ai','obstacle'):
        for r in read(AUDIT/k/'annotation_manifest.csv'):
            tasks.append((r['image_sha256'],AUDIT/k/r['image']))
    found={}
    for i in range(0,len(tasks),6):
        batch=tasks[i:i+6]
        imgs=[cv2.imread(str(p)) for _,p in batch]
        results=model.predict(source=imgs,imgsz=960,classes=[0,1,2,3,5,7],conf=.15,verbose=False,device=device,
                              half=device==0,save=False)
        for (key,path),pred in zip(batch,results,strict=True):
            require(key==sha(path.read_bytes()),path)
            boxes=[]
            for x,y,u,v,conf,cls in pred.boxes.data.cpu().tolist():
                if min(v-y,u-x)<12:continue
                if cls==0:v=y+(v-y)*.45
                else:y=y+(v-y)*.22
                boxes.append([max(int(x)-4,0),max(int(y)-4,0),min(int(u)+5,1280),min(int(v)+5,720),int(cls)])
            found[key]=boxes
        if i%60==0:print('local privacy',i,len(tasks),flush=True)
    put(AUDIT/'privacy.json',json.dumps(found,indent=1).encode())
    print('frames with detection',sum(bool(x) for x in found.values()),'boxes',sum(map(len,found.values())))

def redact(p,row,found):
    data=p.read_bytes()
    require(sha(data)==row['image_sha256'],p)
    boxes=found[row['image_sha256']]
    if not boxes:return data
    im=cv2.imread(str(p))
    for x,y,u,v,cls in boxes:
        roi=im[y:v,x:u]
        small=cv2.resize(roi,(max(1,(u-x)//22),max(1,(v-y)//22)),interpolation=cv2.INTER_AREA)
        im[y:v,x:u]=cv2.resize(small,(u-x,v-y),interpolation=cv2.INTER_NEAREST)
    return encode(hide(im,18,row['osd']),'.jpg')

if __name__=='__main__':regions()
