"""Two scales of blind visual confirmation for RGB detections, training maps only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps
from quick_pool import sha, read_csv, pool, rgb_bytes
from quick_review import QC, send_review
from audit_quick_labels import dump, require

PROMPT="""Inspect each numbered crop of simulated street imagery independently. Identify the object
INSIDE the cyan corner marks from actual visible content. Choose a category:
pedestrian (person on foot), vehicle (motor vehicle excluding the camera's own hood),
cyclist, traffic_light, traffic_sign, debris, other, uncertain.
Do not infer objects from context. A lamp post, fence, building, road paint, shadow, tree or
camera hood does not count as a vehicle or pedestrian. Return uncertain if too blurry or small.
Set fit=true only if the intended object is present and the marks tightly bracket its visible extent.
Answer ONLY JSON like {"items":[{"id":1,"category":"other","fit":false,"evidence":"short description"}]}.
Return one entry for each number in the list: """


def parse_votes(raw, count):
    arr=json.loads(raw[raw.index("{"):raw.rindex("}")+1])["items"]
    require(isinstance(arr,list) and len(arr)==count,"crop count")
    arr.sort(key=lambda x:x["id"])
    for i,x in enumerate(arr,1):
        require(type(x["id"])==int and x["id"]==i and type(x["fit"])==bool,"crop response")
        require(x["category"] in ("vehicle","pedestrian","cyclist","traffic_light","traffic_sign",
                "debris","other","uncertain") and isinstance(x["evidence"],str) and x["evidence"].strip(),"category")
    return arr


def detail(img,xyxy,level):
    x,y,r,b=xyxy
    size=round(max(r-x,b-y)*(2.65 if level else 1.68))
    size=max(38 if level else 24,size)
    left,top=(x+r-size)//2,(y+b-size)//2
    tile=img.crop((left,top,left+size,top+size)).resize((352,352),Image.Resampling.BICUBIC)
    scale=352/size
    l,t,h,k=round((x-left)*scale)-3,round((y-top)*scale)-3,round((r-left)*scale)+3,round((b-top)*scale)+3
    pen=ImageDraw.Draw(tile)
    for xx,dx in ((l,1),(h,-1)):
        for yy,dy in ((t,1),(k,-1)):
            pen.line([(xx+dx*9,yy),(xx,yy),(xx,yy+dy*9)],fill="cyan",width=2)
    return ImageOps.mirror(tile) if level else tile


def check_group(batch,level,offline):
    sheet=Image.new("RGB",(1056,376*((len(batch)+2)//3)),(15,15,15))
    pen=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("arial.ttf",18)
    for j,(_,src,digest,box) in enumerate(batch):
        rgb=rgb_bytes(src)
        require(sha(rgb)==digest,"changed image")
        tile=detail(Image.open(BytesIO(rgb)).convert("RGB"),box["xyxy"],level)
        x,y=352*(j%3),376*(j//3)
        sheet.paste(tile,(x,y+24))
        pen.text((x+8,y+1),f"Crop {j+1}",fill="white",font=font)
    ids=[entry[0] for entry in batch]
    prompt=PROMPT+json.dumps(list(range(1,len(ids)+1)))
    buf=BytesIO()
    sheet.save(buf,format="JPEG",quality=95,subsampling=0)
    votes,key=send_review(buf.getvalue(),prompt,ids,QC/"crops",offline,lambda s:parse_votes(s,len(ids)))
    return [(name,level,dict(v,sheet=key)) for name,v in zip(ids,votes,strict=True)]


def crop_reviews(offline=False,workers=3):
    rows=pool()
    records=read_csv(QC/"evidence.csv")
    entries=[]
    for i,(r,src) in enumerate(zip(records,rows,strict=True)):
        require(r["sample_id"]==src["sample_id"] and r["index"]==str(i),"training identity")
        if r["visual_qc"]!="1":
            continue
        for j,box in enumerate(json.loads(r["boxes"]),1):
            entries.append((r["sample_id"]+"/"+str(j),src,r["sha256"],box))
    (QC/"crops").mkdir(exist_ok=True)
    votes={entry[0]:[None,None] for entry in entries}
    with ThreadPoolExecutor(workers) as executor:
        jobs=[]
        for level in range(2):
            seq=sorted(entries,key=lambda entry:sha((str(level)+entry[0]).encode()))
            for i in range(0,len(seq),6):
                jobs.append(executor.submit(check_group,seq[i:i+6],level,offline))
        print("Crops",len(entries),"groups",len(jobs),flush=True)
        for idx,f in enumerate(as_completed(jobs),1):
            for name,level,v in f.result():
                votes[name][level]=v
            if idx%10==0 or idx==len(jobs):
                print("Crop review",idx,flush=True)
    require(all(all(v) for v in votes.values()),"incomplete crop reviews")
    dump(QC/"crop_votes.json",votes)
    return votes


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--offline",action="store_true")
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    crop_reviews(args.offline,args.workers)
