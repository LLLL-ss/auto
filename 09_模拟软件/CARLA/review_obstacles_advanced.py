"""AWS Quick advanced review of training/validation obstacle boxes only.

The sealed obstacle test split is never read. The provider may accept or reject
existing model boxes and tighten their coordinates, but it may not add boxes that
were not proposed. Results remain AI-reviewed, never human truth.
"""
from __future__ import annotations
import argparse
import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from quick_review import send_review
from annotate_with_aws_quick_advanced import MODEL

PROJECT = Path(__file__).resolve().parents[2]
SRC = PROJECT / "02_原始数据/路面异物标注候选_v0.24.0/yolo_sol_big"
OUT = PROJECT / "02_原始数据/路面异物标注候选_v0.24.0/advanced_obstacle_review_v1"
CLASSES = {0:"rock",1:"debris",2:"object"}
NAMES = {v:k for k,v in CLASSES.items()}
PROMPT = """Review proposed road-obstacle boxes in four separate real dashcam frames.
Only inspect the cyan numbered boxes already drawn. Do not search for or add any
unlisted object. Accept a box only when the visible object is clearly on the
paved driving surface or intrudes into the vehicle lane and is at least roughly
brick/football size. Reject roadside rocks, shadows, puddles, road paint, guardrail
posts, distant unresolvable specks and objects hidden by OSD/windshield. Use the
three classes rock for a single rock or slab, debris for a connected gravel/mud/
soil pile intruding into the road, and object for another physical obstruction.
If accepted, return a tight normalized box for the visible object and the class.
When uncertain reject. Return one item per tile and ONLY JSON.
Schema {"items":[{"id":1,"accepted":[{"number":1,"class":"rock","bbox":[x1,y1,x2,y2]}],
"reason":"short visible evidence"}]}. Coordinates are normalized to the tile
from 0 to 1. Never output a number not listed for that tile."""


def parse(raw,count,details):
    obj=json.loads(raw[raw.find("{"):raw.rfind("}")+1])
    items=obj.get("items")
    if not isinstance(items,list) or len(items)!=count:
        raise ValueError("incomplete items")
    items.sort(key=lambda x:x.get("id",0))
    if [x.get("id") for x in items] != list(range(1,count+1)):
        raise ValueError("bad tile IDs")
    for tile,item in enumerate(items,1):
        if not isinstance(item.get("accepted"),list) or not isinstance(item.get("reason"),str) or not item["reason"].strip():
            raise ValueError("bad item")
        allowed=set(details[tile-1])
        nums=[]
        for o in item["accepted"]:
            if not isinstance(o,dict) or type(o.get("number")) is not int or o["number"] not in allowed:
                raise ValueError("unknown box number")
            if o["number"] in nums or o.get("class") not in NAMES:
                raise ValueError("duplicate or class")
            nums.append(o["number"])
            b=o.get("bbox")
            if not isinstance(b,list) or len(b)!=4 or any(type(v) not in (int,float) or not 0<=v<=1 for v in b) or b[0]>=b[2] or b[1]>=b[3]:
                raise ValueError("bad bbox")
    return items


def read_rows():
    out=[]
    for split in ("train","val"):
        for p in sorted((SRC/"images"/split).glob("*.jpg")):
            label=SRC/"labels"/split/(p.stem+".txt")
            boxes=[]
            for line in label.read_text(encoding="utf8").splitlines():
                a=line.split()
                if len(a)!=5: raise ValueError(label)
                cls,cx,cy,w,h=map(float,a)
                x1=max(0,cx-w/2);y1=max(0,cy-h/2);x2=min(1,cx+w/2);y2=min(1,cy+h/2)
                boxes.append(dict(class_id=int(cls),class_name=CLASSES[int(cls)],bbox=[x1,y1,x2,y2]))
            out.append(dict(split=split,path=p,boxes=boxes))
    return out


def sheet(batch,masked=True):
    out=Image.new("RGB",(1280,720),(15,15,15)); pen=ImageDraw.Draw(out)
    font=ImageFont.truetype("arial.ttf",18)
    for i,row in enumerate(batch):
        im=Image.open(row["path"]).convert("RGB").resize((640,360),Image.Resampling.LANCZOS)
        if masked:
            flags=ImageDraw.Draw(im)
            for rect in ((0,0,639,39),(526,38,608,68),(0,314,250,359)):
                flags.rectangle(rect,fill=(18,18,18))
        x,y=i%2*640,i//2*360;out.paste(im,(x,y))
        pen.rectangle((x,y,x+639,y+359),outline=(255,200,0),width=2)
        for n,b in enumerate(row["boxes"],1):
            x1,y1,x2,y2=[round(v*s) for v,s in zip(b["bbox"],(640,360,640,360))]
            pen.rectangle((x+x1,y+y1,x+x2,y+y2),outline=(0,255,255),width=2)
            pen.text((x+x1+2,y+y1+2),str(n),fill=(0,255,255),font=font)
        pen.text((x+8,y+7),f"tile-{i+1}",fill=(255,240,0),font=font)
    buf=BytesIO();out.save(buf,format="JPEG",quality=95,subsampling=0);return buf.getvalue()


def one(batch,idx,offline):
    data=sheet(batch);details=[[i for i in range(1,len(r["boxes"])+1)] for r in batch]
    prompt=PROMPT+"\\nProposals by tile: "+json.dumps([
        [{"number":n,"class":b["class_name"]} for n,b in enumerate(r["boxes"],1)] for r in batch],
        ensure_ascii=False)
    ids=[r["split"]+"/"+r["path"].name for r in batch]
    # Never retransmit cached pre-redaction sheets.
    try:
        items,key=send_review(sheet(batch,False),prompt,ids,OUT/"raw",True,lambda raw:parse(raw,len(batch),details))
        return idx,items,key
    except RuntimeError:
        pass
    ids=[f"sample-{idx*4+j:04}" for j in range(len(batch))]
    prompt=prompt.replace("four separate",str(len(batch))+" separate").replace("\\nProposals","\nProposals")
    prompt+="\nReturn compact JSON. Include a short reason per tile, at most 9 words. Black bars are masked camera metadata."
    items,key=send_review(data,prompt,ids,OUT/"raw",offline,lambda raw:parse(raw,len(batch),details))
    return idx,items,key


def main(offline=False,workers=4):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"raw").mkdir(exist_ok=True)
    rows=read_rows()
    with (SRC.parent/"annotation_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        allowed={Path(x["image"]).name:x["route_group"] for x in csv.DictReader(f)}
    if len(rows)!=822 or len({r["path"].name for r in rows})!=822:
        raise ValueError("unexpected input rows")
    for r in rows:
        if allowed[r["path"].name] not in ({"R1","R3a"} if r["split"]=="train" else {"R3b"}):
            raise ValueError("route violation")
    batches=[rows[i:i+4] for i in range(0,len(rows),4)]
    results={}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={ex.submit(one,b,i,offline):i for i,b in enumerate(batches)}
        for n,f in enumerate(as_completed(jobs),1):
            try:
                i,items,key=f.result()
            except Exception as exc:
                print("Incomplete batch",jobs[f],type(exc).__name__,flush=True)
                continue
            results[i]=(items,key)
            if n%10==0 or n==len(jobs):print(f"reviewed {n}/{len(jobs)}",flush=True)
    if len(results)!=len(batches):
        raise ValueError("Missing groups: "+str(sorted(set(range(len(batches)))-set(results))))
    all_reviews=[];accepted={}
    for i,batch in enumerate(batches):
        items,key=results[i]
        for row,item in zip(batch,items,strict=True):
            name=row["split"]+"/"+row["path"].name
            accepted[name]=item["accepted"]
            all_reviews.append(dict(split=row["split"],image=row["path"].name,review_sheet=key,
                                    accepted=item["accepted"],reason=item["reason"],
                                    provider=MODEL,annotation_status="ai_visual_checked",
                                    human_verified=False))
    (OUT/"review_manifest.json").write_text(json.dumps(all_reviews,ensure_ascii=False,indent=2),encoding="utf8")
    summary={"model":MODEL,"rows":len(rows),"batches":len(batches),
             "original_boxes":sum(len(r["boxes"]) for r in rows),
             "accepted_boxes":sum(len(v) for v in accepted.values()),
             "accepted_frames":sum(bool(v) for v in accepted.values()),
             "test_frames_read":0,"human_verified":0,"training_ready":False}
    (OUT/"SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--offline",action="store_true");ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args();main(a.offline,a.workers)

