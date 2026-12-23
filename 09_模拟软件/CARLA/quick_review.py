"""Refine RGB proposals, filter adjacent frames, and request visual QC on shortlisted frames."""
import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from annotate_with_aws_quick_advanced import API_URL, MODEL, cached, polygon_mask, map_box
from quick_pool import ROOT, OUT, pool, read_csv, sha, rgb_bytes

A = ROOT/"train"/OUT
CACHE = A/"rgb_review_v1"
QC = A/"qc"
# These indices are fixed spot checks on the original training manifest.
SPOTS = (1008,2400,5790,7200,8140,9450,12150,15450)
CATEGORIES = {"person":"pedestrian","bicycle":"cyclist","motorcycle":"cyclist",
              "car":"vehicle","truck":"vehicle","bus":"vehicle","train":"vehicle",
              "traffic light":"traffic_light","stop sign":"traffic_sign",
              "rock":"debris","debris":"debris","object":"other"}
SEMANTICS = {"pedestrian":[11,12],"cyclist":[12,17,18],"vehicle":[13,14,15,16],
             "traffic_light":[6],"traffic_sign":[7]}
# Fixed hood occlusion on this 640x480 camera. Never apply to different cameras.
HOOD = np.zeros((480,640),np.uint8)
cv2.fillPoly(HOOD,[np.int32([[35,479],[115,456],[165,446],[260,439],[320,438],
                            [400,440],[475,446],[528,455],[605,479]])],1)
cv2.setNumThreads(1)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def iou(a,b):
    return np.count_nonzero(a & b)/max(1,np.count_nonzero(a | b))


def box_iou(a,b):
    def area(box):
        x,y,r,d = box
        return max(0,r-x)*max(0,d-y)
    i = area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return i/max(1,area(a)+area(b)-i)


def evidence():
    metadata = json.loads((CACHE/"source.json").read_text())
    if metadata["train_manifest"] != sha((ROOT/"train/manifest_train_pool.csv").read_bytes()):
        raise RuntimeError("Stale evidence")
    rows = pool()
    for start in range(0,len(rows),metadata["batch"]):
        file = CACHE/f"part_{start:05}.npz"
        if not file.is_file():
            raise RuntimeError(f"Incomplete RGB evidence {file.name}")
        with np.load(file,allow_pickle=False) as data:
            keys = ["ids","hashes","p2","p0","cls","small"]
            parts = [data[k] for k in keys]+[json.loads(str(data["boxes"]))]
        batch = rows[start:start+metadata["batch"]]
        for idx,(row,fields) in enumerate(zip(batch,zip(*parts,strict=True),strict=True),start):
            sid,digest,p2,p0,cls,thumb,boxes=fields
            if sid!=row["sample_id"]:
                raise ValueError("Out of sequence")
            yield idx, row, str(digest),p2,p0,cls,thumb,boxes


def supported(cls, boxes, props):
    found=[]
    for name,score,x,y,r,b in boxes:
        key=CATEGORIES.get(name,"other")
        if score < .48 or min(r-x,b-y)<5 or b>443 or not (0<=x<r<=640 and 0<=y<b<=480):
            continue
        patch = cls[y//4:(b+3)//4,x//4:(r+3)//4]
        pixels = float(np.isin(patch,SEMANTICS.get(key,[])).mean())
        overlap=max((box_iou([x,y,r,b],map_box(p["bbox"])) for p in props if p["class"]==key),default=0.)
        if not ((pixels>=.15 and score>=.53) or (overlap>=.35 and score>=.60)):
            continue
        found.append(dict(category=key,xyxy=[x,y,r,b],rgb_score=score,
                          segmentation_support=round(pixels,4),aws_box_iou=round(overlap,4)))
    return found


def mask_from_prob(p2,p0,boxes):
    # Require agreement at the native resolution. The boundary remains ignored.
    x,y = [cv2.resize(p,(640,480),interpolation=cv2.INTER_LINEAR) for p in (p2,p0)]
    mask = np.full(x.shape,255,np.uint8)
    mask[(x<=40)&(y<=40)]=0
    fg=((x>=212)&(y>=212)).astype(np.uint8)
    fg[:180]=0
    fg[HOOD>0]=0
    _,components,stats,_=cv2.connectedComponentsWithStats(fg,connectivity=8)
    if len(stats)>1:
        road=(components==1+np.argmax(stats[1:,4])).astype(np.uint8)
        mask[road>0]=1
        mask[cv2.morphologyEx(road,cv2.MORPH_GRADIENT,np.ones((7,7),np.uint8))>0]=255
    mask[HOOD>0]=255
    for ob in boxes:
        x,y,r,b=ob["xyxy"]
        # Do not supervise a rectangular car-shaped hole as a negative.
        mask[max(0,y-2):b+2,max(0,x-2):r+2]=255
    return mask


# Label-only exclusion for the visible concrete median in five specific fixed-pose recordings.
# Its foot slopes up from approximately y=317..326 to y=244. Leave a margin and the pole base.
# Do not generalize it to other recordings, vehicle settings, roads, or the online pipeline.
MEDIAN_RUNS={"town04-empty-s800","town04-normal-s368","town04_opt-empty-s817",
             "town04_opt-empty-s834","town04_opt-normal-s385"}
MEDIAN=np.zeros_like(HOOD)
cv2.fillPoly(MEDIAN,[np.int32([[0,232],[308,232],[308,255],[160,296],[0,335]])],1)
MEDIAN[270:302,132:171]=1


def exclude_median(mask,row):
    if row["run_id"] in MEDIAN_RUNS:
        if row["map"] not in ("Town04","Town04_Opt") or row["partition"]!="train":
            raise ValueError("wrong training capture")
        mask[(MEDIAN==1)&(mask==1)]=255
    return mask


def window_assignments(rows):
    for win in read_csv(ROOT/"failure_windows.csv"):
        if win["partition"]!="train":
            continue
        target=int(win["center_camera_frame"])
        # The saved RGB stream is subsampled. Break ties towards the earlier frame.
        options=[(abs(int(r["frame"])-target),int(r["frame"]),i)
                 for i,r in enumerate(rows) if r["run_id"]==win["run_id"]
                 and int(win["camera_start_frame"])<=int(r["frame"])<=int(win["camera_end_frame"])]
        delta,frame,i=min(options)
        if rows[i]["map"]!=win["map"] or rows[i]["capture_path"]!=win["capture_path"] or delta>3:
            raise ValueError("Bad window")
        yield win,i,frame-target


def centers(rows):
    return {i for _,i,_ in window_assignments(rows)}


def propose():
    rows=pool()
    targets=centers(rows)
    index=json.loads((A/"sheet_index.json").read_text())
    if index["manifest_sha256"] != sha((ROOT/"train/manifest_train_pool.csv").read_bytes()):
        raise ValueError("Recheck sheets")
    QC.mkdir(exist_ok=True)
    (QC/"masks").mkdir(exist_ok=True)
    records=[]
    thumbs=[]
    for i,row,digest,p2,p0,cls,thumb,det in evidence():
        if i%16==0:
            if sha((A/"raw"/f"batch_{i//16:04d}.jpg").read_bytes())!=index["sheet_sha256"][i//16]:
                raise RuntimeError("contact digest")
            items={x["id"]:x for x in cached(A/"raw",i//16,rows[i:i+16])["items"]}
        item=items[f"tile-{i%16+1}"]
        first=polygon_mask(item,160,120)==1
        joint=(p2>127)&(p0>127)
        agreement=iou(p2>127,p0>127)
        coarse=iou(first,joint)
        boxes=supported(cls,det,item["obstacles"])
        mask=exclude_median(mask_from_prob(p2,p0,boxes),row)
        road=cv2.countNonZero((mask==1).astype(np.uint8))/mask.size
        ignore=cv2.countNonZero((mask==255).astype(np.uint8))/mask.size
        maskfile=QC/"masks"/(row["sample_id"]+".png")
        encoded=cv2.imencode(".png",mask,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
        if not maskfile.is_file() or maskfile.read_bytes()!=encoded:
            maskfile.write_bytes(encoded)
        gate="candidate"
        if row["pool_status"]=="diagnostic_review":
            gate="diagnostic"
        elif not (.09<road<.60 and ignore<.31 and agreement>=.82 and (mask[335:421,250:390]==1).mean()>.55):
            gate="geometry"
        elif item["scene_quality"]=="invalid":
            gate="invalid"
        records.append(dict(index=i,sample_id=row["sample_id"],map=row["map"],run_id=row["run_id"],
            partition="train",pool_status=row["pool_status"],issue=row["failure_type"],
            window_center=int(i in targets),sha256=digest,mask_sha256=sha(encoded),
            road_ratio=round(road,5),ignore_ratio=round(ignore,5),seg_iou=round(agreement,5),
            polygon_iou=round(coarse,5),provider_conf=item["drivable_confidence"],
            provider_boxes=len(item["obstacles"]),local_boxes=len(det),boxes=json.dumps(boxes,separators=(',',':')),
            gate=gate,selected=0,visual_qc=0))
        thumbs.append(thumb[21:56])
        if i%1800==0:
            print("masks",i,flush=True)
    select(records,np.array(thumbs))
    save_csv(QC/"evidence.csv",records)
    print("review",sum(r["visual_qc"] for r in records),"diverse",sum(r["selected"] for r in records),flush=True)


def refresh_exclusions():
    """Refresh only the fixed-capture exclusion, retaining all previous split/selection choices."""
    records=read_csv(QC/"evidence.csv")
    prior=QC/"before_median"
    prior.mkdir(exist_ok=True)
    for name in ("evidence.csv","decisions.json"):
        if not (prior/name).exists():
            (prior/name).write_bytes((QC/name).read_bytes())
    changed=0
    for src,e in zip(pool(),records,strict=True):
        if src["sample_id"]!=e["sample_id"]:
            raise ValueError("stale entry")
        if src["run_id"] not in MEDIAN_RUNS:
            continue
        name=src["sample_id"]+".png"
        dest=QC/"masks"/name
        old=dest.read_bytes()
        if sha(old)!=e["mask_sha256"]:
            if not (prior/name).exists() or sha((prior/name).read_bytes())!=e["mask_sha256"]:
                raise ValueError("modified mask")
            old=(prior/name).read_bytes()
        mask=cv2.imdecode(np.frombuffer(old,np.uint8),0)
        if not np.any((mask==1)&(MEDIAN==1)):
            continue
        exclude_median(mask,src)
        ratio,ignore=(mask==1).mean(),(mask==255).mean()
        if not (.09<ratio<.60 and ignore<.31):
            raise ValueError("manual exclusion needs review")
        encoded=cv2.imencode(".png",mask,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
        if not (prior/name).exists():
            (prior/name).write_bytes(old)
        dest.write_bytes(encoded)
        e.update(mask_sha256=sha(encoded),road_ratio=round(float(ratio),5),ignore_ratio=round(float(ignore),5))
        changed+=1
    save_csv(QC/"evidence.tmp",records)
    (QC/"evidence.tmp").replace(QC/"evidence.csv")
    print("Median exclusions",changed,flush=True)


def select(records,thumbs):
    # Prioritize problem samples and strong supporting evidence; keep variants of each town together.
    seen={}
    last={}
    for row in sorted(records,key=lambda r:(-r["window_center"],-int(r["index"] in SPOTS),
                                             -int(r["boxes"]!="[]"),-r["seg_iou"])):
        i,run,base=row["index"],row["run_id"],row["map"].split("_")[0]
        row["visual_qc"]=int(i in SPOTS or row["window_center"])
        if row["gate"]!="candidate":
            continue
        if any(abs(i-j)<9 for j in last.get(run,())):
            row["gate"]="adjacent"
            continue
        if any(cv2.norm(thumbs[i],thumbs[j],cv2.NORM_L1)/thumbs[i].size < 1.40
               for j in seen.get(base,())):
            row["gate"]="near_duplicate"
            continue
        row["selected"]=row["visual_qc"]=1
        last.setdefault(run,[]).append(i)
        seen.setdefault(base,[]).append(i)


def overlay(row,source):
    data=rgb_bytes(source)
    if sha(data)!=row["sha256"]:
        raise ValueError("Source changed")
    frame=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    enc=(QC/"masks"/(source["sample_id"]+".png")).read_bytes()
    if sha(enc)!=row["mask_sha256"]:
        raise ValueError("Mask changed")
    mask=cv2.imdecode(np.frombuffer(enc,np.uint8),0)
    for val,tint,alpha in [(1,(50,230,76),.38),(255,(0,180,255),.31)]:
        painted=cv2.addWeighted(frame,1-alpha,np.full_like(frame,tint),alpha,0)
        cv2.copyTo(painted,cv2.compare(mask,val,cv2.CMP_EQ),frame)
    for j,box in enumerate(json.loads(row["boxes"])):
        x,y,r,b=box["xyxy"]
        cv2.rectangle(frame,(x,y),(r,b),(255,255,0),1)
        cv2.putText(frame,str(j+1),(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,0),1,cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


PROMPT = """Offline annotation quality review of simulated CARLA RGB frames. No vehicle control or driving advice.
Each numbered tile is a separate example. Green tint marks visible road surface including lane paint,
amber is ignored (hood, ambiguous boundary, occlusions), untinted area is background.
Judge the actual colored overlay. Mark road BAD for obvious sidewalk, sky or hood filled green,
large missing roadway, or if unjudgeable. Small ignored margins are expected.
Cyan numbered boxes are proposed objects listed by tile. Return only indices of correctly localized,
visibly supported boxes of the stated class. Do not guess. Empty lists do not certify negatives.
Tag the scene by visible layout: urban, residential, forest, highway, other or uncertain.
Output ONLY JSON {"items":[{"id":1,"road":"ok","boxes":[],"layout":"residential","reason":"short visual evidence"}]}.
Provide one result per tile, road must be ok or bad. Near duplicate tiles are expected.
Only annotate the listed tiles. Tile numbers and visible box proposals: """


def parse_review(raw,entries):
    items=json.loads(raw[raw.index("{"):raw.rindex("}")+1])["items"]
    if not isinstance(items,list) or len(items)!=len(entries) or sorted(x["id"] for x in items)!=list(range(1,len(entries)+1)):
        raise ValueError("incomplete review")
    items.sort(key=lambda x:x["id"])
    for x,row in zip(items,entries):
        if type(x["id"])!=int or x["road"] not in ("ok","bad") or not isinstance(x["boxes"],list):
            raise ValueError("review schema")
        if (x["layout"] not in ("urban","residential","forest","highway","other","uncertain")
            or not isinstance(x["reason"],str) or not x["reason"].strip() or len(set(x["boxes"]))!=len(x["boxes"])):
            raise ValueError("missing scene label")
        if any(type(i)!=int or not 1<=i<=len(json.loads(row["boxes"])) for i in x["boxes"]):
            raise ValueError("box ID out of range")
    return items


def review_group(group,rows,offline):
    sheet=Image.new("RGB",(1280,502*((len(group)+1)//2)),(12,14,18))
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("arial.ttf",17)
    details={}
    for j,row in enumerate(group):
        x,y=j%2*640,j//2*502
        src=rows[int(row["index"])]
        if row["sample_id"]!=src["sample_id"] or row["map"]!=src["map"]:
            raise ValueError("Stale review records")
        props={i+1:o["category"] for i,o in enumerate(json.loads(row["boxes"]))}
        details[j+1]=props
        draw.text((x+5,y+1),f"Tile {j+1}   "+'   '.join(f'{k} {v}' for k,v in props.items()),fill="white",font=font)
        sheet.paste(overlay(row,src),(x,y+22))
    prompt=PROMPT+json.dumps(details)
    if any(r["run_id"] in MEDIAN_RUNS for r in group):
        prompt+=" Check specifically for green on concrete walls, curbs or road barriers. Amber margins are intentionally ignored."
    buffer=BytesIO()
    sheet.save(buffer,format="JPEG",quality=94,subsampling=0)
    data=buffer.getvalue()
    ids=[r["sample_id"] for r in group]
    return send_review(data,prompt,ids,QC/"review",offline,lambda raw: parse_review(raw,group))


def send_review(data,prompt,ids,folder,offline,parse):
    signature=sha(data+prompt.encode()+json.dumps(ids).encode())
    dest=folder/signature
    reply=dest.with_suffix(".json")
    if reply.exists():
        saved=json.loads(reply.read_text(encoding="utf8"))
        if (saved["ids"]!=ids or saved["model"]!=MODEL or saved["key"]!=signature or saved["prompt"]!=prompt or
            dest.with_suffix(".jpg").read_bytes()!=data):
            raise ValueError("Review identity error")
        return parse(saved["raw_text"]),signature
    if offline:
        raise RuntimeError(f"Missing review {signature}")
    dest.with_suffix(".jpg").write_bytes(data)
    body=dict(model=MODEL,stream=True,store=False,max_output_tokens=2200,input=[dict(role="user",content=[
        dict(type="input_text",text=prompt),
        dict(type="input_image",image_url="data:image/jpeg;base64,"+base64.b64encode(data).decode())])])
    with requests.Session() as client:
        client.trust_env=False
        for attempt in range(3):
            try:
                resp=client.post(API_URL,json=body,allow_redirects=False,timeout=(8,150))
                if resp.status_code!=200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                completed=None
                for line in resp.content.decode("utf-8").splitlines():
                    if line.startswith("data: {"):
                        evt=json.loads(line[6:])
                        if evt["type"]=="response.completed":
                            completed=evt["response"]
                if not completed or completed["model"]!=MODEL or completed["status"]!="completed":
                    raise ValueError("Missing completed event")
                raw="".join(part["text"] for msg in completed["output"] for part in msg.get("content",[]) if part["type"]=="output_text")
                items=parse(raw)
                o=dict(ids=ids,model=MODEL,key=signature,prompt=prompt,raw_text=raw,
                       id=completed["id"],created_at=completed["created_at"],attempt=attempt+1)
                dest.with_suffix(".tmp").write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding="utf-8")
                dest.with_suffix(".tmp").replace(reply)
                return items,signature
            except (requests.RequestException,RuntimeError,ValueError,KeyError,TypeError) as exc:
                print("Retry",signature[:10],type(exc).__name__,str(exc)[:95],flush=True)
                if attempt==2:
                    raise
                time.sleep(3*(attempt+1))


def review(offline=False,workers=4):
    rows=pool()
    records=read_csv(QC/"evidence.csv")
    groups=[x for x in records if x["visual_qc"]=="1"]
    (QC/"review").mkdir(exist_ok=True)
    # Interleave routes to make repeated-scene errors easier to spot.
    groups=sorted(groups,key=lambda r:sha(r["sample_id"].encode()))
    groups=[groups[i:i+4] for i in range(0,len(groups),4)]
    print("AWS QC groups",len(groups),flush=True)
    reviews=[]
    with ThreadPoolExecutor(workers) as executor:
        futures={executor.submit(review_group,g,rows,offline):g for g in groups}
        for n,f in enumerate(as_completed(futures),1):
            items,key=f.result()
            for x,r in zip(items,futures[f]):
                reviews.append(dict(sample_id=r["sample_id"],sheet=key,**x))
            if n%10==0 or n==len(futures):
                print("Reviewed",n,flush=True)
    (QC/"decisions.json").write_text(json.dumps(sorted(reviews,key=lambda r:r["sample_id"]),ensure_ascii=False,indent=1),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--propose",action="store_true")
    parser.add_argument("--review",action="store_true")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.propose:
        propose()
    if args.review:
        review(args.offline,args.workers)
