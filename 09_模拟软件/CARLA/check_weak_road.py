"""Read-only verification of a portable weak-road export. No network, no training."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
from PIL import Image


def check(state, context):
    if not state:
        raise ValueError(context)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate_release(root):
    summary=json.loads((root/"summary.json").read_bytes())
    with (root/"annotation_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        manifest=list(csv.DictReader(f))
    with (root/"frame_decisions.csv").open(encoding="utf-8-sig",newline="") as f:
        ledger=list(csv.DictReader(f))
    keep={r["sample_id"]:r["weak_split"] for r in ledger if r["reason"]=="keep"}
    check(len(ledger)==summary["source_rows"] and len(keep)==len(manifest)==summary["released"],"manifest count")
    check(all(r["partition"]=="train" and r["use_for_control"]=="false" for r in ledger),"partition")
    check(summary["training_ready"] is False and summary["human_verified"]==0 and
          summary["use_for_control"] is False,"not a human dataset")
    ids=set()
    images=set()
    bysplit=Counter()
    classes=Counter()
    ignore=[]
    for row in manifest:
        sid,split,town=row["sample_id"],row["weak_split"],row["map"]
        check(town in {f"Town0{i}"+s for i in (1,2,3,4) for s in ("","_Opt")} and
              sid.startswith(town.lower()+"-") and sid not in ids and row["partition"]=="train" and
              row["pool_status"] in {"normal_candidate","problem_review"} and
              split==keep[sid]==("val" if town.startswith("Town01") else "train"),sid)
        for key,folder,ext in (("image","images","jpg"),("mask","masks","png"),("label","labels","json")):
            p=root/row[key]
            check(row[key]==f"{split}/{folder}/{sid}.{ext}" and p.resolve().is_relative_to(root.resolve())
                  and sha(p)==row[key+"_sha256"],sid+" / "+key)
        check(row["image_sha256"] not in images,"duplicate")
        images.add(row["image_sha256"])
        ids.add(sid)
        bysplit[split]+=1
        with Image.open(root/row["image"]) as im, Image.open(root/row["mask"]) as m:
            im.load()
            check(im.mode=="RGB" and im.size==m.size==(640,480) and m.mode=="L",sid)
            counts=m.histogram()
            check(not sum(counts[2:255]) and min(counts[0],counts[1],counts[255])>0,sid)
            ignore.append(counts[255]/307200)
        obj=json.loads((root/row["label"]).read_bytes())
        check(all(str(obj[k])==v for k,v in row.items() if k!="label_sha256"),sid)
        check(obj["annotation_status"]=="ai_visual_checked" and obj["provider"]=="aws-quick/advanced" and
              obj["review"]["road"]=="ok" and obj["review"]["sample_id"]==sid and
              obj["use_for_control"] is obj["training_ready"] is obj["human_verified"] is obj["exhaustive_detection"] is False,sid)
        check(len(obj["objects"])==obj["positive_boxes"],sid)
        for box in obj["objects"]:
            x,y,r,b=box["xyxy"]
            check(1<x<r<639 and 1<y<b<441 and min(r-x,b-y)>=7 and max(r-x,b-y)>=14,sid)
            check(int(box["full_agrees"])+sum(v["category"]==box["category"] and v["fit"]
                  for v in box["crop_reviews"])>=2,sid)
            classes[box["category"]]+=1
    for s in ("train","val"):
        targets={k for k,v in keep.items() if v==s}
        for folder,ext in (("images","jpg"),("masks","png"),("labels","json")):
            check({p.name for p in (root/s/folder).iterdir()}=={k+"."+ext for k in targets},"stale files")
    check(bysplit==summary["weak_splits"] and classes==summary["positive_objects"],"count mismatch")
    if (root/"SHA256SUMS").exists():
        for line in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
            digest,name=line.split("  ",1)
            check((root/name).resolve().is_relative_to(root.resolve()) and sha(root/name)==digest,name)
    print("Verified",dict(bysplit),dict(classes),"mean ignore",round(sum(ignore)/len(ignore),4))


if __name__=="__main__":
    validate_release(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
