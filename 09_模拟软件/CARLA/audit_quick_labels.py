"""Read all training-pool labels and compare them to the actual provider responses and RGB."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from annotate_with_aws_quick_advanced import MODEL, cached, polygon_mask, sheet_bytes
from quick_pool import ROOT, pool, read_csv, sha
from quick_review import A, QC, HOOD, MEDIAN, MEDIAN_RUNS


def require(condition, what):
    if not condition:
        raise ValueError(what)


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def mask_of(data):
    mask=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
    require(mask is not None and mask.shape==(480,640) and mask.dtype==np.uint8,"mask format")
    return mask


def structural_audit():
    rows=pool()
    manifest=read_csv(A/"annotation_manifest.csv")
    records=read_csv(QC/"evidence.csv")
    index=json.loads((A/"sheet_index.json").read_bytes())
    require(index["manifest_sha256"]==sha((ROOT/"train/manifest_train_pool.csv").read_bytes()),"stale manifest")
    require(len(rows)==len(manifest)==len(records),"row count")
    stems={r["sample_id"] for r in rows}
    for folder,ext in [(A/"labels","json"),(A/"masks","png"),(QC/"masks","png")]:
        require({p.stem for p in folder.glob("*."+ext)}==stems,str(folder))
    n=(len(rows)+15)//16
    raw=A/"raw"
    expected={f"batch_{i:04d}" for i in range(n)}
    require({p.name.split(".")[0] for p in raw.glob("batch_*.response.json")}==expected,"response set")
    require(len(index["sheet_sha256"])==n,"sheet count")

    def check_batch(num):
        batch=rows[16*num:16*num+16]
        contact=(raw/f"batch_{num:04d}.jpg").read_bytes()
        require(sha(contact)==index["sheet_sha256"][num] and contact==sheet_bytes(batch),f"sheet {num}")
        reply=json.loads((raw/f"batch_{num:04d}.response.json").read_bytes())
        require(reply.get("sheet_sha256",sha(contact))==sha(contact),"response image")
        items={x["id"]:x for x in cached(raw,num,batch)["items"]}
        counts=Counter()
        for j,r in enumerate(batch):
            i=num*16+j
            sid=r["sample_id"]
            rec,m=records[i],manifest[i]
            item=items[f"tile-{j+1}"]
            dest=A/"labels"/(sid+".json")
            src=A/"masks"/(sid+".png")
            lab=json.loads(dest.read_bytes())
            require(all(r[k]==rec[k]==m[k] for k in ("sample_id","map","partition")) and
                    rec["index"]==str(i) and r["run_id"]==rec["run_id"] and rec["pool_status"]==r["pool_status"]
                    and sid==lab["sample_id"] and lab["image"]==m["image"]==r["dataset_image_path"]
                    and lab["road_mask"]==m["mask"]==str(src) and m["label"]==str(dest)
                    and int(m["provider_batch"])==lab["provider_batch"]==num and lab["tile"]==j+1
                    and lab["provider"]==m["provider"]==MODEL and m["training_ready"]=="false"
                    and lab["human_verified"] is False and lab["use_for_control"] is False
                    and lab["provider_status"]==m["provider_status"] in ("provider_advanced","provider_advanced_cached"),sid)
            obstacles=[{"class":o["class"],"source":MODEL,"confidence":o["confidence"],
                        "bbox_xyxy":[f*s for f,s in zip(o["bbox"],(640,480,640,480))]} for o in item["obstacles"]]
            require(lab["road_polygon_tile_normalized"]==item["road_polygon"] and lab["obstacles"]==obstacles
                    and lab["notes"]==item.get("notes","") and all(lab["driving"][k]==item[k] for k in
                    ("recommended_action","drivable_confidence","scene_quality")),sid)
            original=mask_of(src.read_bytes())
            require(np.array_equal(original,polygon_mask(item)),sid)
            counts["empty_proposals"]+=int(cv2.countNonZero(cv2.compare(original,1,cv2.CMP_EQ))==0)
            counts["raw_boxes"]+=len(obstacles)
            require(sha(Path(r["dataset_image_path"]).read_bytes())==rec["sha256"],sid)
            buf=(QC/"masks"/(sid+".png")).read_bytes()
            require(sha(buf)==rec["mask_sha256"],sid)
            mask=mask_of(buf)
            hist=cv2.calcHist([mask],[0],None,[256],[0,256]).ravel()
            require(hist[2:255].sum()==0 and hist[0]>0 and
                    round(float(hist[1])/mask.size,5)==float(rec["road_ratio"]) and
                    round(float(hist[255])/mask.size,5)==float(rec["ignore_ratio"]) and
                    not cv2.countNonZero(cv2.bitwise_and(cv2.compare(mask,255,cv2.CMP_NE),HOOD)),sid)
            if r["run_id"] in MEDIAN_RUNS:
                require(not cv2.countNonZero(cv2.bitwise_and(cv2.compare(mask,1,cv2.CMP_EQ),MEDIAN)),sid)
            if not hist[1]:
                counts["empty_refined"]+=1
                require(rec["selected"]=="0",sid)
            counts["checked"]+=1
        return counts

    totals=Counter()
    with ThreadPoolExecutor(5) as workers:
        for i,c in enumerate(workers.map(check_batch,range(n)),1):
            totals.update(c)
            if i%200==0:
                print("Verified batches",i,flush=True)
    errors={p.name.split(".")[0] for p in raw.glob("batch_*.error.json")}
    require(not errors-expected,"unaccounted errors")
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),model=MODEL,train_rows=len(rows),
                annotation_rows=len(manifest),unique_samples=len(stems),maps=Counter(r["map"] for r in rows),
                status=Counter(m["provider_status"] for m in manifest),
                response_batches=n,error_batches=0,historical_error_files=len(errors),missing_mask=0,
                missing_label=0,bad_mask=0,invalid_json=0,test_paths=0,training_ready=False,
                annotation_status="raw_ai_proposals_structure_checked",
                evidence_sha256=sha((QC/"evidence.csv").read_bytes()),manifest_sha256=index["manifest_sha256"],
                note="Structural integrity only. Raw AI proposals are not training targets.",**totals)
    target=A/"AUDIT_REPORT.json"
    if target.exists() and "evidence_sha256" not in json.loads(target.read_bytes()):
        old=A/"AUDIT_REPORT.before_repair.json"
        if not old.exists():
            old.write_bytes(target.read_bytes())
    dump(target,report)
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    structural_audit()
