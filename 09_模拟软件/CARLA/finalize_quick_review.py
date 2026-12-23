"""Build a portable weak road segmentation subset. Keep human labels and evaluation data sealed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime,timezone

import cv2
import numpy as np

from quick_review import QC, A, SPOTS, save_csv, review, iou, MODEL, HOOD
from quick_pool import TRAIN_MAPS, ROOT, pool, sha, read_csv, rgb_bytes
from quick_crops import crop_reviews
from quick_windows import review_windows
from quick_paint_check import verify_paint
from audit_quick_labels import dump, require, mask_of, structural_audit

DEST=A/"weak_road"
VERSION="rgb_weak_road_v1"


def split_for(town):
    require(town in TRAIN_MAPS,"unrecognized training town")
    return "val" if town.split("_")[0]=="Town01" else "train"


def disposition(src,record,verdict):
    require(src["partition"]==record["partition"]=="train" and src["map"] in TRAIN_MAPS
            and record["sample_id"]==src["sample_id"] and record["map"]==src["map"]
            and src["pool_status"]==record["pool_status"],"partition or identity")
    require((verdict is not None)==(record["visual_qc"]=="1"),"missing or stale visual review")
    if record["selected"]=="0":
        require(record["gate"] in {"geometry","diagnostic","near_duplicate","invalid","adjacent"},"gate")
        return record["gate"]
    require(record["selected"]=="1" and record["gate"]=="candidate"
            and src["pool_status"] in {"normal_candidate","problem_review"}
            and verdict and verdict["road"] in ("ok","bad"),"invalid candidate")
    return "keep" if verdict["road"]=="ok" else "road_rejected"


def classify_box(box,whole,pair):
    """Two agreeing images required. All decisions remain positive-only, never exhaustive."""
    x,y,r,b=box["xyxy"]
    votes=[v["category"]==box["category"] and v["fit"] for v in pair]
    if box["category"] in {"other","uncertain"} or min(r-x,b-y)<7 or max(r-x,b-y)<14:
        return "ambiguous"
    if x<=1 or r>=639 or b>=441 or y<=1:
        return "truncated"
    if int(whole)+sum(votes)<2:
        return "insufficient_support"
    if any(v["fit"] and v["category"] not in (box["category"],"uncertain","other") for v in pair):
        return "class_conflict"
    if float(box["segmentation_support"])<.15 and not all(votes):
        return "weak_semantics"
    return "supported"


def spot_check(records):
    # Approximate outlines visually read from eight fixed, original RGB images.
    # These shapes are used only for a sanity check; never create targets from them.
    outlines=[[(0,315),(305,244),(329,244),(639,424)],
              [(0,312),(302,244),(326,244),(639,446)],
              [(0,263),(300,239),(325,239),(639,343)],
              [(0,317),(311,241),(347,241),(639,267)]]
    lower=[(639,479),(585,479),(525,461),(460,450),(320,444),(177,450),(112,461),(52,479),(0,479)]
    stats=[]
    for k,i in enumerate(SPOTS):
        e=records[i]
        ref=np.zeros((480,640),np.uint8)
        cv2.fillPoly(ref,[np.int32(outlines[k//2]+lower)],1)
        rough=ref==1
        raw=mask_of((A/"masks"/(e["sample_id"]+".png")).read_bytes())
        final=mask_of((QC/"masks"/(e["sample_id"]+".png")).read_bytes())
        valid=final!=255
        stats.append(dict(sample_id=e["sample_id"],map=e["map"],index=i,
                          raw_full_iou=round(iou(rough,raw==1),5),
                          refined_full_iou=round(iou(rough,final==1),5),
                          raw_same_valid_iou=round(iou(rough&valid,(raw==1)&valid),5),
                          refined_same_valid_iou=round(iou(rough&valid,final==1),5),
                          ignored=round(1-valid.mean(),5),reference="approximate_visual_only"))
    return stats


def publish(out,report,rows,recs,decisions,crops,contexts):
    manifest=[]
    ledger=[]
    box_checks=[]
    seen=set()
    thumbs={"train":[],"val":[]}
    town_map={}
    first={v["sample_id"]:v for v in json.loads((QC/"before_median/decisions.json").read_bytes())}
    paint=verify_paint()
    for split in thumbs:
        for kind in ("images","masks","labels"):
            (out/split/kind).mkdir(parents=True)
    for idx,(r,e) in enumerate(zip(rows,recs,strict=True)):
        sid=r["sample_id"]
        decision=decisions.get(sid)
        reason=disposition(r,e,decision)
        if reason=="keep" and first[sid]["road"]!="ok":
            reason="prior_rejection"
        keep=reason=="keep"
        split=split_for(r["map"]) if keep else ""
        approved=[]
        if decision:
            for j,box in enumerate(json.loads(e["boxes"]),1):
                pair=crops[sid+"/"+str(j)]
                whole=j in decision["boxes"]
                status=classify_box(box,whole,pair)
                emit=keep and status=="supported"
                box_checks.append(dict(sample_id=sid,map=r["map"],box_index=j,category=box["category"],
                    xyxy=json.dumps(box["xyxy"]),full_agrees=int(whole),
                    close_class=pair[0]["category"],close_fit=pair[0]["fit"],
                    wide_class=pair[1]["category"],wide_fit=pair[1]["fit"],
                    status=status,frame_gate=reason,exported=int(emit),
                    close_sheet=pair[0]["sheet"],wide_sheet=pair[1]["sheet"]))
                if emit:
                    approved.append(dict(**box,proposal_number=j,full_agrees=whole,crop_reviews=pair))
        ledger.append(dict(index=idx,sample_id=sid,map=r["map"],run_id=r["run_id"],pool_status=r["pool_status"],
                           issue=r["failure_type"],partition="train",frame=r["frame"],
                           telemetry_delta=int(r["telemetry_frame"])-int(r["frame"]),
                           window_center=e["window_center"],reviewed_by_ai=int(bool(decision)),
                           visual_result=decision["road"] if decision else "",reason=reason,
                           weak_split=split,positive_boxes=len(approved),human_verified="false",use_for_control="false"))
        if not keep:
            continue
        require(e["sha256"] not in seen,"duplicate RGB")
        seen.add(e["sha256"])
        base=r["map"].split("_")[0]
        require(town_map.setdefault(base,split)==split,"town leakage")
        data=rgb_bytes(r)
        buf=(QC/"masks"/(sid+".png")).read_bytes()
        require(sha(data)==e["sha256"] and sha(buf)==e["mask_sha256"],sid)
        gray=cv2.imdecode(np.frombuffer(data,np.uint8),0)
        thumb=cv2.resize(gray,(80,60),interpolation=cv2.INTER_AREA)[21:56]
        thumbs[split].append(thumb)
        m=mask_of(buf)
        require(.09<(m==1).mean()<.60 and (m==255).mean()<.31
                and np.all(m[HOOD>0]==255) and (m[335:421,250:390]==1).mean()>.55
                and float(e["seg_iou"])>=.82 and np.isin(m,[0,1,255]).all(),sid)
        path=Path(split)
        im=path/"images"/(sid+".jpg")
        ma=path/"masks"/(sid+".png")
        lab=path/"labels"/(sid+".json")
        (out/im).write_bytes(data)
        (out/ma).write_bytes(buf)
        label=dict(schema=VERSION,sample_id=sid,map=r["map"],partition="train",weak_split=split,
                   image=im.as_posix(),mask=ma.as_posix(),label=lab.as_posix(),
                   image_sha256=e["sha256"],mask_sha256=e["mask_sha256"],
                   positive_boxes=len(approved),pool_status=r["pool_status"],issue=r["failure_type"],
                   provider=MODEL,annotation_status="ai_visual_checked",human_verified=False,
                   use_for_control=False,exhaustive_detection=False,training_ready=False)
        dump(out/lab,dict(**label,box_format="xyxy_pixels_640x480",objects=approved,review=decision,
                         source_batch=idx//16,tile=idx%16+1,mask_source="B2/B0 consensus, uncertain pixels ignored",
                         telemetry_context_only={k:r[k] for k in ("run_id","frame","telemetry_frame","speed_kmh","brake","steer")},
                         ignore_fraction=float(e["ignore_ratio"])))
        manifest.append(dict(**label,label_sha256=sha((out/lab).read_bytes())))
    require(set(r["map"] for r in manifest)==TRAIN_MAPS,"coverage")
    least=min(cv2.norm(x,y,cv2.NORM_L1)/x.size for x in thumbs["train"] for y in thumbs["val"])
    require(least>=1.4,"cross split near duplicate")
    save_csv(out/"annotation_manifest.csv",manifest)
    save_csv(out/"frame_decisions.csv",ledger)
    save_csv(out/"box_review.csv",box_checks)
    lookup={r["sample_id"]:r for r in ledger}
    window_rows=[]
    for item in contexts:
        sid=item["sample_id"]
        row=lookup[sid]
        require(row["window_center"]=="1" and row["reviewed_by_ai"]==1,"window verdict")
        z=paint[sid].copy()
        z.pop("sample_id")
        consensus=item["paint_center"] if item["paint_center"]==z["zoom_paint"] else "uncertain"
        edge=item["right_edge"] if item["right_edge"]==z["zoom_outer_edge"] else "uncertain"
        window_rows.append(dict(**item,**z,paint_consensus=consensus,edge_consensus=edge,
                                road_check=row["visual_result"],release_gate=row["reason"],
                                layout=decisions[sid]["layout"],road_sheet=decisions[sid]["sheet"]))
    save_csv(out/"problem_windows.csv",window_rows)
    spots=spot_check(recs)
    save_csv(out/"spot_checks.csv",spots)
    counts=Counter(r["map"] for r in manifest)
    summary=dict(version=VERSION,created_at=datetime.now(timezone.utc).isoformat(),model=MODEL,
        source_rows=len(rows),verified_batches=report["response_batches"],manifest_sha256=report["manifest_sha256"],
        evidence_sha256=report["evidence_sha256"],visual_frames=len(decisions),
        visual_road=Counter(v["road"] for v in decisions.values()),decisions=Counter(x["reason"] for x in ledger),
        selected_before_visual=sum(int(e["selected"]) for e in recs),released=len(manifest),
        weak_splits=Counter(r["weak_split"] for r in manifest),by_map=counts,
        by_source=Counter(r["pool_status"] for r in manifest),
        windows=len(window_rows),windows_exact=sum(w["delta_frames"]==0 for w in contexts),
        window_reasons=Counter(w["reason"] for w in contexts),window_paint=Counter(w["paint_center"] for w in contexts),
        windows_similar=sum(w["background"]=="similar" for w in contexts),
        paint_agreement=Counter(w["paint_consensus"] for w in window_rows),
        edge_agreement=Counter(w["edge_consensus"] for w in window_rows),
        boxes_checked=len(box_checks),crop_views=2*len(box_checks),
        positive_objects=Counter(x["category"] for x in box_checks if x["exported"]),
        box_gate=Counter(x["status"] for x in box_checks),
        crop_rescued=sum(x["exported"] and not x["full_agrees"] for x in box_checks),
        box_frames=sum(r["positive_boxes"]>0 for r in manifest),
        min_cross_split_gray_mae=round(least,4),unique_images=len(seen),test_images_read=0,
        human_verified=0,training_ready=False,use_for_control=False,
        sample_means_only={k:round(float(np.mean([row[k] for row in spots])),4) for k in
                           ("raw_full_iou","refined_full_iou","raw_same_valid_iou","refined_same_valid_iou","ignored")},
        note="AI weak supervision only. No human truth, held-out evaluation or control labels.")
    dump(out/"summary.json",summary)
    return summary


def main(recheck=False):
    audit=structural_audit() if recheck else json.loads((A/"AUDIT_REPORT.json").read_bytes())
    require(audit["error_batches"]==0 and audit["model"]==MODEL and
            audit["evidence_sha256"]==sha((QC/"evidence.csv").read_bytes())
            and audit["manifest_sha256"]==sha((ROOT/"train/manifest_train_pool.csv").read_bytes()),"audit out of date")
    review(offline=True)
    crops=crop_reviews(offline=True)
    contexts=review_windows(offline=True)
    rows=pool()
    recs=read_csv(QC/"evidence.csv")
    raw=json.loads((QC/"decisions.json").read_bytes())
    decisions={d["sample_id"]:d for d in raw}
    require(len(raw)==len(decisions)==sum(int(r["visual_qc"]) for r in recs),"review identities")
    stage=Path(tempfile.mkdtemp(dir=A,prefix="stage-"))
    summary=publish(stage,audit,rows,recs,decisions,crops,contexts)
    if DEST.exists():
        # No in-place updates. Never overwrite edits in a previous release.
        old=json.loads((DEST/"summary.json").read_bytes())
        require(dict(old,created_at=None)==dict(summary,created_at=None),"existing release differs")
        for p in stage.rglob("*"):
            if p.is_file() and p.name!="summary.json":
                require((DEST/p.relative_to(stage)).read_bytes()==p.read_bytes(),"release differs: "+p.name)
        shutil.rmtree(stage)
    else:
        stage.rename(DEST)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--recheck",action="store_true")
    main(parser.parse_args().recheck)
