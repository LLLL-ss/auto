"""Verify target preservation and report the chosen model's reliable-observation operating point."""
from __future__ import annotations

from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from ruralav.perception.occlusion import pairwise_iou
from evaluate_detector_candidates import scores

RECORD=ROOT.parents[1]/"07_整理记录/整体障碍物识别优化_v0.6.0"


def main():
    data=json.loads((RECORD/"validation_detection_metrics.json").read_text(encoding="utf-8"))
    chosen=data["models"]["yolo26m_832"]
    counts=defaultdict(lambda:np.zeros(3,int))
    for row in chosen["frames"]:
        gt=row["ground_truth"];used=set()
        for ob in row["predictions"]:
            if ob["score"]<.45:continue
            matches=[(float(pairwise_iou([ob["box"]],[truth["box"]])[0,0]),i) for i,truth in enumerate(gt)
                     if i not in used and truth["cls"]==ob["cls"]]
            overlap,match=max(matches,default=(0.,-1))
            if overlap>=.5:counts[ob["cls"]][0]+=1;used.add(match)
            elif ob["outcome"]!="crowd_ignored":counts[ob["cls"]][1]+=1
        for i,truth in enumerate(gt):
            if i not in used:counts[truth["cls"]][2]+=1
    report=dict(scope="Model-level reliable detections on a stratified 78-image COCO2017 val subset; not full COCO AP or end-to-end tracking accuracy.",
        matching=data["matching"],before=dict(model="YOLO11s",imgsz=640,confidence=.35,**data["models"]["yolo11s_640"]["overall"]),
        after=dict(model="YOLO26m",imgsz=832,confidence=.45,**scores(sum(counts.values(),np.zeros(3,int)))),
        after_per_class={name:scores(value) for name,value in counts.items()})
    before=json.loads((RECORD/"before_actual_windows.json").read_text(encoding="utf-8"))["windows"]
    after=json.loads((RECORD/"after_actual_windows.json").read_text(encoding="utf-8"))["windows"]
    report["video_windows"]={}
    for name,window in after.items():
        target=next(row for row in window["frames"] if row["frame"]==window["target_frame"])
        report["video_windows"][name]=dict(frames=window["count"],
            before_observations=sum(len(r["obstacles"]) for r in before[name]["frames"]),
            after_observations=sum(len(r["obstacles"]) for r in window["frames"]),
            target_classes=dict(Counter(o["cls"] for o in target["obstacles"])),
            before_ms=before[name]["median_pipeline_ms"],after_ms=window["median_pipeline_ms"])
    stones=after["stones"]["frames"]
    assert not any(o["cls"] in {"cow","horse","sheep","dog","person","car","truck","bus"} for r in stones for o in r["obstacles"])
    person=next(r for r in after["person"]["frames"] if r["frame"]==6785)
    assert any(o["cls"]=="person" and 680<o["box"][0]<740 for o in person["obstacles"])
    assert not any(o["cls"]=="person" and 780<o["box"][0]<825 for o in person["obstacles"])
    bus=next(r for r in after["bus"]["frames"] if r["frame"]==750)
    assert any(o["cls"]=="bus" and o["box"][0]<400 for o in bus["obstacles"])
    truck=next(r for r in after["truck"]["frames"] if r["frame"]==688)
    assert any(o["cls"]=="truck" for o in truck["obstacles"]),truck["obstacles"]
    assert report["after_per_class"]["cow"]["tp"]>0 and report["after_per_class"]["sheep"]["tp"]>0
    report["checks"]=dict(stones_sequence_no_false_animals=True,real_person_preserved=True,post_not_person=True,
                          occluded_bus_preserved=True,far_truck_preserved=True,real_animals_detected=True)
    (RECORD/"优化结果.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
