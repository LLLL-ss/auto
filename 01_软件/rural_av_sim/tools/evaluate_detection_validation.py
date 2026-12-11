"""Evaluate fixed detector configurations on an output-independent labeled val subset."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ruralav.config import load_config, resolve_device
from ruralav.perception.occlusion import pairwise_iou
from evaluate_detector_candidates import scores
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

RECORD = ROOT.parents[1] / "07_整理记录/整体障碍物识别优化_v0.6.0"


def main():
    resolve_device(load_config())
    base = RECORD/"coco2017_val_subset"
    dataset = json.loads((base/"annotations.json").read_text(encoding="utf-8"))
    report = dict(source=dataset["source"], selection=dataset["selection"], images=len(dataset["samples"]),
        matching="class-specific greedy IoU>=0.5 at conf>=0.35; crowd overlap ignores unmatched detections", models={})
    precision = {"quantize":16} if "quantize" in DEFAULT_CFG_DICT else {"half":True}
    for model_name, size in [("yolo11s",640),("yolo26s",960),("yolo26m",640),("yolo26m",832),("yolo26m",960),("yolo26n",640)]:
        model = YOLO(str(ROOT/f"models/yolo/{model_name}.pt"))
        ids = [i for i,n in model.names.items() if n in dataset["target_classes"]]
        counts = defaultdict(lambda: np.zeros(3,int))
        rows, durations = [], []
        for sample in dataset["samples"]:
            image = cv2.imdecode(np.fromfile(str(base/sample["image"]), np.uint8), cv2.IMREAD_COLOR)
            assert image is not None, sample["image"]
            gt = [o for o in sample["annotations"] if o["cls"] in dataset["target_classes"] and not o["crowd"]]
            crowd = [o for o in sample["annotations"] if o["crowd"]]
            start = time.perf_counter()
            result = model.predict(image,imgsz=size,conf=.35,classes=ids,device=0,verbose=False,**precision)[0]
            durations.append((time.perf_counter()-start)*1000)
            used, obs = set(), []
            for ob in sorted(result.boxes.data.cpu().numpy(),key=lambda r:-r[4]):
                name = model.names[int(ob[5])]
                matches = [(float(pairwise_iou([ob[:4]],[truth["box"]])[0,0]),i)
                    for i,truth in enumerate(gt) if i not in used and truth["cls"]==name]
                overlap, match = max(matches,default=(0.,-1))
                if overlap >= .5:
                    counts[name][0]+=1;used.add(match);outcome="tp"
                elif any(o["cls"]==name and float(pairwise_iou([ob[:4]],[o["box"]])[0,0])>=.3 for o in crowd):
                    outcome="crowd_ignored"
                else:
                    counts[name][1]+=1;outcome="fp"
                obs.append(dict(cls=name,score=float(ob[4]),box=ob[:4].tolist(),outcome=outcome))
            for i,truth in enumerate(gt):
                if i not in used:counts[truth["cls"]][2]+=1
            rows.append(dict(image=sample["image"],ground_truth=gt,predictions=obs))
        tag=f"{model_name}_{size}"
        report["models"][tag]=dict(overall=scores(sum(counts.values(),np.zeros(3,int))),
            per_class={name:scores(counts[name]) for name in dataset["target_classes"]},
            p50_ms=float(np.median(durations[5:])),frames=rows)
        (RECORD/"validation_detection_metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print(tag,json.dumps({k:v for k,v in report["models"][tag].items() if k!="frames"}),flush=True)


if __name__=="__main__":main()
