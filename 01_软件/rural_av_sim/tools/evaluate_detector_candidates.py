"""Labeled multi-class sanity check; COCO128 is training imagery, not an independent accuracy test."""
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
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

RECORD = ROOT.parents[1] / "07_整理记录/整体障碍物识别优化_v0.6.0"


def scores(counts):
    tp, fp, fn = counts
    p, r = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=p, recall=r, f1=2*p*r/max(p+r, 1e-9))


def main():
    resolve_device(load_config())
    base = RECORD / "public_samples/coco128"
    images = sorted((base/"images/train2017").glob("*.jpg"))
    report = dict(scope="COCO128 labeled training subset: class-preservation sanity check, not held-out accuracy.", images=len(images), models={})
    precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
    for model_name, size in [("yolo11s", 640), ("yolo11m", 960), ("yolo26s", 960), ("yolo26m", 640), ("yolo26m", 960)]:
        model = YOLO(str(ROOT/f"models/yolo/{model_name}.pt"))
        ids = [i for i,n in model.names.items() if n in load_config()["obstacles"]["classes"]]
        counts = defaultdict(lambda: np.zeros(3, int))
        rows, durations = [], []
        for image_path in images:
            image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
            assert image is not None, image_path
            h, w = image.shape[:2]
            gt = []
            label_file = base/f"labels/train2017/{image_path.stem}.txt"
            for row in (label_file.read_text().splitlines() if label_file.exists() else []):
                c, x,y,bw,bh = map(float, row.split()[:5])
                if int(c) in ids:
                    gt.append([int(c), (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
            start = time.perf_counter()
            result = model.predict(image, imgsz=size, conf=.35, classes=ids, device=0, verbose=False, **precision)[0]
            durations.append((time.perf_counter()-start)*1000)
            detections = result.boxes.data.cpu().numpy()
            used = set()
            for ob in sorted(detections, key=lambda r:-r[4]):
                cls = int(ob[5])
                matches = [(float(pairwise_iou([ob[:4]], [truth[1:]])[0,0]), i)
                           for i, truth in enumerate(gt) if i not in used and truth[0]==cls]
                overlap, match = max(matches, default=(0., -1))
                if overlap >= .5:
                    counts[model.names[cls]][0] += 1
                    used.add(match)
                else:
                    counts[model.names[cls]][1] += 1
            for i, truth in enumerate(gt):
                if i not in used:
                    counts[model.names[truth[0]]][2] += 1
            rows.append(dict(image=image_path.name, ground_truth=len(gt), predictions=len(detections)))
        tag = f"{model_name}_{size}"
        report["models"][tag] = dict(per_class={name:scores(value) for name,value in counts.items()},
            overall=scores(sum(counts.values(), np.zeros(3, int))), p50_ms=float(np.median(durations[5:])))
        print(tag, json.dumps(report["models"][tag], ensure_ascii=False), flush=True)
        (RECORD/"candidate_labeled_sanity.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
