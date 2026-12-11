"""Compare released and new road geometry with identical cached observations."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(PROJECT/"tools"))
from compare_recognition import old_class, replay, metrics
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.quality import needs_refinement
from ruralav.perception.road_motion import PathContinuityFilter

RECORD = PROJECT.parents[1]/"07_整理记录/道路几何与走廊优化_v0.7.0"
CACHE = PROJECT.parents[1]/"07_整理记录/识别优化/对比验证/cache"
REFINE = PROJECT.parents[1]/"07_整理记录/识别优化/精细模型验证/cache"


def regression():
    before_ex = old_class(RECORD/"修改前_v0.6.0", "road_extract", "RoadExtractor")
    before_tr = old_class(RECORD/"修改前_v0.6.0", "centerline", "CenterlineTracker")
    rows={"before":[],"after":[]}
    clips=[]
    for path in sorted(CACHE.glob("*.npz")):
        with np.load(path,allow_pickle=False) as data, np.load(REFINE/path.name,allow_pickle=False) as secondary:
            clip={"clip":path.stem}
            for label,ex,tr in [("before",before_ex,before_tr),("after",RoadExtractor,CenterlineTracker)]:
                items,_=replay(data,ex,tr,secondary=secondary,refinement_policy=needs_refinement if label=="after" else None,
                               path_filter_cls=PathContinuityFilter if label=="after" else None)
                for r in items:r.update(clip=path.stem,group="hard" if "_hard_" in path.stem else "normal")
                rows[label].extend(items)
                clip[label]=metrics(items)
            clips.append(clip)
            print(path.stem,*(f'{label}: {clip[label]["observed_ratio"]:.1%} / {clip[label]["heading_steps_gt10"]}' for label in rows),flush=True)
    report={"scope":"Fixed 28 original windows, identical B0/B2 model outputs. Geometry-only comparison; no labeled accuracy.","clips":clips}
    for label,items in rows.items():
        report[label]={"all":metrics(items),**{group:metrics([r for r in items if r["group"]==group]) for group in ["normal","hard"]}}
    (RECORD/"geometry_regression.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in rows},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    regression()
