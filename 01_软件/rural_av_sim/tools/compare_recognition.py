"""Cache real model outputs and replay old/new geometry on identical video clips.

Status coverage and jitter are engineering metrics, not labeled accuracy.
The fixed windows are chosen before optimization; normal windows are separate.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import ruralav  # noqa: E402,F401
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.quality import prefer_refinement
from ruralav.pipeline import Pipeline
from ruralav.planning.steering import SteeringEstimator
from ruralav.video import VideoSource

ROOT = PROJECT.parents[1]
DEFAULT_OUT = ROOT / "07_整理记录" / "识别优化" / "对比验证"
HARD = {"云E29415_1": [940, 5400, 8260], "云E29415_2": [5900, 14665],
        "云E29729_1": [1980, 2500, 5540, 10720], "云E29729_2": [1870, 13670, 10000]}


def collect(out, config=None):
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for video in sorted((ROOT / "02_原始数据" / "行车录像").glob("*.mp4")):
        src = VideoSource(video)
        pipe = Pipeline(load_config(config), video, src.width, src.height)
        windows = [(f"hard_{n}", max(0, n - 64), 128) for n in HARD[video.stem]]
        windows += [(f"normal_{n}", n, 96) for n in [400, 4000, 12000, 17600]]
        for label, start, count in windows:
            target = cache / f"{video.stem}_{label}.npz"
            if target.exists():
                continue
            src.seek(start)
            pipe.reset()
            probs, boxes, timings = [], [], []
            meta = {"video": str(video), "label": label, "start": start, "fps": src.fps,
                    "camera": asdict(pipe.cam), "cfg": pipe.cfg}
            for k in range(count):
                idx, img = src.read()
                if img is None:
                    raise RuntimeError(f"Unexpected end of video: {video}, {idx}")
                t0 = time.perf_counter()
                obs = pipe.detector.detect(img, src.time_of(idx)) if pipe.detector else []
                prob = pipe.segmenter.predict(img)
                timings.append((time.perf_counter() - t0) * 1000)
                probs.append(prob.astype(np.float16))
                boxes.append([list(o.box) for o in obs if o.cls in pipe.vehicle_cls])
                if k == count // 2:
                    cv2.imencode(".jpg", img)[1].tofile(str(target.with_suffix(".jpg")))
            np.savez_compressed(target, probs=np.stack(probs), boxes=json.dumps(boxes),
                                meta=json.dumps(meta, ensure_ascii=False), inference_ms=timings)
            print(f"Cached {target.stem}: {count} frames", flush=True)
        src.close()


def old_class(backup, module, cls):
    name = f"ruralav.perception._baseline_{module}"
    spec = importlib.util.spec_from_file_location(name, backup / "ruralav" / "perception" / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def replay(data, extractor_cls, tracker_cls, cfg_override=None, retain=False, secondary=None, refinement_policy=None,
           path_filter_cls=None):
    meta = json.loads(str(data["meta"]))
    cfg = meta["cfg"]
    if cfg_override:
        from ruralav.config import deep_merge
        cfg = deep_merge(cfg, cfg_override)
    cam = CameraModel(**meta["camera"])
    wh, ww = data["probs"].shape[1:]
    # Use the actual pipeline's dynamic-horizon gate for both implementations.
    p = Pipeline.__new__(Pipeline)
    p.cam, p.horizon_v, p.v0 = cam, cam.horizon_v(), cam.horizon_v()
    p.dyn = bool(cfg["camera"]["dynamic_horizon"]) and not cam.calibrated
    p.dyn_lim = cfg["camera"]["dynamic_horizon_max_ratio"] * cam.height
    p.dyn_tau = cfg["camera"]["dynamic_horizon_tau_s"]
    p.prev_straight, p.last_t = False, None
    ex = extractor_cls(cfg, cam.width, cam.height, ww, wh)
    tr, st = tracker_cls(cfg, cam), SteeringEstimator(cfg, cam, None)
    path_filter=path_filter_cls(cfg,cam) if path_filter_cls is not None else None
    boxes = json.loads(str(data["boxes"]))
    secondary_probs = secondary["probs"] if secondary is not None else None
    records, snapshots = [], []
    for k, prob in enumerate(data["probs"]):
        t = (meta["start"] + k) / meta["fps"]
        t0 = time.perf_counter()
        prior = (copy.deepcopy(ex), copy.deepcopy(tr)) if secondary is not None else None
        scan = ex.extract(prob.astype(np.float32), p.horizon_v, boxes[k])
        p._adapt_horizon(scan, t)
        p.last_t = t
        g = tr.update(scan, t)
        attempted = adopted = False
        refine = refinement_policy(g) if refinement_policy else (g.status != "ok" or g.confidence < 0.65)
        if secondary is not None and refine:
            attempted = True
            prob2 = secondary_probs[k].astype(np.float32)
            ex2, tr2 = prior
            tr2.cam = cam
            scan2 = ex2.extract(prob2, p.horizon_v, boxes[k])
            g2 = tr2.update(scan2, t)
            if prefer_refinement(g, g2, prob, prob2, cam.width, cam.height, cfg["segmentation"]["prob_threshold"]):
                ex, tr, scan, g, prob, adopted = ex2, tr2, scan2, g2, prob2, True
        if path_filter is not None:
            g=path_filter.update(g,None,t)
        s = st.update(g, 0.0)
        support = math.nan
        if g.center_px is not None:
            pts = g.center_px * [ww / cam.width, wh / cam.height]
            pts = pts[np.isfinite(pts).all(1)].round().astype(int)
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < ww) & (pts[:, 1] >= 0) & (pts[:, 1] < wh)
            pts = pts[inside]
            if len(pts):
                support = float(np.mean(prob[pts[:, 1], pts[:, 0]] >= cfg["segmentation"]["prob_threshold"]))
        p.prev_straight = (g.status == "ok" and g.coef is not None
                           and abs(s.road_heading_deg) < cfg["camera"]["dynamic_horizon_straight_deg"]
                           and abs(math.degrees(math.atan(g.coef[1]))) < cfg["camera"]["dynamic_horizon_straight_deg"])
        records.append({"frame": meta["start"] + k, "status": g.status, "reason": g.reason,
                        "confidence": g.confidence, "heading": s.road_heading_deg,
                        "mask_support": support,
                        "refinement_attempted": int(attempted), "refinement_adopted": int(adopted),
                        "road_ms": (time.perf_counter() - t0) * 1000})
        if retain:
            snapshots.append((g, s, scan.mask))
    return records, snapshots


def metrics(records):
    status = Counter(r["status"] for r in records)
    # Differences only between adjacent frames of the same clip, excluding holds.
    delta = [abs(b["heading"] - a["heading"]) for a, b in zip(records, records[1:])
             if a.get("clip") == b.get("clip") and b["frame"] == a["frame"] + 1
             and a["status"] in ("ok", "low") and b["status"] in ("ok", "low")
             and np.isfinite([a["heading"], b["heading"]]).all()]
    return {"frames": len(records), "status": dict(status),
            "observed_ratio": (status["ok"] + status["low"]) / len(records),
            "heading_step_p95_deg": float(np.percentile(delta, 95)) if delta else None,
            "heading_steps_gt10": sum(d > 10 for d in delta),
            "observed_off_mask_frames": sum(r["status"] in ("ok", "low") and r["mask_support"] < 0.8 for r in records),
            "refinement_attempted": sum(r["refinement_attempted"] for r in records),
            "refinement_adopted": sum(r["refinement_adopted"] for r in records),
            "road_ms_mean": float(np.mean([r["road_ms"] for r in records]))}


def evaluate(out, backup, baseline_cache=None, refinement_cache=None):
    old_ex = old_class(backup, "road_extract", "RoadExtractor")
    old_tr = old_class(backup, "centerline", "CenterlineTracker")
    all_records, detail, panels = {"before": [], "after": []}, [], []
    for path in sorted((out / "cache").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pair = {}
            for label, ex, tr in [("before", old_ex, old_tr), ("after", RoadExtractor, CenterlineTracker)]:
                base = np.load(baseline_cache / path.name, allow_pickle=False) if label == "before" and baseline_cache else None
                secondary = np.load(refinement_cache / path.name, allow_pickle=False) if label == "after" and refinement_cache else None
                try:
                    rows, snaps = replay(base if base is not None else data, ex, tr, retain=True, secondary=secondary)
                finally:
                    if base is not None:
                        base.close()
                    if secondary is not None:
                        secondary.close()
                for r in rows:
                    r.update(clip=path.stem, version=label, group="hard" if "_hard_" in path.stem else "normal")
                all_records[label].extend(rows)
                pair[label] = metrics(rows)
                raw = cv2.imdecode(np.fromfile(str(path.with_suffix(".jpg")), np.uint8), cv2.IMREAD_COLOR)
                g, s, mask = snaps[len(snaps) // 2]
                for pts, color in [(g.center_px, (255, 255, 0)), (g.ref_px, (255, 0, 255))]:
                    if pts is not None:
                        pts = pts[np.isfinite(pts).all(1)]
                        pts = np.clip(pts, -10000, 10000).astype(np.int32)
                        if len(pts) > 1:
                            cv2.polylines(raw, [pts], False, color, 3, cv2.LINE_AA)
                raw = cv2.resize(raw, (640, 360))
                cv2.rectangle(raw, (0, 0), (640, 44), (20, 20, 20), -1)
                title = f"{path.stem.replace('云', '')} {label}: {g.status} conf={g.confidence:.2f}"
                cv2.putText(raw, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                pair[label + "_image"] = raw
            if "_hard_" in path.stem:
                panels.append(np.hstack([pair.pop("before_image"), pair.pop("after_image")]))
            else:
                pair.pop("before_image")
                pair.pop("after_image")
            detail.append({"clip": path.stem, **pair})
        print(f"{path.stem}: observed {pair['before']['observed_ratio']:.1%} -> {pair['after']['observed_ratio']:.1%}", flush=True)
    if panels:
        cv2.imencode(".jpg", np.vstack(panels))[1].tofile(str(out / "before_after.jpg"))
    report = {"scope": "Fixed video windows; no manual ground truth; coverage is not accuracy.",
              "backup": str(backup), "clips": detail}
    for label, rows in all_records.items():
        report[label] = {"all": metrics(rows), **{g: metrics([r for r in rows if r["group"] == g]) for g in ["hard", "normal"]}}
    (out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records["before"][0]))
        writer.writeheader()
        writer.writerows(all_records["before"] + all_records["after"])
    print(json.dumps({k: report[k] for k in ["before", "after"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "evaluate"])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--backup", type=Path, default=ROOT / "07_整理记录" / "识别优化" / "20261106_本次修改前")
    p.add_argument("--config", help="Collection model/config override")
    p.add_argument("--baseline-cache", type=Path, help="Original model cache for cross-model comparison")
    p.add_argument("--refinement-cache", type=Path, help="B2 probability cache for adaptive refinement")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    collect(a.out, a.config) if a.mode == "collect" else evaluate(a.out, a.backup, a.baseline_cache, a.refinement_cache)
