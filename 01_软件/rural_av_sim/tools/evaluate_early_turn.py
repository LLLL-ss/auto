"""Reproduce the first 32 seconds with cached B0/B2 inputs and the real pipeline.

Coverage and temporal changes are engineering checks, not labeled accuracy.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.road_extract import RoadExtractor
from ruralav.pipeline import Pipeline
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.steering import SteeringEstimator
from ruralav.speed import SpeedSource
from ruralav.types import Obstacle
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer

ROOT = PROJECT.parents[1]
OUT = ROOT / '07_整理记录/识别优化_12秒'
VIDEO = ROOT / '02_原始数据/行车录像/云E29729_1.mp4'


def collect(out, seconds):
    src = VideoSource(VIDEO)
    pipe = Pipeline(load_config(), VIDEO, src.width, src.height)
    probs, refined, obstacles = [], [], []
    meta = {'camera': asdict(pipe.cam), 'cfg': pipe.cfg, 'fps': src.fps,
            'video': str(VIDEO), 'start': 0}
    for k in range(round(src.fps * seconds)):
        idx, img = src.read()
        obs = pipe.detector.detect(img, src.time_of(idx))
        probs.append(pipe.segmenter.predict(img).astype(np.float16))
        refined.append(pipe.refiner.predict(img).astype(np.float16))
        obstacles.append([asdict(o) for o in obs])
        if k % 64 == 0:
            print(f'Cached {k} frames', flush=True)
    np.savez_compressed(out / 'inputs.npz', probs=probs, refined=refined,
                        obstacles=json.dumps(obstacles), meta=json.dumps(meta, ensure_ascii=False))
    src.close()


class CachedModel:
    def __init__(self, probs):
        self.probs, self.k = probs, 0
        self.work_size = probs.shape[2], probs.shape[1]
    def predict(self, img):
        return self.probs[self.k].astype(np.float32)


class CachedDetector:
    def __init__(self, obstacles):
        self.obstacles, self.k = obstacles, 0
    def detect(self, img, t):
        return [Obstacle(**o) for o in self.obstacles[self.k]]
    def reset(self):
        pass


def cached_pipeline(data, cfg=None):
    meta = json.loads(str(data['meta']))
    cfg = copy.deepcopy(cfg or meta['cfg'])
    p = Pipeline.__new__(Pipeline)
    p.cfg, p.cam = cfg, CameraModel(**meta['camera'])
    p.W, p.H = p.cam.width, p.cam.height
    p.segmenter = CachedModel(data['probs'])
    p.refiner = CachedModel(data['refined'])
    p.refine_conf = cfg['segmentation']['refinement']['trigger_confidence']
    p.extractor = RoadExtractor(cfg, p.W, p.H, *p.segmenter.work_size)
    p.tracker = CenterlineTracker(cfg, p.cam)
    p.vehicle = None
    p.steer = SteeringEstimator(cfg, p.cam, None)
    p.fsm, p.speed = AdvisoryFSM(cfg), SpeedSource(cfg)
    p.detector = CachedDetector(json.loads(str(data['obstacles'])))
    o, c = cfg['obstacles'], cfg['camera']
    p.zone_mid, p.zone_near = o['zone_mid'], o['zone_near']
    p.vehicle_cls = set(o['vehicle_classes'])
    p.dyn = c['dynamic_horizon'] and not p.cam.calibrated
    p.dyn_tau, p.dyn_lim = c['dynamic_horizon_tau_s'], c['dynamic_horizon_max_ratio'] * p.H
    p.dyn_straight = c['dynamic_horizon_straight_deg']
    p.v0 = p.horizon_v = p.cam.horizon_v()
    p.prev_straight, p.last_idx, p.last_t = False, None, None
    return p


def summary(rows):
    status = Counter(r['status'] for r in rows)
    changes = [abs(b['heading'] - a['heading']) for a, b in zip(rows, rows[1:])
               if a['status'] in ('ok', 'low') and b['status'] in ('ok', 'low')
               and math.isfinite(a['heading']) and math.isfinite(b['heading'])]
    return {'frames': len(rows), 'status': dict(status),
            'output_ratio': (status['ok'] + status['low']) / len(rows),
            'heading_step_p95_deg': float(np.percentile(changes, 95)) if changes else None,
            'heading_steps_gt10': sum(x > 10 for x in changes),
            'refinement_attempted': sum(r['refinement_attempted'] for r in rows),
            'refinement_adopted': sum(r['refinement_adopted'] for r in rows)}


def evaluate(out, label, config=None, render=True):
    with np.load(out / 'inputs.npz', allow_pickle=False) as data:
        p = cached_pipeline(data, load_config(config))
        meta = json.loads(str(data['meta']))
        src, renderer = VideoSource(meta['video']), Renderer(p.cfg, p.cam)
        rows, centers, refs, panels = [], [], [], []
        dest = out / label
        dest.mkdir(exist_ok=True)
        writer = cv2.VideoWriter(str(dest / 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), src.fps, (1280, 720)) if render else None
        try:
            for k in range(len(data['probs'])):
                idx, img = src.read() if render else (k, np.zeros((p.H, p.W, 3), np.uint8))
                p.segmenter.k = p.refiner.k = p.detector.k = k
                r = p.process(idx, src.time_of(idx), img)
                g = r.road
                rows.append({'frame': idx, 'time': r.t_s, 'status': g.status, 'reason': g.reason,
                             'confidence': g.confidence, 'heading': r.steer.road_heading_deg,
                             'direction': r.steer.direction, 'width': g.width,
                             'x_near': g.x_near, 'x_far': g.x_far,
                             'refinement_attempted': r.timing_ms['refinement_attempted'],
                             'refinement_adopted': r.timing_ms['refinement_adopted']})
                centers.append(g.center_px if g.center_px is not None else np.full((40, 2), np.nan))
                refs.append(g.ref_px if g.ref_px is not None else np.full((40, 2), np.nan))
                if not render:
                    continue
                viz = renderer.draw(img, r, {'hud': False, 'bev': False})
                cv2.putText(viz, f'{label}  {r.t_s:.2f}s  {g.status}  heading={r.steer.road_heading_deg:.1f}',
                            (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                writer.write(viz)
                if idx in [round(t * src.fps) for t in (10,12,13,14,15,16,18,20,22,26,30)]:
                    cv2.imencode('.jpg', viz)[1].tofile(str(dest / f'{round(r.t_s):02d}s.jpg'))
                    panels.append(cv2.resize(viz, (640, 360)))
        finally:
            src.close()
            if writer:
                writer.release()
        report = {'scope': 'Same cached B0/B2/YOLO inputs, continuous first 32s; no manual ground truth',
                  'all': summary(rows), '12_to_22s': summary([r for r in rows if 12 <= r['time'] < 22]), 'frames': rows}
        (dest / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        np.savez_compressed(dest / 'curves.npz', centers=centers, refs=refs)
        with (dest / 'frames.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        if len(panels) % 2: panels.append(np.zeros_like(panels[0]))
        cv2.imencode('.jpg', np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))[1].tofile(str(dest/'sheet.jpg'))
        print(json.dumps({k:v for k,v in report.items() if k != 'frames'}, ensure_ascii=False, indent=2), flush=True)


def make_demo(out):
    from ruralav.viz.text import TextPainter
    tp = TextPainter(load_config()['render']['fonts'])
    captures = [cv2.VideoCapture(str(out / label / 'annotated.mp4')) for label in ('before','after')]
    if not all(cap.isOpened() for cap in captures):
        raise FileNotFoundError('Both before/after annotated videos are required')
    fps = captures[0].get(cv2.CAP_PROP_FPS)
    counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in captures]
    if counts[0] != counts[1]:
        raise ValueError(f'Comparison videos have different frame counts: {counts}')
    target = out / '12秒问题_优化前后对比.mp4'
    writer = cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,400))
    try:
        for k in range(counts[0]):
            images = [cap.read() for cap in captures]
            if not all(ok for ok,img in images):
                raise RuntimeError(f'Cannot read comparison frame {k}')
            canvas = np.zeros((400,1280,3),np.uint8)
            canvas[40:] = np.hstack([cv2.resize(img,(640,360)) for ok,img in images])
            tp.panel(canvas,(0,0,1280,40),[(16,5,'修改前 v0.2.1',22,(255,255,255)),
                                         (656,5,'修改后 v0.2.2',22,(255,255,255))])
            writer.write(canvas)
            if k == round(12*fps):
                cv2.imencode('.jpg',canvas)[1].tofile(str(out/'12秒_前后对比.jpg'))
    finally:
        writer.release()
        for cap in captures:
            cap.release()
    print(f'{target}: {counts[0]} frames',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['collect','evaluate','demo'])
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--seconds', type=float, default=32)
    ap.add_argument('--label', default='after')
    ap.add_argument('--config')
    ap.add_argument('--no-render', action='store_true')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'collect':
        collect(a.out, a.seconds)
    elif a.mode == 'demo':
        make_demo(a.out)
    else:
        evaluate(a.out, a.label, a.config, not a.no_render)
