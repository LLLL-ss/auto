"""Replay the current release and its backup on all 28 existing real-video windows."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from evaluate_early_turn import OUT, PROJECT, cached_pipeline, summary
from ruralav.config import load_config
from ruralav.perception.quality import mask_support
from ruralav.types import RoadGeometry


def backup_class(backup, relative, cls):
    parts = relative.split('/')
    name = '.'.join(parts[:-1] + ['_early_backup_' + parts[-1]])
    spec = importlib.util.spec_from_file_location(name, backup / (relative + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, cls)


def support(points, prob, p):
    return mask_support(RoadGeometry(center_px=points), prob, p.W, p.H)


def replay(data, classes=None):
    p = cached_pipeline(data, load_config())
    if classes:
        pipeline, extractor, tracker, steering = classes
        p.__class__ = pipeline
        p.extractor = extractor(p.cfg, p.W, p.H, *p.segmenter.work_size)
        p.tracker, p.steer = tracker(p.cfg, p.cam), steering(p.cfg, p.cam, None)
    meta = json.loads(str(data['meta']))
    img, rows = np.zeros((p.H, p.W, 3), np.uint8), []
    for k in range(len(data['probs'])):
        p.segmenter.k = p.refiner.k = p.detector.k = k
        idx = meta['start'] + k
        r = p.process(idx, idx / meta['fps'], img)
        adopted = r.timing_ms['refinement_adopted']
        prob = data['refined'][k] if adopted else data['probs'][k]
        rows.append({'status': r.road.status, 'heading': r.steer.road_heading_deg,
                     'refinement_attempted': r.timing_ms['refinement_attempted'],
                     'refinement_adopted': adopted,
                     'center_support': support(r.road.center_px, prob, p),
                     'ref_support': support(r.road.ref_px, prob, p)})
    return rows


def metrics(rows):
    m = summary(rows)
    # Do not calculate temporal jumps across clip boundaries.
    jumps = [abs(b['heading'] - a['heading']) for a,b in zip(rows, rows[1:])
             if a['clip'] == b['clip'] and a['status'] in ('ok','low')
             and b['status'] in ('ok','low') and np.isfinite([a['heading'],b['heading']]).all()]
    m['heading_step_p95_deg'] = float(np.percentile(jumps,95)) if jumps else None
    m['heading_steps_gt10'] = sum(j > 10 for j in jumps)
    m['center_support_below_90pct'] = sum(r['status'] in ('ok','low') and r['center_support'] < .9 for r in rows)
    m['reference_support_below_90pct'] = sum(r['status'] in ('ok','low') and r['ref_support'] < .9 for r in rows)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    baseline = tuple(backup_class(args.out/'修改前', path, cls) for path,cls in [
        ('ruralav/pipeline','Pipeline'), ('ruralav/perception/road_extract','RoadExtractor'),
        ('ruralav/perception/centerline','CenterlineTracker'), ('ruralav/planning/steering','SteeringEstimator')])
    records, windows = {'before': [], 'after': []}, []
    base_cache = PROJECT.parents[1]/'07_整理记录/识别优化/对比验证/cache'
    refinement_cache = base_cache.parents[1]/'精细模型验证/cache'
    for path in sorted(base_cache.glob('*.npz')):
        with np.load(path) as a, np.load(refinement_cache/path.name) as b:
            boxes = json.loads(str(a['boxes']))
            obs = [[{'track_id': None, 'cls': 'car', 'score': 1., 'box': box} for box in frame] for frame in boxes]
            data = {'probs': a['probs'], 'refined': b['probs'], 'meta': a['meta'], 'obstacles': json.dumps(obs)}
        window = {'clip': path.stem}
        for label, classes in [('before',baseline), ('after',None)]:
            rows = replay(data, classes)
            for r in rows:
                r.update(clip=path.stem, group='hard' if '_hard_' in path.stem else 'normal')
            records[label].extend(rows)
            window[label] = metrics(rows)
        windows.append(window)
        print(path.stem, window['before']['output_ratio'], '->', window['after']['output_ratio'], flush=True)
    report = {'scope': 'Same cached B0/B2/vehicle boxes, 28 independent windows, no manual ground truth',
              'windows': windows}
    for label, rows in records.items():
        report[label] = {'all': metrics(rows), **{group:metrics([r for r in rows if r['group']==group]) for group in ['normal','hard']}}
    (args.out/'regression.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({key:report[key] for key in records},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
