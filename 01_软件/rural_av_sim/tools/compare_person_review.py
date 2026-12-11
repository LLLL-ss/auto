"""Compare person semantic review with unchanged detector outputs on real video."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ruralav
import cv2
import numpy as np
from ruralav.config import load_config
from ruralav.pipeline import Pipeline
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--starts", type=int, nargs="+", default=[6752])
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--config")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    src = VideoSource(args.video)
    pipe = Pipeline(cfg, args.video, src.width, src.height)
    renderer = Renderer(cfg, pipe.cam)
    report = dict(version=ruralav.__version__, video=str(args.video.resolve()), fps=src.fps,
                  device=pipe.device, person_review=pipe.person_review.describe(), windows=[])
    report["source_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ("ruralav/perception/person_review.py", "ruralav/perception/segmentation.py",
                                             "ruralav/pipeline.py")}
    try:
        for start in args.starts:
            src.seek(start)
            frames = [src.read() for _ in range(args.frames)]
            window = dict(start=start)
            for mode in ("before", "after"):
                pipe.person_review.enabled = mode == "after"
                pipe.reset()
                for idx, frame in frames[:8]:
                    pipe.process(idx, src.time_of(idx), frame)
                pipe.reset()
                rows = []
                for idx, frame in frames:
                    if frame is None:
                        break
                    wall = time.perf_counter()
                    result = pipe.process(idx, src.time_of(idx), frame)
                    vis = renderer.draw(frame, result, {"hud": False, "bev": False})
                    renderer.draw_bev(result, (300, 300))
                    duration = (time.perf_counter() - wall) * 1000
                    rows.append(dict(frame=idx, total_ms=duration, timing_ms=result.timing_ms,
                                     road_status=result.road.status,
                                     turn_angle_deg=result.vehicle_turn.angle_deg,
                                     obstacles=[asdict(ob) for ob in result.obstacles],
                                     reviews=pipe.person_review.last_reviews))
                    if idx in (6768, 6776, 6785, 6792, 6800, 6815, 750, start + args.frames - 1):
                        cv2.imencode('.jpg', vis)[1].tofile(str(args.out / f'{mode}_{idx}.jpg'))
                        if mode == "before":
                            cv2.imencode('.jpg', frame)[1].tofile(str(args.out / f'original_{idx}.jpg'))
                timings = [r['total_ms'] for r in rows]
                window[mode] = dict(frames=rows, p50_ms=float(np.median(timings)),
                                    p95_ms=float(np.percentile(timings, 95)),
                                    review_p50_ms=float(np.median([r['timing_ms']['person_review'] for r in rows])),
                                    persons=sum(ob['cls']=='person' for r in rows for ob in r['obstacles']),
                                    revised=sum(ob['classification_source']=='semantic_review' for r in rows for ob in r['obstacles']))
                print(json.dumps(dict(start=start,mode=mode,**{k:v for k,v in window[mode].items() if k!='frames'})),flush=True)
            for a,b in zip(window['before']['frames'],window['after']['frames']):
                assert len(a['obstacles']) == len(b['obstacles']), (a['frame'], len(a['obstacles']),len(b['obstacles']))
                for x,y in zip(a['obstacles'],b['obstacles']):
                    assert x['track_id']==y['track_id'] and x['box']==y['box'] and x['score']==y['score']
                    assert x['cls']==y['cls'] or (x['cls']=='person' and y['cls']=='roadside_object')
            report['windows'].append(window)
            report['pipeline']=pipe.describe()
            (args.out/'comparison.json').write_text(json.dumps(clean(report),ensure_ascii=False,indent=2,
                                                              allow_nan=False),encoding='utf-8')
    finally:
        src.close()


if __name__=='__main__':
    main()
