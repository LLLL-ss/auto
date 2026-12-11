"""Compare archived and current detectors on identical decoded video frames."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ruralav
import torch
import cv2
import numpy as np
import yaml

from ruralav.config import load_config, resolve_device
from ruralav.perception.obstacles import ObstacleDetector
from ruralav.video import VideoSource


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
    parser.add_argument("--baseline", required=True, type=Path, help="Archived project root")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--starts", type=int, nargs="+", default=[704, 400, 944, 1592])
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--config")
    parser.add_argument("--pipeline", action="store_true", help="Include full inference and GUI rendering cost")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    device = resolve_device(cfg)
    old_cfg = yaml.safe_load((args.baseline / "configs/default.yaml").read_text(encoding="utf-8"))
    if args.config:
        from ruralav.config import deep_merge
        old_cfg = deep_merge(old_cfg, yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    spec = importlib.util.spec_from_file_location("ruralav.perception._old_obstacles",
                                                 args.baseline / "ruralav/perception/obstacles.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    src = VideoSource(args.video)
    pipe = renderer = None
    if args.pipeline:
        from ruralav.pipeline import Pipeline
        from ruralav.viz.render import Renderer
        pipe = Pipeline(cfg, args.video, src.width, src.height)
        renderer = Renderer(cfg, pipe.cam)
    detectors = {"before": baseline.ObstacleDetector(old_cfg, device),
                 "after": pipe.detector if pipe else ObstacleDetector(cfg, device)}
    report = dict(version=ruralav.__version__, video=str(args.video.resolve()), fps=src.fps, device=device,
                  full_pipeline=args.pipeline, current=detectors["after"].describe(), windows=[])
    report['source_sha256'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (ROOT / 'ruralav/perception/obstacles.py',
                                            ROOT / 'ruralav/perception/occlusion.py')}
    try:
        for start in args.starts:
            src.seek(start)
            frames = [src.read() for _ in range(args.frames)]
            window = {"start": start}
            for mode, detector in detectors.items():
                # Warm up independently, then reset all temporal evidence.
                if pipe:
                    pipe.detector = detector
                    pipe.reset()
                    for idx, frame in frames[:8]:
                        pipe.process(idx, src.time_of(idx), frame)
                    pipe.reset()
                else:
                    for i in range(4):
                        detector.detect(frames[0][1], i / src.fps)
                    detector.reset()
                rows, timings = [], []
                for idx, frame in frames:
                    if frame is None:
                        break
                    begun = time.perf_counter()
                    if pipe:
                        result = pipe.process(idx, src.time_of(idx), frame)
                        obstacles = result.obstacles
                        inferred = time.perf_counter()
                        drawn = renderer.draw(frame, result, {"hud": False, "bev": False})
                        renderer.draw_bev(result, (300, 300))
                        render_ms = (time.perf_counter() - inferred) * 1000
                    else:
                        obstacles = detector.detect(frame, src.time_of(idx))
                    elapsed = (time.perf_counter() - begun) * 1000
                    row = dict(frame=idx, detector_ms=result.timing_ms['detect'] if pipe else elapsed,
                               obstacles=[asdict(o) for o in obstacles])
                    if pipe:
                        row.update(pipeline_ms=result.timing_ms['pipeline'], render_ms=render_ms,
                                   total_ms=elapsed, road_status=result.road.status,
                                   turn_angle_deg=result.vehicle_turn.angle_deg,
                                   motion_valid=result.motion.valid)
                    rows.append(row)
                    timings.append(elapsed)
                    if idx in {736, 744, 750, 752, 760, 768, start + args.frames - 1}:
                        if not pipe:
                            drawn = frame.copy()
                            for ob in obstacles:
                                a, b, c, d = np.rint(ob.box).astype(int)
                                color = (0, 180, 255) if ob.cls == "bus" else (160, 160, 160)
                                cv2.rectangle(drawn, (a, b), (c, d), color, 2)
                                cv2.putText(drawn, f'{ob.cls} #{ob.track_id} {ob.score:.2f} {ob.detection_source}',
                                            (a, max(18, b-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
                        cv2.imencode('.jpg', drawn)[1].tofile(str(args.out / f'{mode}_{idx}.jpg'))
                window[mode] = dict(frames=rows, mean_ms=float(np.mean(timings)),
                                    p50_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings,95)),
                                    bus_frames=sum(any(o['cls']=='bus' for o in r['obstacles']) for r in rows),
                                    observations=sum(len(r['obstacles']) for r in rows),
                                    flow_observations=sum(o['detection_source']=='optical_flow'
                                                          for r in rows for o in r['obstacles']))
                print(json.dumps(dict(start=start, mode=mode,
                                      **{k:v for k,v in window[mode].items() if k!='frames'})), flush=True)
            report['windows'].append(window)
            report['current'] = detectors['after'].describe()
            (args.out / 'comparison.json').write_text(json.dumps(clean(report), ensure_ascii=False, indent=2,
                                                                 allow_nan=False), encoding='utf-8')
    finally:
        src.close()


if __name__ == '__main__':
    main()
