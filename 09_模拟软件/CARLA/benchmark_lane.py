"""Compare local camera processing on identical saved frames without opening a vehicle link."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

from acceptance import BASE, CLIENT


def inputs():
    for run in ('lane06', 'lane05'):
        images = sorted((BASE / 'rgb' / f'live-{run}').glob('*.jpg'))
        if len(images) < 48:
            raise ValueError(f'Insufficient frames from {run}')
        yield run, images[-48:], 0.
    folder = BASE / 'rgb' / 'live-13'
    with (BASE / 'lane-reference-13.csv').open(encoding='utf-8-sig') as stream:
        frames = [int(r['frame']) for r in csv.DictReader(stream)]
    for case, start, end in (('curve', 5240, 5905), ('crosswalk', 151890, 152195)):
        yield case, [folder / f'{f:010}.jpg' for f in frames if start <= f <= end], 10.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--remote', action='store_true')
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(CLIENT))
    import cv2
    import numpy as np
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.live import live_config
    from ruralav.planning.local_cruise import LocalCruise

    cfg = live_config(load_config(Path(__file__).with_name('client_lane.yaml')), {})
    cfg['frontend_process'] = args.remote
    records = []
    pipe = Pipeline(cfg, 'stream', 640, 480, front_process=args.remote)
    try:
        for case, images, speed in inputs():
            pipe.reset()
            follower = LocalCruise()
            for i, path in enumerate(images):
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                pipe.speed.set_carla_speed(speed, i)
                start = time.perf_counter()
                result = pipe.process(i, i * .2, image)
                inferred = time.perf_counter()
                decision = follower.update(image, result, 0., True)
                end = time.perf_counter()
                turn = decision.steering_wheel_turn
                obs = [(item.cls, [round(float(c), 1) for c in item.box]) for item in result.obstacles]
                measurements = {k: round(float(v), 3) for k, v in result.timing_ms.items()
                                if k in ('detect', 'segment', 'motion', 'road', 'plan', 'ranging', 'road_preview')}
                measurements.update(total=(end-start)*1000, lane=(end-inferred)*1000)
                records.append(dict(case=case, frame=path.name, index=i, timings=measurements, objects=obs,
                                    signal=result.signal.state if result.signal else None,
                                    state=decision.advisory.state, reason=decision.advisory.reason,
                                    angle=round(turn.angle_deg, 3) if math.isfinite(turn.angle_deg) else None))
            print(case, len(images), flush=True)
        if (pipe._remote is not None) != args.remote:
            raise RuntimeError('Requested front end unavailable')
    finally:
        pipe.close()
    summary = dict(remote=args.remote, device=pipe.device, count=len(records), ms={})
    for key in records[0]['timings']:
        values = [r['timings'][key] for r in records if r['index'] >= 3 and key in r['timings']]
        summary['ms'][key] = dict(zip(('p50', 'p95'), np.percentile(values, [50, 95]).round(2).tolist()))
    payload = json.loads(json.dumps(records, ensure_ascii=False, allow_nan=False))
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding='utf-8'))['frames']
        if [(r['case'], r['frame']) for r in baseline] != [(r['case'], r['frame']) for r in payload]:
            raise ValueError('Different input frames')
        summary['changed'] = {k: sum(a[k] != b[k] for a, b in zip(baseline, payload))
                              for k in ('objects', 'signal', 'state', 'angle')}
    args.output.write_text(json.dumps(dict(summary=summary, frames=payload), ensure_ascii=False, indent=2),
                           encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
