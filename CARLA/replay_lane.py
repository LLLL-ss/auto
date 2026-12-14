"""Score camera-only measurements against recorded CARLA motion after inference."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from acceptance import BASE, CLIENT

sys.path.insert(0, str(CLIENT))
from ruralav.perception.local_lane import LaneCamera


def read_by_frame(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {int(row['frame']): row for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError(f'Empty or duplicate frames in {path}')
    return indexed


def map_scores(output, reference_path, baseline=None):
    predictions = read_by_frame(output / 'frames.csv')
    reference = read_by_frame(reference_path)
    if predictions.keys() != reference.keys():
        raise ValueError('Map scoring requires a prediction for every reference frame')
    previous = read_by_frame(baseline / 'frames.csv') if baseline else None
    if previous is not None and previous.keys() != reference.keys():
        raise ValueError('Baseline and reference frames differ')
    groups = {}
    for category in sorted({row['category'] for row in reference.values()}):
        frames = [frame for frame, row in reference.items() if row['category'] == category]
        reasons = Counter(predictions[frame]['reason'] for frame in frames)
        groups[category] = dict(samples=len(frames), valid=sum(predictions[frame]['valid'] == 'True'
                                                             for frame in frames), reasons=dict(reasons))
        for distance in (3, 7):
            key = f'center_{distance}m'
            eligible = [frame for frame in frames if reference[frame][key]]
            if not eligible:
                continue

            def errors_for(records):
                errors = {}
                for frame in eligible:
                    sample = records[frame]
                    if sample['valid'] != 'True':
                        continue
                    estimate = float(sample['offset_m']) + distance * (float(sample['slope']) +
                                                                      distance * float(sample['quadratic']))
                    errors[frame] = abs(estimate - float(reference[frame][key]))
                return errors

            errors = errors_for(predictions)
            large = {frame for frame, value in errors.items() if value > .5}
            values = list(errors.values())
            stats = dict(eligible=len(eligible), scored=len(errors), over_50cm=len(large),
                         median_m=round(float(np.median(values)), 4) if values else None,
                         p95_m=round(float(np.percentile(values, 95)), 4) if values else None,
                         worst_m=round(max(values), 4) if values else None, outliers=sorted(large))
            if previous is not None:
                old = {frame for frame, value in errors_for(previous).items() if value > .5}
                stats.update(fixed=sorted((old & errors.keys()) - large), lost=sorted(old - errors.keys()),
                             persistent=sorted(old & large), new=sorted(large - old))
            groups[category][key] = stats
    result = dict(reference=str(reference_path), samples=len(predictions), groups=groups)
    (output / 'map-scores.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result


def nearest(rows, frames, frame):
    index = bisect_left(frames, frame)
    return min(rows[max(0, index - 1):index + 1], key=lambda row: abs(int(row['frame']) - frame))


def summarize(records):
    valid = [row for row in records if row['valid']]
    errors = [abs(row['error_at_3m']) for row in valid]
    return dict(samples=len(records), valid=len(valid), reasons=dict(Counter(row['reason'] for row in records)),
                absolute_error_at_3m_median=round(float(np.median(errors)), 3) if errors else None,
                absolute_error_at_3m_p95=round(float(np.percentile(errors, 95)), 3) if errors else None,
                over_50cm=sum(1 for value in errors if value > .5))


def evaluate(capture, output, stride):
    with (capture / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    frames = [int(row['frame']) for row in rows]
    images = sorted(path for path in capture.glob('*.jpg') if path.stem.isdigit())[::stride]
    if not images or not frames:
        raise ValueError(f'Missing input in {capture}')
    camera = LaneCamera()
    records = []
    started = time.monotonic()
    for path in images:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        estimate = camera.estimate(image)
        frame = int(path.stem)
        row = nearest(rows, frames, frame)
        heading = float(row['heading_deg'])
        lateral = float(row['lateral_m'])
        junction = row['is_junction'] == 'True'
        reference = -lateral - 4.6 * np.tan(np.radians(heading))
        group = 'junction' if junction else 'curve' if abs(float(row['wheel_deg'])) > 2. else 'straight'
        records.append(dict(frame=frame, group=group, road=row['road_id'], lane=row['lane_id'],
                            frame_delta=int(row['frame']) - frame, speed=float(row['speed_kmh']),
                            heading=heading, lateral=lateral, **vars(estimate), wheel_deg=estimate.wheel_deg(),
                            error_at_3m=estimate.center(3.) - reference))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'frames.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = dict(source=str(capture), stride=stride, seconds=round(time.monotonic() - started, 2),
                  samples=len(records), groups={group: summarize([row for row in records if row['group'] == group])
                                               for group in ('straight', 'curve', 'junction')})
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('stride must be positive')
    if (args.score_only or args.baseline) and not args.reference:
        parser.error('--reference is required for offline scoring')
    if args.reference and args.stride != 1:
        parser.error('Map scoring requires all frames')
    cv2.setNumThreads(1)
    if not args.score_only:
        print(json.dumps(evaluate(BASE / 'rgb' / args.capture, args.out, args.stride), indent=2))
    if args.reference:
        print(json.dumps(map_scores(args.out, args.reference, args.baseline), indent=2))
