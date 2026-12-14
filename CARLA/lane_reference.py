"""Build offline lane references from recorded poses and an exported OpenDRIVE map."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import math
import os
from pathlib import Path
import sys

from acceptance import BASE


def interpolate(rows, ticks, frame):
    index = bisect_left(ticks, frame)
    if index < len(ticks) and ticks[index] == frame:
        before = after = rows[index]
        weight = 0.
    elif not index or index == len(ticks):
        return None
    else:
        before, after = rows[index-1:index+1]
        if float(after['wall_time']) - float(before['wall_time']) > .35:
            return None
        weight = (frame-ticks[index-1]) / (ticks[index]-ticks[index-1])
    position = [float(before[key]) * (1-weight) + float(after[key]) * weight for key in ('x_m', 'y_m', 'z_m')]
    initial = float(before['yaw_deg'])
    change = (float(after['yaw_deg']) - initial + 180.) % 360. - 180.
    return (*position, math.radians(initial + weight * change))


def reference(road_map, carla, pose):
    if pose is None:
        return {'category': 'time_gap'}
    east, south, altitude, yaw = pose
    point = carla.Location(x=east, y=south, z=altitude)
    lane = road_map.get_waypoint(point, project_to_road=False)
    if not lane:
        return {'category': 'off_map'}
    result = dict(road_id=lane.road_id, lane_id=lane.lane_id, width_m=lane.lane_width)
    if lane.is_junction:
        return dict(result, category='junction')
    cosine, sine = math.cos(yaw), math.sin(yaw)
    if abs((lane.transform.rotation.yaw - math.degrees(yaw) + 180.) % 360. - 180.) > 35.:
        return dict(result, category='heading')
    def local_coords(waypoint):
        location = waypoint.transform.location
        dx, dy = location.x - east, location.y - south
        return cosine*dx + sine*dy - 1.6, cosine*dy - sine*dx
    previous_x, previous_y = local_coords(lane)
    initial_yaw = lane.transform.rotation.yaw
    for _ in range(26):
        choices = lane.next(.5)
        if len(choices) != 1 or choices[0].is_junction:
            return dict(result, category='approach')
        lane = choices[0]
        forward, lateral = local_coords(lane)
        if forward <= previous_x:
            return dict(result, category='discontinuous')
        for distance in (3, 7):
            if previous_x < distance <= forward:
                weight = (distance - previous_x) / (forward - previous_x)
                result[f'center_{distance}m'] = previous_y + weight * (lateral - previous_y)
        if 'center_7m' in result:
            bend = (lane.transform.rotation.yaw - initial_yaw + 180.) % 360. - 180.
            return dict(result, category='curve' if abs(bend) > 3. else 'straight', bend_deg=bend)
        previous_x, previous_y = forward, lateral
    return dict(result, category='short')


def export(capture, road_map, carla, destination):
    with (capture / 'telemetry.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ticks = [int(row['frame']) for row in rows]
    if not ticks or ticks != sorted(ticks):
        raise ValueError('Expected ordered CARLA telemetry')
    images = sorted(int(path.stem) for path in capture.glob('*.jpg') if path.stem.isdigit())
    if not images:
        raise ValueError(f'No numbered images in {capture}')
    counts = Counter()
    with destination.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame', 'category', 'road_id', 'lane_id', 'width_m',
                                                    'center_3m', 'center_7m', 'bend_deg'])
        writer.writeheader()
        for frame in images:
            measurement = reference(road_map, carla, interpolate(rows, ticks, frame))
            counts[measurement['category']] += 1
            writer.writerow(dict(frame=frame, **measurement))
    print(destination.name, len(images), dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    root = Path(os.environ.get('RURALAV_CARLA_ROOT', 'E:/CARLA_0.9.16'))
    sys.path.insert(0, str(root / 'PythonAPI/site-packages'))
    import carla
    road_map = carla.Map('Town10HD_Opt', (BASE / 'Town10HD_Opt.xodr').read_text(encoding='utf-8'))
    for run in args.runs:
        if not run.isalnum():
            parser.error('Invalid capture id')
        export(BASE / 'rgb' / f'live-{run}', road_map, carla, BASE / f'lane-reference-{run}.csv')


if __name__ == '__main__':
    main()
