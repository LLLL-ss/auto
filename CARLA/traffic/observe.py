"""Observe independently controlled background vehicles and pedestrians in CARLA."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from traffic.ambient import AmbientTraffic, add_traffic_counts, require_counts
from lane_actor import project_lead


def actor_box(actor, state, ego_pose):
    if state is None:
        return None
    vertices = actor.bounding_box.get_world_vertices(state.get_transform())
    # project_lead applies the sensor mount offset in ego coordinates.
    return project_lead(ego_pose.get_inverse_matrix(), vertices)


def check_output(output):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in
           ('ambient.jsonl', 'interaction.jsonl', 'remove_actor', 'actor_removed.json')):
        raise RuntimeError('Stale traffic recording or marker, use a fresh run ID')


def run(client, world, ego, *, output, vehicles, walkers, seed, interval=.15):
    output = Path(output).resolve()
    check_output(output)
    import carla
    traffic = AmbientTraffic(client, world, ego, vehicles=vehicles, walkers=walkers, seed=seed,
                             api=carla, defer_cars=True)
    origin = ego.get_transform().location
    owned = []
    try:
        initial = traffic.start()
        owned = list(traffic._owned)
        require_counts(initial, vehicles, walkers)
        deadline = time.monotonic() + 300.
        previous, next_record = -1, 0.
        with (output / 'ambient.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
            while not (output / 'remove_actor').exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Background observation timed out')
                snap = traffic.next_snapshot()
                wall = time.time()
                if snap.frame == previous or time.monotonic() < next_record:
                    continue
                next_record = time.monotonic() + interval
                previous = snap.frame
                if (output / 'release_cars').exists():
                    traffic.release_cars()
                sample = traffic.sample(snap)
                ego_state = snap.find(ego.id)
                if ego_state is None:
                    raise RuntimeError('Missing ego vehicle in CARLA snapshot')
                pose = ego_state.get_transform()
                for row in sample['actors']:
                    actor = traffic._owned[row['id']][1]
                    row['box'] = actor_box(actor, snap.find(row['id']), pose)
                sample.update(wall=wall, ego_id=ego.id, ego_x_m=pose.location.x, ego_y_m=pose.location.y,
                              ego_travel_m=math.hypot(pose.location.x-origin.x, pose.location.y-origin.y))
                stream.write(json.dumps(sample, allow_nan=False, ensure_ascii=False) + '\n')
    finally:
        unresolved = traffic.close_and_verify()
        report = dict(wall=time.time(), actor_ids=owned, unresolved=unresolved,
                      requested={'vehicles':vehicles, 'walkers':walkers})
        (output / 'actor_removed.json').write_text(json.dumps(report), encoding='utf-8')
        if unresolved:
            raise RuntimeError(f'Unable to remove traffic actors {unresolved}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    add_traffic_counts(parser)
    parser.add_argument('--seed', type=int, default=113)
    args = parser.parse_args()
    if min(args.vehicles, args.walkers) < 0 or args.vehicles + args.walkers == 0:
        parser.error('Provide at least one traffic actor and non-negative counts')
    if not args.output.is_absolute():
        parser.error('Output path must be absolute')
    root = Path(os.environ.get('RURALAV_CARLA_ROOT', r'E:\CARLA_0.9.16'))
    sys.path.insert(0, str(root / 'PythonAPI/site-packages'))
    import carla
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(5.)
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != 'Town10HD_Opt':
        raise RuntimeError('Expected Town10HD_Opt')
    ego, = [a for a in world.get_actors().filter('vehicle.*') if a.attributes.get('role_name') == 'ruralav_ego']
    run(client, world, ego, output=args.output, vehicles=args.vehicles, walkers=args.walkers, seed=args.seed)


if __name__ == '__main__':
    main()
