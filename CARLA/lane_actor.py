"""CARLA-side fixture for a stationary lead vehicle on a straight test lane."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

from acceptance import BASE


def project_lead(matrix, vertices):
    """Project the fixture vertices into the ego-mounted 640x480 RGB camera."""
    columns, rows = [], []
    for vertex in vertices:
        forward, right, up = (row[0] * vertex.x + row[1] * vertex.y + row[2] * vertex.z + row[3]
                              for row in matrix[:3])
        depth = forward - 1.6
        if depth <= 0.:
            return None
        columns.append(320. + 268.511 * right / depth)
        rows.append(240. + 268.511 * (1.35 - up) / depth)
    return [round(value, 2) for value in (min(columns), min(rows), max(columns), max(rows))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('Invalid run id')
    folder = BASE / f'gui{args.run}'
    root = Path(os.environ.get('RURALAV_CARLA_ROOT', 'E:/CARLA_0.9.16'))
    sys.path.insert(0, str(root / 'PythonAPI/site-packages'))
    import carla

    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(5.)
    world = client.get_world()
    road_map = world.get_map()
    if not road_map.name.endswith('/Town10HD_Opt'):
        raise RuntimeError('Unexpected map')
    ego, = [actor for actor in world.get_actors().filter('vehicle.*')
            if actor.attributes.get('role_name') == 'ruralav_ego']
    lane, = road_map.get_waypoint(ego.get_location()).next(22.)
    position = lane.transform
    position.location.z += .35
    blueprint = world.get_blueprint_library().find('vehicle.lincoln.mkz_2020')
    blueprint.set_attribute('role_name', 'ruralav_test_lead')
    lead = world.spawn_actor(blueprint, position)
    try:
        lead.apply_control(carla.VehicleControl(hand_brake=True, brake=1.))
        time.sleep(1.)
        deadline = time.monotonic() + 300.
        with (folder / 'lead.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
            while not (folder / 'remove_lead').exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Lead fixture timed out')
                snapshot = world.get_snapshot()
                ego_state = snapshot.find(ego.id)
                transform = ego_state.get_transform()
                lead_pose = snapshot.find(lead.id).get_transform()
                vertices = lead.bounding_box.get_world_vertices(lead_pose)
                right = transform.get_right_vector()
                delta = lead_pose.location - transform.location
                lateral = delta.x * right.x + delta.y * right.y
                axis = transform.get_forward_vector()
                front = max(vertex.x * axis.x + vertex.y * axis.y
                            for vertex in ego.bounding_box.get_world_vertices(transform))
                rear = min(vertex.x * axis.x + vertex.y * axis.y for vertex in vertices)
                sample = dict(wall=time.time(), frame=snapshot.frame, lead_id=lead.id, lateral_m=round(lateral, 4),
                              lead_box=project_lead(transform.get_inverse_matrix(), vertices),
                              gap_m=round(rear - front, 4), speed_kmh=ego_state.get_velocity().length() * 3.6)
                stream.write(json.dumps(sample, allow_nan=False) + '\n')
                time.sleep(.1)
    finally:
        if not lead.destroy():
            raise RuntimeError('Could not remove test lead')
        (folder / 'lead_removed.json').write_text(json.dumps(dict(wall=time.time())), encoding='utf-8')


if __name__ == '__main__':
    main()
