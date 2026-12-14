"""Physical traffic fixtures for the spawn 152 straight on Town10HD_Opt.

Start after the simulation server, before the GUI. The first complete line of
interaction.jsonl signals readiness. Touch remove_actor for orderly shutdown.
Only the spawned fixture receives controls. Its measurements never go to the
vehicle link. Poses and velocities in each line share one CARLA snapshot.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lane_actor import project_lead


CASES = ('moving_lead', 'crossing')
WALK_MPS = .95
START_OFFSET_M = -2.85
CLEAR_OFFSET_M = 2.65
HOLD_S = 4.


@dataclass
class Sequence:
    case: str
    phase: str = 'waiting'
    held_since: tuple[float, float] | None = None
    stopped_at_m: float = 0.
    last_wall: float | None = None

    def advance(self, row):
        """Return the requested fixture phase at the sampled pose."""
        speed, gap = row['speed_kmh'], row['gap_m']
        distance = row['actor_travel_m']
        wall, sim = row['wall'], row['sim_s']
        if self.last_wall is not None and not 0. < wall - self.last_wall <= .6:
            self.held_since = None
        self.last_wall = wall
        if self.case == 'crossing':
            # At constant ego speed the walker reaches the lane centre when
            # there are still about 5 m to spare. A parked ego never triggers.
            trigger = max(10., 5. + speed / 3.6 * abs(START_OFFSET_M) / WALK_MPS)
            if self.phase == 'waiting' and speed >= 1. and 8. <= gap <= trigger:
                self.phase = 'crossing'
            elif self.phase == 'crossing' and row['cross_offset_m'] >= CLEAR_OFFSET_M:
                self.phase = 'clear'
        elif self.case == 'moving_lead':
            if self.phase == 'waiting' and speed >= 1. and row['ego_travel_m'] > .05:
                self.phase = 'moving'
            elif self.phase == 'moving' and distance >= 8.:
                self.phase = 'braking'
            elif self.phase == 'braking' and row['actor_speed_kmh'] < .1:
                self.phase = 'stopped'
                self.stopped_at_m = distance
            elif self.phase == 'stopped':
                if speed >= .1 or row['actor_speed_kmh'] >= .1 or not 0. < gap <= 10.:
                    self.held_since = None
                elif self.held_since is None:
                    self.held_since = wall, sim
                elif wall - self.held_since[0] >= HOLD_S and sim - self.held_since[1] >= HOLD_S:
                    self.phase = 'departing'
            elif self.phase == 'departing' and distance - self.stopped_at_m >= 8. and gap >= 12.:
                self.phase = 'clear'
        else:
            raise ValueError('Unknown test case')
        return self.phase


def command(carla, row, right):
    phase = row['phase']
    if row['case'] == 'crossing':
        return carla.WalkerControl(direction=right, speed=WALK_MPS if phase == 'crossing' else 0.)
    # Stop the fixture well short of the next junction even if the observer
    # has not yet closed the experiment. Use physical acceleration and braking.
    if phase in ('waiting', 'braking', 'stopped') or row['actor_travel_m'] >= 41.:
        return carla.VehicleControl(brake=1., hand_brake=row['actor_speed_kmh'] < .1)
    target = 7.5 if phase == 'moving' else 17.
    error = target - row['actor_speed_kmh']
    return carla.VehicleControl(throttle=min(.50, max(0., .14 + .10 * error)),
                                brake=min(.4, max(0., -.08 * (error + 1.5))))


def dot2(point, axis):
    return point.x * axis.x + point.y * axis.y


def measurement(snapshot, ego, actor, origin, road_pose, case, wall):
    ego_state, target = snapshot.find(ego.id), snapshot.find(actor.id)
    if ego_state is None or target is None:
        raise RuntimeError('Missing ego or fixture in CARLA snapshot')
    pose, other = ego_state.get_transform(), target.get_transform()
    forward, right = pose.get_forward_vector(), pose.get_right_vector()
    vertices = actor.bounding_box.get_world_vertices(other)
    rear = min(dot2(p, forward) for p in vertices)
    front = max(dot2(p, forward) for p in ego.bounding_box.get_world_vertices(pose))
    offset = other.location - road_pose.location
    cross = dot2(offset, road_pose.get_right_vector())
    distance = cross - START_OFFSET_M if case == 'crossing' else dot2(offset, road_pose.get_forward_vector())
    return dict(wall=wall, frame=snapshot.frame, sim_s=snapshot.timestamp.elapsed_seconds,
                case=case, ego_id=ego.id, actor_id=actor.id, actor_type=actor.type_id,
                gap_m=round(rear - front, 4), lateral_m=round(dot2(other.location - pose.location, right), 4),
                speed_kmh=round(ego_state.get_velocity().length() * 3.6, 4),
                actor_speed_kmh=round(target.get_velocity().length() * 3.6, 4),
                actor_box=project_lead(pose.get_inverse_matrix(), vertices),
                cross_offset_m=round(cross, 4), actor_travel_m=round(distance, 4),
                ego_travel_m=round(dot2(pose.location - origin.location, origin.get_forward_vector()), 4),
                actor_x_m=other.location.x, actor_y_m=other.location.y, actor_z_m=other.location.z)


def spawn(carla, world, case):
    road_map = world.get_map()
    if road_map.name.rsplit('/', 1)[-1] != 'Town10HD_Opt':
        raise RuntimeError('Expected Town10HD_Opt')
    ego, = [v for v in world.get_actors().filter('vehicle.*') if v.attributes.get('role_name') == 'ruralav_ego']
    origin = ego.get_transform()
    point = road_map.get_spawn_points()[152]
    if (math.hypot(origin.location.x - point.location.x, origin.location.y - point.location.y) > 1.
            or dot2(origin.get_forward_vector(), point.get_forward_vector()) < .99
            or ego.get_velocity().length() >= .1):
        raise RuntimeError('Expected a stationary ego at spawn 152')
    pedestrian = case == 'crossing'
    lane, = road_map.get_waypoint(origin.location).next(26. if pedestrian else 19.)
    centre = lane.transform
    if lane.is_junction or dot2(centre.get_forward_vector(), origin.get_forward_vector()) < .99:
        raise RuntimeError('Expected a straight lane before the junction')
    blueprint = world.get_blueprint_library().find('walker.pedestrian.0001' if pedestrian
                                                   else 'vehicle.lincoln.mkz_2020')
    if blueprint.has_attribute('role_name'):
        blueprint.set_attribute('role_name', 'ruralav_test_' + case)
    if pedestrian:
        if blueprint.has_attribute('is_invincible'):
            blueprint.set_attribute('is_invincible', 'false')
        p = centre.location + centre.get_right_vector() * START_OFFSET_M
        location = carla.Location(x=p.x, y=p.y, z=p.z + 1.15)
        pose = carla.Transform(location, carla.Rotation(yaw=centre.rotation.yaw + 90.))
    else:
        p = centre.location
        pose = carla.Transform(carla.Location(x=p.x, y=p.y, z=p.z + .35), centre.rotation)
    return ego, origin, centre, world.spawn_actor(blueprint, pose)


def run(carla, world, case, folder):
    folder.mkdir(exist_ok=True, parents=True)
    stop, removed = folder / 'remove_actor', folder / 'actor_removed.json'
    if stop.exists() or removed.exists():
        raise RuntimeError('Stale test marker, use a fresh output directory')
    with (folder / 'interaction.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
        ego, origin, centre, actor = spawn(carla, world, case)
        try:
            right = centre.get_right_vector()
            sequence = Sequence(case)
            actor.apply_control(command(carla, dict(case=case, phase='waiting', actor_speed_kmh=0.), right))
            time.sleep(1.)  # Let the fixture settle on the road before reporting readiness.
            deadline = time.monotonic() + 300.
            previous = -1
            while not stop.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Interaction timed out')
                snapshot = world.get_snapshot()
                if snapshot.frame < previous:
                    raise RuntimeError('CARLA world restarted')
                if snapshot.frame > previous:
                    row = measurement(snapshot, ego, actor, origin, centre, case, time.time())
                    row['phase'] = sequence.advance(row)
                    move = command(carla, row, right)
                    if case == 'moving_lead':
                        row.update(actor_throttle=move.throttle, actor_brake=move.brake)
                    else:
                        row.update(walk_target_mps=move.speed)
                    actor.apply_control(move)
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    previous = snapshot.frame
                time.sleep(.06)
        finally:
            actor_id = actor.id
            if not actor.destroy():
                raise RuntimeError('Unable to remove traffic fixture')
            removed.write_text(json.dumps(dict(wall=time.time(), case=case, actor_id=actor_id)), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute():
        parser.error('Use an absolute output directory')
    root = Path(os.environ.get('RURALAV_CARLA_ROOT', 'E:/CARLA_0.9.16'))
    sys.path.insert(0, str(root / 'PythonAPI/site-packages'))
    import carla

    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(5.)
    run(carla, client.get_world(), args.case, args.output)


if __name__ == '__main__':
    main()
