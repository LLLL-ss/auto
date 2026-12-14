"""Scoped CARLA traffic for an existing asynchronous simulation.

The seed controls local choices. Navigation mesh samples and the shared
Traffic Manager keep their own random state. Call close() in a finally block.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random


DEFAULT_VEHICLES = 16  # Background traffic only, excludes the ego car.
DEFAULT_WALKERS = 24


def add_traffic_counts(parser):
    parser.add_argument('--vehicles', type=int, default=DEFAULT_VEHICLES, help='背景车辆数，默认 %(default)s')
    parser.add_argument('--walkers', type=int, default=DEFAULT_WALKERS, help='行人数，默认 %(default)s')


def require_counts(sample, vehicles, walkers):
    if (sample['vehicles'], sample['walkers']) != (vehicles, walkers):
        raise RuntimeError(f"背景交通数量不符，实际生成 {sample['vehicles']}/{vehicles} 辆车、"
                           f"{sample['walkers']}/{walkers} 名行人。请检查出生点或降低指定数量。")


@dataclass
class _Walk:
    controller: object
    goal: tuple[float, float]
    anchor: tuple[float, float] | None = None
    last_move: float = 0.
    retry_at: float = 0.


def _xy(point):
    return point.x, point.y


def _rank(pose, point):
    """Prefer nearby spawn points in the forward camera's field of view."""
    dx, dy = point.x - pose.location.x, point.y - pose.location.y
    axis = pose.get_forward_vector()
    forward = dx * axis.x + dy * axis.y
    lateral = abs(dx * axis.y - dy * axis.x)
    return math.hypot(dx, dy) + (0. if forward > 3. and lateral < forward - 2. else 45.)


class AmbientTraffic:
    def __init__(self, client, world, ego, *, vehicles, walkers, seed, api=None, defer_cars=False):
        if any(type(n) is not int or n < 0 for n in (vehicles, walkers)):
            raise ValueError('Traffic counts must be non-negative integers')
        self.client, self.world, self.ego = client, world, ego
        self.api, self.defer_cars = api, defer_cars
        self._pending_cars = []
        self._paths = {}
        self.requested = {'vehicle': vehicles, 'walker': walkers}
        self.random = random.Random(seed)
        self.warnings = []
        self._owned = {}
        self._tracks = {}
        self._started = self._closed = False
        self._tm = None
        self._frame = -1
        self._sim_s = -1.
        self._walks = {}
        self._nav_points = deque(maxlen=max(96, walkers * 12))
        self._next_goal_s = self._next_query_s = 0.

    def _spawn(self, kind, blueprint, pose, parent=None):
        actor = self.world.try_spawn_actor(blueprint, pose, attach_to=parent)
        if actor is not None:
            self._owned[actor.id] = (kind, actor)
            if kind != 'controller':
                self._tracks[actor.id] = dict(id=actor.id, kind=kind, type_id=actor.type_id,
                                              x=None, y=None, z=None, speed_mps=0., speed_kmh=0.,
                                              distance_m=0., alive=False)
        return actor

    def _cars(self, library, pose, count):
        choices = sorted((bp for bp in library.filter('vehicle.*')
                          if bp.has_attribute('base_type') and bp.get_attribute('base_type') == 'car'),
                         key=lambda bp: bp.id)
        if not choices:
            self.warnings.append('No passenger car blueprints')
            return
        road = self.world.get_map()
        points = list(road.get_spawn_points())
        if not points:
            # A map loaded from OpenDRIVE may have lane geometry but no spawn markers.
            for lane in road.generate_waypoints(12.):
                if not lane.is_junction:
                    transform = lane.transform
                    transform.location.z += .35
                    points.append(transform)
        self.random.shuffle(points)
        points.sort(key=lambda p: _rank(pose, p.location))
        occupied = []
        for point in points:
            loc = point.location
            if math.dist(_xy(loc), _xy(pose.location)) < 16.:
                continue
            if any(math.dist(_xy(loc), other) < 9. for other in occupied):
                continue
            lane = road.get_waypoint(loc, project_to_road=False)
            if lane is None or lane.is_junction:
                continue
            bp = self.random.choice(choices)
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', 'ruralav_ambient')
            if bp.has_attribute('color'):
                colors = bp.get_attribute('color').recommended_values
                if colors:
                    bp.set_attribute('color', self.random.choice(colors))
            if self._tm is None:
                self._tm = self.client.get_trafficmanager(8000)
            car = self._spawn('vehicle', bp, point)
            if car is None:
                continue
            self._pending_cars.append(car)
            if self.defer_cars:
                car.apply_control(self.api.VehicleControl(brake=1.))
            else:
                self.release_cars()
            occupied.append(_xy(loc))
            if len(occupied) == count:
                return

    def release_cars(self):
        while self._pending_cars:
            car = self._pending_cars.pop(0)
            car.set_autopilot(True, self._tm.get_port())
            self._tm.distance_to_leading_vehicle(car, 3.)
            self._tm.vehicle_percentage_speed_difference(car, self.random.uniform(8., 22.))
            self._tm.update_vehicle_lights(car, True)

    def _clear_path(self, point):
        # Reject a crossing or overlapping strip, even if spawn points are far
        # apart. Two head-on walkers can push one another off the pavement.
        for path in self._paths.values():
            x, y = path['back']
            dx, dy = path['goal'][0] - x, path['goal'][1] - y
            t = ((point.x - x) * dx + (point.y - y) * dy) / (dx * dx + dy * dy)
            t = min(1., max(0., t))
            if math.hypot(point.x - x - t * dx, point.y - y - t * dy) < 1.55:
                return False
        return True

    def _sidewalk_end(self, road, loc):
        """Pick a straight walkable strip. Never bridge junctions or road lanes."""
        api = self.api
        def sidewalk(point):
            w = road.get_waypoint(point, False, api.LaneType.Sidewalk)
            return w if w and not w.is_junction and w.lane_width >= 1.5 else None
        start = sidewalk(loc)
        if not start or not self._clear_path(loc):
            return None
        axis = start.transform.get_forward_vector()
        sign = self.random.choice([-1., 1.])
        for direction in (sign, -sign):
            end = None
            for i in range(1, 57):
                d = direction * i / 2.
                point = api.Location(x=loc.x+axis.x*d, y=loc.y+axis.y*d, z=loc.z)
                w = sidewalk(point)
                if (w is None or (w.road_id, w.lane_id) != (start.road_id, start.lane_id)
                        or math.dist(_xy(w.transform.location), _xy(point)) > w.lane_width/2.-.45
                        or not self._clear_path(point)):
                    break
                end = point
            if end and math.dist(_xy(end), _xy(loc)) >= 10.:
                return _xy(end)
        return None

    def _patrol(self, now):
        for key, path in self._paths.items():
            row = self._tracks[key]
            if not row['alive']:
                continue
            position = row['x'], row['y']
            if math.dist(position, path['anchor']) > .25:
                path.update(anchor=position, since=now)
            stalled = now - path['since'] > 2.
            if math.dist(position, path['goal']) < .65 or stalled:
                path['goal'], path['back'] = path['back'], path['goal']
                path.update(anchor=position, since=now)
                row['retargets'] += 1
                row['stall_retargets'] += int(stalled)
            dx, dy = path['goal'][0]-position[0], path['goal'][1]-position[1]
            norm = max(.01, math.hypot(dx, dy))
            direction = self.api.Vector3D(x=dx/norm, y=dy/norm, z=0.)
            self._owned[key][1].apply_control(self.api.WalkerControl(direction=direction, speed=path['speed']))

    def _walkers(self, library, pose, count):
        choices = sorted(library.filter('walker.pedestrian.*'), key=lambda bp: bp.id)
        if not choices:
            self.warnings.append('No pedestrian blueprints')
            return []
        # A missing navmesh can return None on every call. Never poll indefinitely.
        points = []
        for attempt in range(max(96, count * 12)):
            if not points and attempt == 8:
                break
            try:
                loc = self.world.get_random_location_from_navigation()
            except RuntimeError as error:
                self.warnings.append(f'Navigation query failed ({error})')
                break
            if loc is not None and math.dist(_xy(loc), _xy(pose.location)) >= 8.:
                points.append(loc)
        if len(points) < 2:
            self.warnings.append('Insufficient pedestrian navigation points')
            return []
        controller_bp = library.find('controller.ai.walker')
        road = self.world.get_map() if self.api else None
        points.sort(key=lambda p: _rank(pose, p))
        occupied, pending = [], []
        tried = set()
        for loc in points:
            if _xy(loc) in tried or any(math.dist(_xy(loc), other) < 2. for other in occupied):
                continue
            tried.add(_xy(loc))
            destinations = [p for p in points if 18. <= math.dist(_xy(loc), _xy(p)) <= 110.]
            if not destinations:
                continue
            bp = self.random.choice(choices)
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            if self.api:
                goal = self._sidewalk_end(road, loc)
                if goal is None:
                    continue
                walker = self._spawn('walker', bp, type(pose)(loc))
                if walker is None:
                    continue
                self._paths[walker.id] = dict(goal=goal, back=_xy(loc), anchor=_xy(loc),
                                               speed=self.random.uniform(1.15, 1.6), since=self.world.get_snapshot().timestamp.elapsed_seconds)
                self._tracks[walker.id].update(retargets=0, stall_retargets=0)
                occupied.append(_xy(loc))
                if len(occupied) == count:
                    break
                continue
            # Reuse the host's CARLA Transform class without importing a second wheel.
            walker = self._spawn('walker', bp, type(pose)(loc))
            if walker is None:
                continue
            controller = self._spawn('controller', controller_bp, type(pose)(), walker)
            if controller is None:
                if not self._remove(walker.id):
                    raise RuntimeError(f'Could not remove uncontrolled pedestrian {walker.id}')
                continue
            pending.append((walker.id, controller, self.random.choice(destinations)))
            occupied.append(_xy(loc))
            if len(pending) == count:
                break
        self._nav_points.extend(points)
        return pending

    def _next_destination(self, position, previous, now):
        def usable(p):
            return (18. <= math.dist(position, _xy(p)) <= 110.
                    and math.dist(previous, _xy(p)) >= 8.)

        options = [p for p in self._nav_points if usable(p)]
        if options:
            return self.random.choice(options)
        # Sparse navmesh. Share the query budget across all walkers in the instance.
        if now >= self._next_query_s:
            self._next_query_s = now + 15.
            for _ in range(4):
                point = self.world.get_random_location_from_navigation()
                if point is not None and usable(point):
                    self._nav_points.append(point)
                    return point
        return None

    def _continue_walks(self, now):
        """Retarget one ready pedestrian at a time, using only simulation time."""
        # Requests with the longest wait go first, including when more than 30
        # pedestrians have stalled and the command budget spans a retry interval.
        for walker_id, walk in sorted(self._walks.items(), key=lambda pair: pair[1].retry_at):
            row = self._tracks[walker_id]
            if not row['alive']:
                walk.anchor = None
                continue
            position = (row['x'], row['y'])
            if walk.anchor is None or math.dist(position, walk.anchor) >= .5:
                walk.anchor, walk.last_move = position, now
            arrived = math.dist(position, walk.goal) <= 1.5
            if not arrived and now - walk.last_move < 15.:
                continue
            if now < max(walk.retry_at, self._next_goal_s):
                continue
            self._next_goal_s = now + .5
            walk.retry_at = now + 15.
            try:
                destination = self._next_destination(position, walk.goal, now)
                if destination is None:
                    continue
                walk.controller.go_to_location(destination)
            except RuntimeError as error:
                warning = f'Walker {walker_id} navigation retry failed ({error})'
                if warning not in self.warnings:
                    self.warnings.append(warning)
                continue
            walk.goal = _xy(destination)
            walk.anchor, walk.last_move = position, now
            walk.retry_at = now + 3.
            row['retargets'] += 1
            row['stall_retargets'] += int(not arrived)

    def start(self):
        """Start once and return the first observation, reporting any shortfall."""
        if self._started or self._closed:
            raise RuntimeError('Create a fresh traffic instance for each run')
        self._started = True
        try:
            pose = self.ego.get_transform()
            library = self.world.get_blueprint_library()
            if self.requested['vehicle']:
                self._cars(library, pose, self.requested['vehicle'])
            pending = self._walkers(library, pose, self.requested['walker']) if self.requested['walker'] else []
            if self._owned:
                # Wait for the existing host to advance physics and publish the new actors.
                self.world.wait_for_tick(5.)
            for walker_id, controller, destination in pending:
                controller.start()
                controller.go_to_location(destination)
                controller.set_max_speed(self.random.uniform(1.15, 1.6))
                self._walks[walker_id] = _Walk(controller, _xy(destination))
                self._tracks[walker_id].update(retargets=0, stall_retargets=0)
            for kind, requested in self.requested.items():
                actual = sum(row['kind'] == kind for row in self._tracks.values())
                if actual < requested:
                    self.warnings.append(f'Spawned {actual}/{requested} {kind}s')
            return self.sample()
        except BaseException:
            self.close()
            raise

    def next_snapshot(self):
        """Service this client's walker navigation on every asynchronous tick."""
        if not self._started or self._closed:
            raise RuntimeError('Traffic is inactive')
        return self.world.wait_for_tick(5.)

    def close_and_verify(self):
        """Wait for destruction to appear in a fresh world snapshot."""
        owned = set(self._owned)
        self.close()
        if not owned:
            return []
        for _ in range(8):
            snapshot = self.world.wait_for_tick(2.)
            remaining = {key for key in owned if snapshot.find(key) is not None}
            if not remaining:
                break
        # An actor already removed by the server can reject destroy(). Only
        # the fresh snapshot proves which IDs are still present. Lost actors
        # during playback are scored separately in the observation logs.
        return sorted(remaining)

    def sample(self, snapshot=None):
        """Read one world snapshot. Distances are sampled horizontal path lengths."""
        if not self._started or self._closed:
            raise RuntimeError('Traffic is inactive')
        try:
            if snapshot is None:
                snapshot = self.world.get_snapshot()
            now = snapshot.timestamp.elapsed_seconds
            if snapshot.frame < self._frame or not math.isfinite(now) or now < self._sim_s:
                raise RuntimeError('Invalid CARLA simulation clock')
            if snapshot.frame > self._frame:
                for actor_id, row in self._tracks.items():
                    state = snapshot.find(actor_id)
                    if state is None:
                        row.update(alive=False, speed_mps=0., speed_kmh=0.)
                        continue
                    loc = state.get_transform().location
                    speed = math.hypot(*_xy(state.get_velocity()))
                    if not all(math.isfinite(n) for n in (loc.x, loc.y, loc.z, speed)):
                        raise ValueError(f'Invalid motion for actor {actor_id}')
                    if row['alive']:
                        row['distance_m'] += math.hypot(loc.x - row['x'], loc.y - row['y'])
                    row.update(alive=True, x=loc.x, y=loc.y, z=loc.z, speed_mps=speed, speed_kmh=speed * 3.6)
                if now > self._sim_s:
                    self._patrol(now)
                    self._continue_walks(now)
                self._frame, self._sim_s = snapshot.frame, now
            report = dict(frame=self._frame, sim_s=self._sim_s,
                          walker_retargets=sum(row.get('retargets', 0) for row in self._tracks.values()),
                          actors=[row.copy() for row in self._tracks.values()],
                          warnings=self.warnings.copy())
            for kind in self.requested:
                rows = [row for row in report['actors'] if row['kind'] == kind]
                report[kind + 's'] = sum(row['alive'] for row in rows)
                report['moving_' + kind + 's'] = sum(row['speed_mps'] > .1 for row in rows)
                report[kind + '_distance_m'] = sum(row['distance_m'] for row in rows)
            return report
        except BaseException:
            self.close()
            raise

    def _remove(self, actor_id):
        kind, actor = self._owned[actor_id]
        try:
            if kind == 'controller':
                actor.stop()
            elif kind == 'vehicle':
                actor.set_autopilot(False, self._tm.get_port())
        except Exception as error:
            self.warnings.append(f'Could not stop {actor_id} ({error})')
        try:
            if not actor.destroy() and actor.is_alive:
                return False
        except Exception as error:
            self.warnings.append(f'Could not destroy {actor_id} ({error})')
            return False
        del self._owned[actor_id]
        self._tracks.pop(actor_id, None)
        self._walks.pop(actor_id, None)
        self._paths.pop(actor_id, None)
        return True

    def close(self):
        """Stop controllers first. Retry failed removals and return unresolved IDs."""
        self._closed = True
        for _ in range(2):
            for kind in ('controller', 'walker', 'vehicle'):
                for actor_id, (actor_kind, _) in list(self._owned.items()):
                    if kind == actor_kind:
                        self._remove(actor_id)
        return list(self._owned)
