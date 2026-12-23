"""Lane signals and off-road parking from the local CARLA scene."""
import logging
import math
import struct
from itertools import islice

from .carla_route import MAX_ROUTE_GAP_M

log = logging.getLogger(__name__)


class LaneSignals:
    COLORS = ('none', 'red', 'yellow', 'green', 'unknown')

    def __init__(self, world, vehicle):
        self.vehicle = vehicle
        box = getattr(vehicle, 'bounding_box', None)
        self.front = (getattr(getattr(box, 'location', None), 'x', math.nan)
                      + getattr(getattr(box, 'extent', None), 'x', math.nan))
        self.stops = {}
        if not hasattr(world, 'get_actors'):
            return
        for light in world.get_actors().filter('traffic.traffic_light*'):
            for stop in light.get_stop_waypoints():
                self.stops.setdefault((stop.road_id, stop.lane_id), []).append((stop, light))

    def _route_stops(self, lane, plan):
        """Interpolate only stops crossed by this continuous planner prefix."""
        candidates = []
        exit_distance = math.inf
        current = lane.road_id, lane.lane_id
        previous = lane
        origin = lane.transform.location
        length = 0.
        for index, (wp, _) in enumerate(islice(plan, 64)):
            if not hasattr(wp, 'transform'):
                break
            point = wp.transform.location
            dx, dy = point.x - origin.x, point.y - origin.y
            step = math.hypot(dx, dy, getattr(point, 'z', 0.) - getattr(origin, 'z', 0.))
            # LocalPlanner removes points within 3 + .27 * speed (m/s) of the car.
            # Only the first hop may span this gap, and must stay in front of us.
            if not step <= (8. if index == 0 else MAX_ROUTE_GAP_M):
                break
            if index == 0:
                angle = math.radians(lane.transform.rotation.yaw)
                if (dx * math.cos(angle) + dy * math.sin(angle) < -.1 or
                        abs(dx * math.sin(angle) - dy * math.cos(angle)) > 2.):
                    break
            if length > 64. + self.front:
                break
            # Blended lane changes carry geometry only. Never infer their lane ID.
            key = getattr(wp, 'road_id', None), getattr(wp, 'lane_id', None)
            if key[1] and key != current:
                exit_distance = min(exit_distance, length + step)
            stops = self.stops.get(key, ()) if key != current else ()
            for stop, light in stops:
                if (wp.is_junction or not wp.lane_id or not getattr(light, 'id', None) or
                        getattr(stop, 'section_id', 0) != getattr(wp, 'section_id', 0)):
                    continue
                sign = -1. if wp.lane_id > 0 else 1.
                back = (wp.s - stop.s) * sign
                if (getattr(previous, 'road_id', None), getattr(previous, 'lane_id', None)) == key:
                    span = (wp.s - previous.s) * sign
                    # Include the end of each segment once, even for exact samples.
                    if not 0. <= back < span:
                        continue
                    back = step * back / span
                elif not 0. <= back <= step:
                    continue
                elif hasattr(stop, 'transform'):
                    # A clipped queue may begin just past a stop on the next road.
                    line = stop.transform.location
                    if abs(math.hypot(line.x-point.x, line.y-point.y) - back) > .5:
                        continue
                distance = length + step - back
                if 0. <= distance <= 64. + self.front:
                    candidates.append((distance, light))
            length += step
            previous, origin = wp, point
        return exit_distance, candidates

    def read(self, lane, plan=()):
        if lane is None or not self.stops:
            return None
        # CARLA's vehicle trigger can still be empty a few metres before the stop line.
        # OpenDRIVE positive lanes travel toward decreasing s.
        light = None
        distance = 0.
        valid_front = 0. < self.front < 8. and lane.lane_id != 0
        measured = not lane.is_junction and valid_front
        exit_distance, upcoming = math.inf, ()
        if plan and valid_front and hasattr(lane, 'transform'):
            exit_distance, upcoming = self._route_stops(lane, plan)
        candidates = []
        for stop, candidate in self.stops.get((lane.road_id, lane.lane_id), ()):
            ahead = lane.s - stop.s if lane.lane_id > 0 else stop.s - lane.s
            # The signal can be managed a full block away. Start the controlled
            # approach early, while retaining the exact lane and stop waypoint.
            limit = 64. + self.front if measured and getattr(candidate, 'id', None) else 12.
            if 0 <= ahead <= min(limit, exit_distance):
                candidates.append((ahead, candidate))
        if not candidates and not lane.is_junction:
            # CARLA 0.9.16 exposes the last tick's trigger bit without actor lookup.
            # A local trigger takes precedence over an upcoming route signal.
            try:
                active = self.vehicle.is_at_traffic_light()
            except (AttributeError, RuntimeError):
                active = None
            if active is not False:
                light = self.vehicle.get_traffic_light()
                if light is None and active is True:
                    return 'unknown', 0.
        if not candidates and light is None and upcoming:
            candidates = upcoming
            measured = True
        if candidates:
            # A green light on the adjacent lane must not mask the red for our
            # lane. Within the same lane choose the nearest actual stop point.
            distance, light = min(candidates, key=lambda item: item[0])
            nearby = {id(candidate): candidate for ahead, candidate in candidates if ahead - distance <= .25}
            colors = {str(item.get_state()).lower() for item in nearby.values()}
            state = colors.pop() if len(colors) == 1 else 'unknown'
        elif light is not None:
            state = str(light.get_state()).lower()
            measured = False
        else:
            return 'none', 0.
        if state not in self.COLORS:
            state = 'unknown'
        if state == 'none':
            return 'none', 0.
        if measured and getattr(light, 'id', None):
            # A matched lane stop carries the actor ID, including for green releases.
            return state, max(0., distance-self.front), light.id
        if state == 'unknown':
            # An unknown state from the trigger volume is not an unrestricted road.
            return state, 0.
        if distance > 12.:
            return 'none', 0.
        return state, distance

    @classmethod
    def annotate(cls, jpeg, signal):
        if signal is None:
            return jpeg
        state, distance = signal[:2]
        # The current camera client only accepts red/yellow/unknown in LAMP-2.
        tag = b'CARLA-LAMP-2' if len(signal) == 3 and state != 'green' else b'CARLA-LAMP-1'
        marker = tag + struct.pack('>BH', cls.COLORS.index(state), round(100 * distance))
        return jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(marker) + 2) + marker + jpeg[2:]


def _project(vertices, matrix, focal, width, height):
    # CARLA orders cuboid corners by the signs of x, y and z. Clip each edge
    # against the horizontal field of view before dividing by camera depth.
    corners = [tuple(row[0]*p.x + row[1]*p.y + row[2]*p.z + row[3] for row in matrix[:3])
               for p in vertices]
    half_slope = width / (2 * focal)
    points = [p for p in corners if abs(p[1]) <= half_slope * p[0]]
    for index, start in enumerate(corners):
        for bit in (1, 2, 4):
            if index & bit:
                continue
            end = corners[index | bit]
            for slope in (-half_slope, half_slope):
                a = start[1] - slope * start[0]
                b = end[1] - slope * end[0]
                if a * b < 0:
                    fraction = a / (a - b)
                    points.append(tuple(s + fraction * (e - s) for s, e in zip(start, end)))
    pixels = [(width/2 + focal*y/x, height/2 - focal*z/x) for x, y, z in points if x > .05]
    if not pixels:
        return None
    us, vs = zip(*pixels)
    left, right = max(0, round(min(us))), min(width-1, round(max(us)))
    top, bottom = max(0, round(min(vs))), min(height-1, round(max(vs)))
    if right-left < 20 or bottom-top < 20 or left <= width/2 <= right:
        return None
    return left, top, right, bottom


class ParkedCars:
    def __init__(self, carla, world, road_map, vehicle, fov):
        self.world = world
        self.road_map = road_map
        self.vehicle_id = getattr(vehicle, 'id', None)
        self.focal_ratio = .5 / math.tan(math.radians(fov / 2))
        self.parked = []
        if not hasattr(world, 'get_environment_objects'):
            return
        try:
            # Environment objects are static meshes. Spawned traffic is never eligible.
            for kind, marker in (('Car', b'CARLA-PARK-1'), ('Motorcycle', b'CARLA-MOTO-1')):
                label = getattr(carla.CityObjectLabel, kind, None)
                if label is None:
                    continue
                for obj in world.get_environment_objects(label):
                    box = obj.bounding_box
                    vertices = box.get_world_vertices(carla.Transform())
                    if any(road_map.get_waypoint(p, project_to_road=False) for p in [box.location, *vertices]):
                        continue
                    self.parked.append((marker, box.location, vertices))
        except RuntimeError:
            log.exception('CARLA 停车位信息不可用，沿用视觉障碍物判断')
            self.parked.clear()

    def annotate(self, image, jpeg):
        if not self.parked:
            return jpeg
        try:
            boxes = self._visible_boxes(image)
        except RuntimeError:
            log.exception('CARLA 当前帧无法核实路边停车，沿用视觉障碍物判断')
            return jpeg
        if not boxes:
            return jpeg
        # A JPEG comment travels with its own image even when the player drops frames.
        for kind, projections in boxes.items():
            marker = kind + b''.join(struct.pack('>4H', *box) for box in projections)
            jpeg = jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(marker)+2) + marker + jpeg[2:]
        return jpeg

    def _visible_boxes(self, image):
        camera = image.transform
        position = camera.location
        lane = self.road_map.get_waypoint(position, project_to_road=False)
        if not lane or lane.is_junction or lane.transform.location.distance_2d(position) > .5:
            return {}
        if abs((lane.transform.rotation.yaw-camera.rotation.yaw+180) % 360-180) > 10:
            return {}
        matrix = camera.get_inverse_matrix()
        boxes = {}
        for marker, center, vertices in self.parked:
            if center.distance(position) > 20:
                continue
            box = _project(vertices, matrix, image.width*self.focal_ratio, image.width, image.height)
            if box:
                boxes.setdefault(marker, []).append(box)
        if boxes:
            actors = self.world.get_actors()
            for prefix in ('vehicle.', 'walker.', 'static.'):
                for actor in actors.filter(prefix+'*') if hasattr(actors, 'filter') else actors:
                    if (actor.id != self.vehicle_id and actor.type_id.startswith(prefix)
                            and actor.get_location().distance(position) < 30):
                        return {}
        return boxes
