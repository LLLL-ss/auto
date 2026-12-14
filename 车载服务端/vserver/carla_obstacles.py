"""Lane signals and off-road parking from the local CARLA scene."""
import logging
import math
import struct

log = logging.getLogger(__name__)


class LaneSignals:
    COLORS = ('none', 'red', 'yellow', 'green')

    def __init__(self, world, vehicle):
        self.vehicle = vehicle
        self.stops = {}
        if not hasattr(world, 'get_actors'):
            return
        for light in world.get_actors().filter('traffic.traffic_light*'):
            for stop in light.get_stop_waypoints():
                self.stops.setdefault((stop.road_id, stop.lane_id), []).append((stop.s, light))

    def read(self, lane):
        if lane is None or not self.stops:
            return None
        # CARLA's vehicle trigger can still be empty a few metres before the stop line.
        # OpenDRIVE positive lanes travel toward decreasing s.
        light = None
        distance = 0.
        for stop_s, candidate in self.stops.get((lane.road_id, lane.lane_id), ()):
            ahead = lane.s - stop_s if lane.lane_id > 0 else stop_s - lane.s
            if 0 <= ahead <= 12 and (light is None or ahead < distance):
                light, distance = candidate, ahead
        if light is None and not lane.is_junction:
            light = self.vehicle.get_traffic_light()
        if light is None:
            return 'none', 0.
        state = str(light.get_state()).lower()
        if state not in self.COLORS:
            return None
        return state, distance

    @classmethod
    def annotate(cls, jpeg, signal):
        if signal is None:
            return jpeg
        state, distance = signal
        marker = b'CARLA-LAMP-1' + struct.pack('>BH', cls.COLORS.index(state), round(100 * distance))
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
            for actor in self.world.get_actors():
                if actor.id != self.vehicle_id and actor.type_id.startswith(('vehicle.', 'walker.', 'static.')):
                    if actor.get_location().distance(position) < 30:
                        return {}
        return boxes
