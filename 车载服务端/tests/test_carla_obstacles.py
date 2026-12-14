from itertools import product
import math
from types import SimpleNamespace

import pytest

from vserver.carla_obstacles import LaneSignals, ParkedCars, _project


class Point:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

    def distance_2d(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance(self, other):
        return math.hypot(self.distance_2d(other), self.z - other.z)


def scene(lateral=3., kind='Car'):
    camera = SimpleNamespace(location=Point(0, 0, 1.35), rotation=SimpleNamespace(yaw=0),
                             get_inverse_matrix=lambda: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1.35]])
    image = SimpleNamespace(width=640, height=480, transform=camera)
    lane = SimpleNamespace(is_junction=False, transform=SimpleNamespace(location=Point(0, 0, 0),
                                                                        rotation=SimpleNamespace(yaw=0)))
    road_map = SimpleNamespace(get_waypoint=lambda p, project_to_road: lane if abs(p.y) < 1.75 else None)
    corners = [Point(x, y, z) for x, y, z in product((2, 7), (lateral-1, lateral+1), (0, 1.5))]
    box = SimpleNamespace(location=Point(4.5, lateral, .75), get_world_vertices=lambda transform: corners)
    carla = SimpleNamespace(CityObjectLabel=SimpleNamespace(Car='Car', Motorcycle='Motorcycle'), Transform=lambda: None)
    vehicle = SimpleNamespace(id=1, type_id='vehicle.lincoln')
    actors = [vehicle]
    world = SimpleNamespace(get_environment_objects=lambda label: [SimpleNamespace(bounding_box=box)] if label == kind else [],
                            get_actors=lambda: actors)
    return ParkedCars(carla, world, road_map, vehicle, 100), image, lane, actors


def test_only_offroad_static_motorcycles_without_nearby_actors_are_marked():
    jpeg = b'\xff\xd8\xff\xd9'
    cars, image, _, actors = scene(kind='Motorcycle')
    marked = cars.annotate(image, jpeg)
    assert b'CARLA-MOTO-1' in marked and b'CARLA-PARK-1' not in marked
    actors.append(SimpleNamespace(id=2, type_id='walker.pedestrian.0001', get_location=lambda: Point(3, 2, 0)))
    assert cars.annotate(image, jpeg) == jpeg
    cars, image, _, _ = scene(lateral=2., kind='Motorcycle')
    assert cars.annotate(image, jpeg) == jpeg


def test_only_car_completely_outside_the_lane_can_receive_a_parked_marker():
    jpeg = b'\xff\xd8\xff\xd9'
    cars, image, lane, _ = scene()
    assert b'CARLA-PARK-1' in cars.annotate(image, jpeg)
    lane.is_junction = True
    assert cars.annotate(image, jpeg) == jpeg
    lane.is_junction = False
    lane.transform.rotation.yaw = 20
    assert cars.annotate(image, jpeg) == jpeg
    overlapping, image, _, _ = scene(lateral=2.)
    assert overlapping.annotate(image, jpeg) == jpeg


def test_box_for_car_passing_out_of_view_is_clipped_to_horizontal_camera_frustum():
    vertices = [Point(x, y, z) for x, y, z in product((-.2, 4), (2, 4), (-1, .5))]
    matrix = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    assert _project(vertices, matrix, 320, 640, 480) == (480, 160, 639, 400)


@pytest.mark.parametrize('type_id', ['vehicle.lincoln', 'walker.pedestrian.0001', 'static.prop.barrel'])
def test_nearby_obstacles_prevent_parked_car_disambiguation(type_id):
    cars, image, _, actors = scene()
    actors.append(SimpleNamespace(id=2, type_id=type_id, get_location=lambda: Point(10, 1, 0)))
    jpeg = b'\xff\xd8\xff\xd9'
    assert cars.annotate(image, jpeg) == jpeg


def test_light_belongs_to_ego_lane_and_is_current_even_before_entering_the_trigger():
    stop = SimpleNamespace(road_id=20, lane_id=4, s=4.8)
    lane = SimpleNamespace(road_id=20, lane_id=4, s=13., is_junction=False)
    light = SimpleNamespace(get_stop_waypoints=lambda: [stop], get_state=lambda: 'Red')
    world = SimpleNamespace(get_actors=lambda: SimpleNamespace(filter=lambda kind: [light]))
    vehicle = SimpleNamespace(get_traffic_light=lambda: None)
    signals = LaneSignals(world, vehicle)
    state, distance = signals.read(lane)
    assert state == 'red' and distance == pytest.approx(8.2)
    light.get_state = lambda: 'Yellow'
    assert signals.read(lane)[0] == 'yellow'
    light.get_state = lambda: 'Green'
    assert signals.read(lane)[0] == 'green'
    lane.s = 4.
    assert signals.read(lane) == ('none', 0.)
    lane.lane_id = 5
    lane.s = 13.
    assert signals.read(lane) == ('none', 0.)
    vehicle.get_traffic_light = lambda: light
    assert signals.read(lane) == ('green', 0.)
    assert signals.read(None) is None
