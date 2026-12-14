from dataclasses import replace
import struct

import cv2
import numpy as np
import pytest

from ruralav.carla_camera import decode_frame, driving_obstacles, lane_signal
from ruralav.config import load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal


def annotated_image(box, kind=b'CARLA-PARK-1'):
    jpeg = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    marker = kind + struct.pack('>4H', *box)
    annotated = jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(marker) + 2) + marker + jpeg[2:]
    return decode_frame(np.frombuffer(annotated, np.uint8))


def test_parked_motorcycle_rear_silhouette_fills_less_than_half_its_cuboid():
    # Run 19, camera frame 135264. Empty space on both sides of the handlebars.
    image = annotated_image((497, 242, 604, 368), b'CARLA-MOTO-1')
    bike = Obstacle(None, 'motorcycle', .82, (510.75, 248.375, 573., 349.5), in_corridor=True)
    keep = [replace(bike, box=(462, 246, 524, 348)), replace(bike, box=(520, 272, 581, 331)),
            replace(bike, box=(497, 244, 544, 351)), replace(bike, observation_age_s=.2),
            replace(bike, detector_box=(310, 251, 564, 355)), replace(bike, cls='bicycle')]
    assert driving_obstacles(image, [bike, *keep]) == keep
    rider = Obstacle(2, 'person', .91, (509, 179, 568, 318))
    assert driving_obstacles(image, [bike, rider]) == [bike, rider]
    assert driving_obstacles(np.asarray(image), [bike]) == [bike]


@pytest.mark.parametrize('projection, measured, tracked', [
    ((403, 123, 639, 478), (415.5, 155.25, 639.5, 436.75), (312.89, 162.10, 639, 400.54)),
    ((465, 122, 639, 479), (496.25, 237.125, 640, 409), (453.08, 230.68, 639, 398.11)),
])
def test_near_edge_parked_car_requires_current_frame_projection_and_detector(projection, measured, tracked):
    # Passing a red SUV at 135584 and 135612, the smoothed track is late.
    image = annotated_image(projection)
    car = Obstacle(11, 'car', .86, tracked, detector_box=measured, in_corridor=True)
    keep = [replace(car, detector_box=(310, 160, 639, 400)), replace(car, box=(150, 231, 395, 398)),
            replace(car, detection_source='optical_flow'), replace(car, observation_age_s=.3),
            replace(car, detector_box=(548, 240, 639, 351))]
    assert driving_obstacles(image, [car, *keep]) == keep
    assert driving_obstacles(np.asarray(image), [car]) == [car]


def test_parked_motorcycle_in_run14_must_match_this_frame_and_class():
    # Town10HD_Opt frame 297577. The map cuboid and detector box are intentionally unequal.
    projection = (526, 243, 639, 402)
    image = annotated_image(projection, b'CARLA-MOTO-1')
    motorcycle = Obstacle(None, 'motorcycle', .82, (532, 245, 618, 368), in_corridor=True)
    assert image.carla_parked_motorcycles == (projection,) and not image.carla_parked_boxes
    assert driving_obstacles(image, [motorcycle]) == []
    assert driving_obstacles(annotated_image(projection), [motorcycle]) == [motorcycle]
    assert driving_obstacles(np.asarray(image), [motorcycle]) == [motorcycle]
    crossing = (306, 244, 559, 421)
    keep = [replace(motorcycle, cls='bicycle'), replace(motorcycle, cls='car'),
            replace(motorcycle, detection_source='optical_flow'), replace(motorcycle, observation_age_s=.2),
            replace(motorcycle, classification_source='track_hold'), replace(motorcycle, detector_box=crossing),
            replace(motorcycle, box=crossing, detector_box=motorcycle.box),
            replace(motorcycle, box=(540, 245, 575, 300))]
    assert driving_obstacles(image, [motorcycle, *keep]) == keep
    for cls in ('person', 'rider'):
        rider = Obstacle(1, cls, .9, (541, 165, 600, 320))
        assert driving_obstacles(image, [motorcycle, rider]) == [motorcycle, rider]


@pytest.mark.parametrize('vehicle_class', ['car', 'truck'])
def test_same_frame_parked_car_is_excluded_only_from_the_carla_driving_advice(vehicle_class):
    image = annotated_image((344, 208, 639, 431))
    parked = Obstacle(1, vehicle_class, .85, (338, 226, 639, 373), in_corridor=True)
    moving = Obstacle(2, 'car', .89, (201, 227, 442, 381), in_corridor=True)
    person = Obstacle(3, 'person', .76, parked.box, in_corridor=True)
    other = Obstacle(4, 'car', .8, (406, 261, 478, 310), in_corridor=True)
    obstacles = [parked, moving, person, other]
    assert driving_obstacles(image, obstacles) == [moving, person, other]
    assert len(obstacles) == 4 and parked.in_corridor
    plain_image = decode_frame(cv2.imencode('.jpg', image)[1])
    assert driving_obstacles(plain_image, obstacles) == obstacles


def test_missing_video_packet_drops_frame_without_crashing_capture_thread():
    assert decode_frame(np.empty((1, 0), np.uint8)) is None


def test_parked_car_uses_current_measurement_when_tracker_lags_at_the_image_edge():
    image = annotated_image((445, 186, 639, 412))
    lagging = (360, 209, 639, 379)
    observed = (455, 204, 639, 386)
    parked = Obstacle(1, 'truck', .85, lagging, detector_box=observed)
    entering = Obstacle(2, 'car', .85, observed, detector_box=(292, 200, 639, 400))
    stale = Obstacle(3, 'car', .85, lagging, detector_box=observed, detection_source='optical_flow')
    assert driving_obstacles(image, [parked, entering, stale]) == [entering, stale]


@pytest.mark.parametrize('projection, observed, tracked', [
    ((443, 210, 639, 466), (473, 260, 639, 409), (374, 249, 639, 408)),
    ((460, 169, 639, 460), (481, 244, 640, 401), (480, 245, 639, 401)),
    ((474, 243, 639, 434), (484, 271, 640, 364), (483, 271, 639, 364)),
])
def test_clipped_side_view_of_parked_car_has_empty_space_above_and_below(projection, observed, tracked):
    image = annotated_image(projection)
    parked = Obstacle(1, 'car', .8, tracked, detector_box=observed, in_corridor=True)
    small = Obstacle(2, 'car', .8, (545, 240, 639, 335))
    crossing = Obstacle(3, 'car', .8, (305, 235, 639, 420))
    inset = Obstacle(4, 'car', .8, (480, 255, 609, 359))
    assert driving_obstacles(image, [parked, small, crossing, inset]) == [small, crossing, inset]


def test_edge_clipped_parked_car_tracker_can_expand_over_image_center():
    image = annotated_image((408, 240, 639, 430))
    observed = (413, 241, 639, 394)
    parked = Obstacle(1, 'truck', .75, (319, 241, 639, 380), detector_box=observed)
    centered = Obstacle(2, 'car', .9, (180, 241, 460, 390), detector_box=observed)
    crossing = Obstacle(3, 'car', .9, parked.box, detector_box=(319, 241, 639, 394))
    assert driving_obstacles(image, [parked, centered, crossing]) == [centered, crossing]


@pytest.mark.parametrize('source', ['detector', 'optical_flow'])
def test_parked_wheel_duplicate_needs_same_frame_car_and_matching_edge(source):
    image = annotated_image((369, 220, 639, 479))
    parked = Obstacle(1, 'car', .92, (282, 220, 639, 454), detector_box=(381, 229, 639, 474))
    wheel = Obstacle(2, 'bicycle', .44, (568, 347, 639, 474), detection_source=source)
    person = Obstacle(3, 'person', .8, wheel.box)
    rider = Obstacle(4, 'bicycle', .8, (569, 242, 639, 474))
    other = Obstacle(5, 'bicycle', .8, (380, 347, 450, 474))
    entering = Obstacle(6, 'bicycle', .8, wheel.box, detector_box=(295, 340, 380, 460))
    keep = [person, rider, other, entering]
    assert driving_obstacles(image, [wheel, parked, *keep]) == keep
    assert driving_obstacles(image, [wheel]) == [wheel]
    assert driving_obstacles(np.asarray(image), [wheel, parked]) == [wheel, parked]


def test_parked_car_does_not_override_red_light_or_emergency_stop():
    image = annotated_image((344, 208, 639, 431))
    road = RoadGeometry(status='ok', confidence=.9)
    fsm = AdvisoryFSM(load_config(None))
    parked = Obstacle(1, 'car', .85, (338, 226, 639, 373), in_corridor=True, zone='near', x_m=1.)
    lead = Obstacle(2, 'car', .9, (220, 201, 457, 355), in_corridor=True, zone='near', x_m=1.)
    clear = driving_obstacles(image, [parked])
    assert fsm.update(road, clear, 0., True, speed_mps=5.).state == 'CRUISE'
    red = TrafficSignal(state='red', stop=StopTarget('stop_line', 7.))
    assert fsm.update(road, clear, .2, True, signal=red, speed_mps=5.).state == 'WAIT'
    blocked = driving_obstacles(image, [parked, lead])
    assert fsm.update(road, blocked, .4, True, speed_mps=5.).state == 'STOP'


def test_carla_lane_signal_releases_false_yellow_and_preserves_red_light_wait():
    road = RoadGeometry(status='ok', confidence=.9)
    fsm = AdvisoryFSM(load_config(None))
    vision = TrafficSignal(state='yellow')
    jpeg = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    assert lane_signal(decode_frame(np.frombuffer(jpeg, np.uint8)), vision) is vision
    for i, (code, color, expected) in enumerate([(1, 'red', 'WAIT'), (2, 'yellow', 'WAIT'),
                                                 (3, 'green', 'CRUISE'), (0, 'none', 'CRUISE')]):
        marker = b'CARLA-LAMP-1' + struct.pack('>BH', code, 827)
        packet = jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(marker) + 2) + marker + jpeg[2:]
        image = decode_frame(np.frombuffer(packet, np.uint8))
        signal = lane_signal(image, vision)
        assert signal.state == color
        if expected == 'WAIT':
            assert signal.stop.distance_m == 8.27
        assert fsm.update(road, [], i*.2, True, signal=signal, speed_mps=0.).state == expected
