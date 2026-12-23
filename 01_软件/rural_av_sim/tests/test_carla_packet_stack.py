"""Ensure lamp, route and traffic stay with the right exposure, including after drops."""
import struct
import time
import zlib

import cv2
import numpy as np

from ruralav.carla_camera import decode_frame, driving_obstacles
from ruralav.types import Obstacle


def test_combined_packet_does_not_leak_metadata_into_next_frame():
    jpg = cv2.imencode('.jpg', np.zeros((480, 640, 3), 'uint8'))[1].tobytes()
    path = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 1.84)
    path += b''.join(struct.pack('>3f', x, 0., -1.35) for x in range(3, 31, 2))
    traffic = b'CARLA-TRAFFIC-1' + struct.pack('>HHQd4HffB', 640, 480, 22, time.monotonic(),
                                            5, 195, 140, 380, 0., 1., 2)
    traffic += struct.pack('>I', zlib.crc32(traffic))
    def marker(data):
        return b'\xff\xfe' + struct.pack('>H', len(data)+2) + data
    packet = jpg[:2] + marker(path) + marker(traffic) + marker(b'CARLA-LAMP-2\x01\x02\x58') + jpg[2:]
    image = decode_frame(np.frombuffer(packet, 'uint8'))
    assert image.carla_signal[:2] == ('red', 6.)
    assert image.carla_path.guidance.source == 'carla_route'
    assert image.carla_traffic.frame == 22
    car = Obstacle(3, 'car', .91, (5., 195., 140., 380.), in_corridor=True)
    assert driving_obstacles(image, [car]) == []
    assert car.distance_source == 'carla_actor' and car.distance_m == 1.
    plain = decode_frame(np.frombuffer(jpg, 'uint8'))
    assert plain.carla_path is plain.carla_traffic is plain.carla_signal is None
    assert driving_obstacles(plain, [car]) == [car]
