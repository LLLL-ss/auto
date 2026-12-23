"""Frame ownership and work avoided when CARLA repeats a route at a stop."""
import struct

import cv2
import numpy as np

from ruralav import carla_camera
from test_carla_path import packet


def _camera_image(value, path, *, height=480):
    pixels = np.full((height, 640, 3), value, np.uint8)
    jpeg = cv2.imencode('.jpg', pixels)[1].tobytes()
    comments = [bytes(path), b'CARLA-LAMP-2' + struct.pack('>BH', 1, value)]
    markers = b''.join(b'\xff\xfe' + struct.pack('>H', len(c)+2) + c for c in comments)
    return carla_camera.decode_frame(np.frombuffer(jpeg[:2] + markers + jpeg[2:], np.uint8))


def test_identical_route_is_projected_once_without_sharing_mutable_frame_data(monkeypatch):
    route = packet([(x, .21, -1.46) for x in range(2, 33)], fov=97.)
    project = carla_camera.decode_path
    solves = 0

    def count_projection(*args):
        nonlocal solves
        solves += 1
        return project(*args)

    monkeypatch.setattr(carla_camera, 'decode_path', count_projection)
    first = _camera_image(40, route)
    expected = first.carla_path.center_px.copy()
    first.carla_path.center_px[:] = -1
    first.carla_path.guidance.polygon_px[:] = -1
    first.carla_path.guidance.valid = False

    second = _camera_image(150, route)
    assert second[0, 0].tolist() == [150, 150, 150]
    assert second.carla_signal == ('red', 1.5, True)
    np.testing.assert_array_equal(second.carla_path.center_px, expected)
    assert second.carla_path.guidance.valid and second.carla_path.guidance.polygon_px.max() > 0
    assert solves == 1

    changed = packet([(x, -.21, -1.46) for x in range(2, 33)], fov=97.)
    third = _camera_image(180, changed)
    assert third.carla_path.center_px[-1, 0] < 320. < expected[-1, 0]
    assert _camera_image(200, changed, height=400).carla_path is None
