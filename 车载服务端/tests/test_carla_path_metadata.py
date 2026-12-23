"""Project using the sensor pose bundled with the frame even as the car moves."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest


def test_route_and_lamp_share_one_unchanged_jpeg_and_one_sensor_pose():
    from vserver.carla_obstacles import LaneSignals
    from vserver.carla_path import annotate_path
    from ruralav.carla_path import apply_path, decode_path
    from ruralav.types import FrameResult, RoadGeometry, SteeringOutput

    # Camera faces world +Y. Vehicle pose is deliberately unavailable.
    inverse = [[0., 1., 0., -10.], [-1., 0., 0., 12.], [0., 0., 1., -3.5]]
    image = NS(width=640, height=480, transform=NS(get_inverse_matrix=lambda: inverse))
    vehicle = NS(bounding_box=NS(extent=NS(y=.94)))
    plan = [(NS(transform=NS(location=NS(x=12., y=10. + i, z=2.))), None) for i in range(3, 40)]
    jpeg = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    lamp = LaneSignals.annotate(jpeg, ('red', 4.))
    packet = annotate_path(vehicle, image, lamp, 90., plan)
    end = 4 + int.from_bytes(packet[4:6], 'big')
    assert packet[:4] == b'\xff\xd8\xff\xfe' and packet[end:] == lamp[2:]
    assert cv2.imdecode(np.frombuffer(packet, np.uint8), 1).shape == (480, 640, 3)
    path = decode_path(memoryview(packet)[6:end], 640, 480)
    shown = apply_path(NS(carla_path=path), FrameResult(1, .2, RoadGeometry(), SteeringOutput()))
    assert shown.displayed_corridor_source == 'carla_route'
    assert shown.road_guidance.width_m == pytest.approx(1.88)
    np.testing.assert_allclose(shown.road.display_center_px[:, 0], 320.)
    np.testing.assert_allclose(shown.road.display_center_px[:, 1], 240 + 480 / shown.road_guidance.center_ground[:, 0])


def test_missing_pose_or_bad_geometry_does_not_drop_the_camera_frame():
    from vserver.carla_path import annotate_path
    vehicle = NS(bounding_box=NS(extent=NS(y=1.)))
    image = NS(width=640, height=480, transform=NS(get_inverse_matrix=lambda: np.eye(4)))
    plan = [(NS(transform=NS(location=NS(x=i, y=0., z=-1.5))), None) for i in range(2, 20)]
    jpeg = b'\xff\xd8\xff\xd9'
    for cam, fov, points in ((NS(), 90, plan), (image, np.nan, plan), (image, 90, []),
                             (image, 90, [(None, None)]), (image, 90, plan[:1])):
        assert annotate_path(vehicle, cam, jpeg, fov, points) == jpeg
    plan[1][0].transform.location.x = np.inf
    assert annotate_path(vehicle, image, jpeg, 90., plan) == jpeg
