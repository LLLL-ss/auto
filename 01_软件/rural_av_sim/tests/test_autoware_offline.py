"""Only file-level comparisons. No node, network, map truth or actuation."""
import math

import cv2
import numpy as np
import pytest

from ruralav.perception.autoware_color import AutowareHSVClassifier
from ruralav.perception.traffic_light import TrafficLightRecognizer
from tools.replay_carla_shadow import hsv_color


@pytest.mark.parametrize("hue,expected", [(175, "red"), (90, "green"), (30, "yellow"), (50, "unknown")])
def test_hsv_dominant_color_and_boundary_tie(hue, expected):
    image = np.full((10, 8, 3), (hue, 150, 220), np.uint8)
    label, confidence = hsv_color(cv2.cvtColor(image, cv2.COLOR_HSV2BGR))
    assert label == expected
    assert confidence == pytest.approx(.2 if expected != "unknown" else 0.)


def test_hsv_rejects_isolated_glint():
    image = np.zeros((11, 8, 3), np.uint8)
    image[4, 4] = (80, 220, 80)
    assert hsv_color(image) == ("unknown", 0.)


def test_shared_recognizer_exposes_autoware_color_backend():
    reader = TrafficLightRecognizer({"obstacles": {"traffic_lights": {
        "color_backend": "autoware_hsv_fallback"
    }}}, 640, 480)
    assert isinstance(reader.autoware_color, AutowareHSVClassifier)
    description = reader.autoware_color.describe()
    assert description["source"] == "autoware_traffic_light_classifier"
    assert reader.color_backend == "autoware_hsv_fallback"


def test_autoware_serialization_uses_rear_axle_left_positive_and_image_order():
    pytest.importorskip("rosbags.rosbag2")
    from tools.export_autoware_bag import message_store, steering_messages, camera_messages
    store = message_store()
    replay = dict(captured_at=20., feedback_at=19.95, measured_left_deg=5., speed_mps=2.,
                  path_rear_xy_m=[[5., 1.], [6., 1.], [7., 1.]])
    pose = dict(x_m=10., y_m=40., yaw_deg=90.)
    messages = list(steering_messages(store, replay, pose, 1.4))
    assert len(messages) == 3
    odom, report, trajectory = [item[1] for item in messages]
    assert odom.pose.pose.position.y == pytest.approx(-38.6)
    assert report.steering_tire_angle == pytest.approx(math.radians(5.))
    assert trajectory.points[0].pose.position.x == pytest.approx(11.)
    assert trajectory.points[0].pose.position.y == pytest.approx(-43.6)
    assert trajectory.points[0].pose.orientation.z == pytest.approx(-math.sqrt(.5))
    assert trajectory.points[2].time_from_start.sec == 3
    image = np.zeros((480, 640, 3), np.uint8)
    image[0, 0] = [1, 2, 3]
    camera = list(camera_messages(store, dict(captured_at=20., rois=[dict(box=[3, 5, 7, 14])]), image))
    raw, rois = [item[1] for item in camera]
    assert raw.header == rois.header and raw.encoding == "bgr8" and raw.data[:3].tolist() == [1, 2, 3]
    assert rois.rois[0].roi.width == 4 and rois.rois[0].roi.height == 9
    for topic, obj in messages + camera:
        assert topic.startswith("/ruralav/shadow/")
        data = store.serialize_cdr(obj, obj.__msgtype__)
        assert store.deserialize_cdr(data, obj.__msgtype__).__msgtype__ == obj.__msgtype__
