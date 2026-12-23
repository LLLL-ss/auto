"""Export an isolated ROS 2 SQLite bag from replay_carla_shadow outputs. No publishers."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "/ruralav/shadow/"
# Public ROS interfaces from autowarefoundation/autoware_msgs (main) and
# tier4/tier4_autoware_msgs (tier4/universe). See docs/昇腾与CARLA对照验证.md.
SCHEMAS = {
    "autoware_vehicle_msgs/msg/SteeringReport": """builtin_interfaces/Time stamp
float32 steering_tire_angle""",
    "autoware_planning_msgs/msg/TrajectoryPoint": """builtin_interfaces/Duration time_from_start
geometry_msgs/Pose pose
float32 longitudinal_velocity_mps
float32 lateral_velocity_mps
float32 acceleration_mps2
float32 heading_rate_rps
float32 front_wheel_angle_rad
float32 rear_wheel_angle_rad""",
    "autoware_planning_msgs/msg/Trajectory": """std_msgs/Header header
autoware_planning_msgs/TrajectoryPoint[] points""",
    "tier4_perception_msgs/msg/TrafficLightRoi": """uint8 CAR_TRAFFIC_LIGHT=0
uint8 PEDESTRIAN_TRAFFIC_LIGHT=1
sensor_msgs/RegionOfInterest roi
int64 traffic_light_id
uint8 traffic_light_type""",
    "tier4_perception_msgs/msg/TrafficLightRoiArray": """std_msgs/Header header
tier4_perception_msgs/TrafficLightRoi[] rois""",
}


def message_store():
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for name, msg in SCHEMAS.items():
        types.update(get_types_from_msg(msg, name))
    store.register(types)
    return store


def timestamp(store, seconds, kind="Time"):
    s, ns = divmod(round(seconds*1e9), 10**9)
    return store.types["builtin_interfaces/msg/"+kind](s, ns)


def steering_messages(store, row, telemetry, rear_offset_m):
    """Use the same most recent measurements as the replay, with no future samples."""
    t = store.types
    stamp = timestamp(store, row["feedback_at"])
    header = t["std_msgs/msg/Header"](stamp, "carla_map")
    yaw = -math.radians(float(telemetry["yaw_deg"]))
    cos, sin = math.cos(yaw), math.sin(yaw)
    x = float(telemetry["x_m"])-rear_offset_m*cos
    y = -float(telemetry["y_m"])-rear_offset_m*sin
    speed = row["speed_mps"]
    if not (0 <= row["captured_at"]-row["feedback_at"] <= .25 and .5 <= speed <= 6.
            and all(map(math.isfinite, (x, y, yaw, row["measured_left_deg"])))):
        raise ValueError("Invalid or stale CARLA observation")

    def pose(px, py, angle):
        pos = t["geometry_msgs/msg/Point"](px, py, 0.)
        rot = t["geometry_msgs/msg/Quaternion"](0., 0., math.sin(angle/2), math.cos(angle/2))
        return t["geometry_msgs/msg/Pose"](pos, rot)

    vector = t["geometry_msgs/msg/Vector3"]
    twist = t["geometry_msgs/msg/Twist"](vector(speed, 0., 0.), vector(0., 0., 0.))
    position = t["geometry_msgs/msg/PoseWithCovariance"](pose(x, y, yaw), np.zeros(36))
    velocity = t["geometry_msgs/msg/TwistWithCovariance"](twist, np.zeros(36))
    yield PREFIX+"odometry", t["nav_msgs/msg/Odometry"](header, "base_link", position, velocity)
    yield PREFIX+"steering_report", t["autoware_vehicle_msgs/msg/SteeringReport"](
        stamp, math.radians(row["measured_left_deg"]))

    xy = np.asarray(row["path_rear_xy_m"], dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all()
            or xy[0, 0] <= 0 or np.any(np.diff(xy[:, 0]) <= 0)):
        raise ValueError("Expected an observed forward path")
    length = np.linalg.norm(np.diff(xy, axis=0, prepend=[[0., 0.]]), axis=1).cumsum()
    tangent = np.arctan2(*np.gradient(xy, axis=0).T[::-1])
    points = []
    for (dx, dy), distance, direction in zip(xy, length, tangent):
        at = timestamp(store, distance/speed, "Duration")
        world = pose(x+dx*cos-dy*sin, y+dx*sin+dy*cos, yaw+direction)
        points.append(t["autoware_planning_msgs/msg/TrajectoryPoint"](
            at, world, speed, 0., 0., 0., 0., 0.))
    path_header = t["std_msgs/msg/Header"](timestamp(store, row["captured_at"]), "carla_map")
    yield PREFIX+"trajectory", t["autoware_planning_msgs/msg/Trajectory"](path_header, points)


def camera_messages(store, row, image):
    if image is None or image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Invalid 640x480 BGR image")
    t = store.types
    header = t["std_msgs/msg/Header"](timestamp(store, row["captured_at"]), "front_camera_optical")
    rois = []
    # Per-image indices are not map IDs. All detector boxes share the vehicle light type.
    for i, candidate in enumerate(row["rois"], 1):
        x, y, r, b = candidate["box"]
        if not 0 <= x < r <= 640 or not 0 <= y < b <= 480:
            raise ValueError("ROI outside camera frame")
        region = t["sensor_msgs/msg/RegionOfInterest"](x, y, b-y, r-x, False)
        rois.append(t["tier4_perception_msgs/msg/TrafficLightRoi"](region, i, 0))
    yield PREFIX+"image", t["sensor_msgs/msg/Image"](header, 480, 640, "bgr8", 0, 1920, image.ravel())
    yield PREFIX+"rois", t["tier4_perception_msgs/msg/TrafficLightRoiArray"](header, rois)


def read_rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]


def export(run, base, shadow, out):
    from rosbags.rosbag2 import Writer, Reader
    if not run.isascii() or not run.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid CARLA run")
    rgb = base/"rgb"/("live-"+run)
    with (rgb/"telemetry.csv").open(encoding="utf-8-sig", newline="") as stream:
        by_time = {float(r["wall_time"]): r for r in csv.DictReader(stream)}
    store = message_store()
    config = yaml.safe_load((ROOT/"configs/carla_town10hd_opt_calibration.yaml").read_text("utf8"))
    # CarlaAdapter attaches the camera 1.6 m in front of the vehicle actor.
    offset = config["vehicle"]["rear_axle_to_camera_m"]-1.6
    steering = read_rows(shadow/(run+"_steering.jsonl"))
    images = read_rows(shadow/(run+"_signals.jsonl"))
    if not (steering or images):
        raise ValueError("Run replay_carla_shadow.py for this recording first")
    events = []
    for row in steering:
        for topic, obj in steering_messages(store, row, by_time[row["feedback_at"]], offset):
            stamp = obj.stamp if hasattr(obj, "stamp") else obj.header.stamp
            events.append((stamp.sec*10**9+stamp.nanosec, topic, obj))
    for row in images:
        events.append((round(row["captured_at"]*1e9), "", row))
    counts = Counter()
    connections = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with Writer(out, version=8) as writer:
        for ns, key, data in sorted(events, key=lambda e: e[0]):
            if key:
                batch = [(key, data)]
            else:
                file = rgb/f"{int(data['rgb']):010d}.jpg"
                img = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
                batch = camera_messages(store, data, img)
            for topic, msg in batch:
                if topic not in connections:
                    connections[topic] = writer.add_connection(topic, msg.__msgtype__, typestore=store)
                writer.write(connections[topic], ns, store.serialize_cdr(msg, msg.__msgtype__))
                counts[topic] += 1
    checked = Counter()
    with Reader(out) as reader:
        for connection, ns, buf in reader.messages():
            obj = store.deserialize_cdr(buf, connection.msgtype)
            stamp = obj.stamp if hasattr(obj, "stamp") else obj.header.stamp
            if stamp.sec*10**9+stamp.nanosec != ns:
                raise ValueError("Message timestamp mismatch after round trip")
            checked[connection.topic] += 1
    if checked != counts:
        raise ValueError("Message counts changed after round trip")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="One replay run, e.g. c21b_light9")
    parser.add_argument("--base", type=Path, default=ROOT/"outputs/carla_check")
    parser.add_argument("--shadow", type=Path, default=ROOT/"outputs/carla_shadow")
    parser.add_argument("--out", required=True, type=Path, help="New bag directory")
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.base, args.shadow, args.out), indent=2))
