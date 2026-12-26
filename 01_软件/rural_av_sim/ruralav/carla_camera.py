"""Frame-local projections of parked cars for the local CARLA camera."""
from copy import deepcopy
from functools import lru_cache
import struct

import cv2
import numpy as np

from .types import StopTarget, TrafficSignal
from .carla_path import decode_path
from .carla_traffic import decode_traffic, review_traffic


LANE_SIGNAL_RANGE_M = 64
_TRIGGER_RANGE_M = 12


class _CarlaFrame(np.ndarray):
    carla_parked_boxes = ()
    carla_parked_motorcycles = ()
    carla_signal = None
    carla_path = None
    carla_traffic = None


@lru_cache(maxsize=1)
def _project_path(comment, width, height):
    # At a stop, successive exposures can carry byte-identical camera-space
    # waypoints. Cache only the projection, keyed by the entire path and size.
    return decode_path(comment, width, height)


def decode_frame(packet):
    try:
        image = cv2.imdecode(packet, cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if image is None:
        return None
    image = image.view(_CarlaFrame)
    data = memoryview(packet).cast('B')
    if data[:2] != b'\xff\xd8':
        return image
    height, width = image.shape[:2]
    offset = 2
    while data[offset:offset+2] == b'\xff\xfe':
        end = offset + 2 + int.from_bytes(data[offset+2:offset+4], 'big')
        if not offset + 4 <= end <= len(data):
            break
        comment = data[offset+4:end]
        offset = end
        if comment[:12] == b'CARLA-PATH-1':
            try:
                # Keep the JPEG buffer out of the cache and all mutable arrays frame-local.
                image.carla_path = deepcopy(_project_path(bytes(comment), width, height))
            except (IndexError, OverflowError, TypeError, ValueError, struct.error):
                image.carla_path = None
        elif comment[:15] == b'CARLA-TRAFFIC-1':
            try:
                image.carla_traffic = decode_traffic(comment, width, height)
            except (IndexError, OverflowError, TypeError, ValueError, struct.error):
                image.carla_traffic = None
        elif comment[:12] == b'CARLA-LAMP-1' and len(comment) == 15:
            code, cm = struct.unpack('>BH', comment[12:])
            # LaneSignals also sends lane-matched green via LAMP-1. Only that
            # color can arrive beyond the trigger-only range in this format.
            limit_m = LANE_SIGNAL_RANGE_M if code == 3 else _TRIGGER_RANGE_M
            if code < 5 and cm <= 100 * limit_m:
                image.carla_signal = (('none', 'red', 'yellow', 'green', 'unknown')[code], cm / 100.)
        elif comment[:12] == b'CARLA-LAMP-2' and len(comment) == 15:
            code, cm = struct.unpack('>BH', comment[12:])
            if code in (1, 2, 4) and cm <= 100 * LANE_SIGNAL_RANGE_M:
                image.carla_signal = ({1: 'red', 2: 'yellow', 4: 'unknown'}[code], cm / 100., True)
        elif comment[:12] in (b'CARLA-PARK-1', b'CARLA-MOTO-1') and (len(comment) - 12) % 8 == 0:
            boxes = tuple(
                (x1, y1, x2, y2) for x1, y1, x2, y2 in struct.iter_unpack('>4H', comment[12:])
                if x1 < x2 < width and y1 < y2 < height and (x2 < width/2 or x1 > width/2)
            )
            if comment[:12] == b'CARLA-MOTO-1':
                image.carla_parked_motorcycles = boxes
            else:
                image.carla_parked_boxes = boxes
    return image


class LaneStop(StopTarget):
    """Distance from the simulated front bumper to this exact lane's stop waypoint."""

    @property
    def display_place(self):
        if self.reached:
            return '已到地图停止点，不再前行'
        if np.isfinite(self.distance_m):
            return f'车头距地图停止点约 {self.distance_m:.2f} m'
        return '地图停止点前'


def lane_signal(image, visual):
    signal = getattr(image, 'carla_signal', None)
    if signal is None:
        return visual
    state, distance = signal[:2]
    lead = getattr(visual, 'stop', None)
    lead_first = (lead is not None and lead.kind == 'lead_vehicle'
                  and (not np.isfinite(lead.distance_m) or lead.distance_m <= distance))
    if state == 'green' and distance > _TRIGGER_RANGE_M and lead_first:
        return visual
    label = {'none': '当前车道无近处信号灯', 'red': '红灯', 'yellow': '黄灯',
             'green': '绿灯', 'unknown': '信号灯状态未知'}[state]
    stop = None
    if state in ('red', 'yellow', 'unknown'):
        target = LaneStop if len(signal) == 3 else StopTarget
        stop = target('stop_line', distance, reached=distance == 0.)
        if target is LaneStop and lead_first:
            stop = lead
    return TrafficSignal(state=state, raw_state=state, note=f'CARLA 实测 · {label}', stop=stop,
                         stop_measured=isinstance(stop, LaneStop))


def _matches(box, parked, *, edge_clipped=False):
    x1, y1, x2, y2 = box
    left, top, right, bottom = parked
    width = max(0, min(x2, right) - max(x1, left))
    height = max(0, min(y2, bottom) - max(y1, top))
    intersection = width * height
    area = (x2-x1) * (y2-y1)
    union = area + (right-left) * (bottom-top) - intersection
    if area <= 0 or intersection < .85 * area:
        return False
    # At the image edge, the visible flank can be much shorter than the
    # projected cuboid. Require a wide match and most of the box in view.
    return intersection >= .50 * union or (
        edge_clipped and width >= .75 * (right-left) and intersection >= .40 * union
    )


def _same_edge(first, second, width):
    return (max(first[0], second[0]) <= .01 * width or
            min(first[2], second[2]) >= .99 * width)


def _edge_track(current, tracked, width):
    # At close range a smoothed box expands inward and misses the growing
    # lower edge. Require support on both axes, not just similar areas.
    if not _same_edge(current, tracked, width):
        return False
    if _matches(current, tracked):
        return True
    for axis, ratio in ((0, .60), (1, .75)):
        common = min(current[axis+2], tracked[axis+2]) - max(current[axis], tracked[axis])
        larger = max(current[axis+2]-current[axis], tracked[axis+2]-tracked[axis])
        if common <= 0 or common < ratio * larger:
            return False
    return True


def _clipped_flank(box, parked, width, height):
    # A very close cuboid extends to the bottom of the image, while only
    # the front wheel and fender remain visible at the side of the frame.
    left, top, right, bottom = parked
    x1, y1, x2, y2 = box
    return (_same_edge(box, parked, width) and bottom >= .97 * height
            and top <= y1 < y2 <= bottom and x1 >= left - 1 and x2 <= right + 1
            and x2-x1 >= .75 * (right-left) and y2-y1 >= .42 * (bottom-top)
            and y2 >= top + .75 * (bottom-top))


def _parked_car(obs, boxes, width, height):
    # A single parked pickup can alternate between these two detector classes.
    if obs.cls not in ('car', 'truck') or obs.detection_source != 'detector' or obs.observation_age_s != 0.:
        return False
    current = obs.detector_box or obs.box
    if current[0] <= width/2 <= current[2]:
        return False
    if obs.box[0] <= width/2 <= obs.box[2]:
        # ByteTrack can expand an edge-clipped box past the center as we pass.
        if not _edge_track(current, obs.box, width):
            return False
    return any(_matches(current, box, edge_clipped=_same_edge(current, box, width))
               or _clipped_flank(current, box, width, height) for box in boxes)


def _wheel_at_edge(box, car, width):
    # A close parked wheel can also appear as a separate bicycle detection.
    left, top, right, bottom = car
    x1, y1, x2, y2 = box
    height = bottom - top
    return (_same_edge(box, car, width) and x2-x1 <= .35 * (right-left)
            and y1 >= top + .4 * height and abs(y2-bottom) <= .1 * height)


def _motorcycle_silhouette(box, parked):
    if _matches(box, parked):
        return True
    # A rear view is narrower than the 3-D bounding box. Require the
    # silhouette to lie inside it and span its middle on both axes.
    left, top, right, bottom = parked
    x1, y1, x2, y2 = box
    w, h = right-left, bottom-top
    return (left <= x1 < x2 <= right and top <= y1 < y2 <= bottom
            and x2-x1 >= .50*w and y2-y1 >= .70*h
            and abs(x1+x2-left-right) <= .30*w and abs(y1+y2-top-bottom) <= .25*h)


def _parked_motorcycle(obs, boxes, width):
    if (not boxes or obs.cls != 'motorcycle' or obs.detection_source != 'detector'
            or obs.classification_source != 'detector' or obs.observation_age_s != 0.):
        return False
    measured = obs.detector_box or obs.box
    if min(obs.box[0], measured[0]) <= width / 2 <= max(obs.box[2], measured[2]):
        return False
    return any(_motorcycle_silhouette(measured, box) and _motorcycle_silhouette(obs.box, box) for box in boxes)


def driving_obstacles(image, obstacles):
    obstacles = review_traffic(image, obstacles)
    boxes = getattr(image, 'carla_parked_boxes', ())
    motorcycles = getattr(image, 'carla_parked_motorcycles', ())
    if not boxes and not motorcycles:
        return obstacles
    height, width = image.shape[:2]
    if any(obs.cls in ('person', 'rider') for obs in obstacles):
        motorcycles = ()
    parked = []
    remaining = []
    for obs in obstacles:
        if _parked_car(obs, boxes, width, height):
            parked.append(obs.detector_box or obs.box)
        elif not _parked_motorcycle(obs, motorcycles, width):
            remaining.append(obs)

    def duplicate_wheel(obs):
        if obs.cls != 'bicycle':
            return False
        return any(_wheel_at_edge(obs.box, car, width) and
                   _wheel_at_edge(obs.detector_box or obs.box, car, width) for car in parked)

    return [obs for obs in remaining if not duplicate_wheel(obs)]
