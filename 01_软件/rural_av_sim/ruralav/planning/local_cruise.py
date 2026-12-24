"""Visual lane following for the calibrated Town10HD simulator camera."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace
from statistics import median

import cv2
import numpy as np

from ..perception.passing import confirmed_low_profile
from ..geometry.camera import CameraModel
from ..perception.local_lane import LaneCamera, LaneEstimate
from ..perception.traffic_light import find_stop_marking
from ..types import FrameResult, RoadGuidanceOutput, VehicleTurn


SOURCE = 'carla_local_lane'
MAX_AGE_S = .8
MAX_GAP_S = .65
REASONS = {
    'no_markings': '未见车道线', 'one_side': '仅见单侧车道线', 'short_support': '前方车道延伸不足',
    'poor_fit': '车道边界不一致', 'camera_format': '相机规格不匹配',
    'weak_anchor': '近处车道线不连续',
}


def guidance_for(lane: LaneEstimate, speed: float) -> RoadGuidanceOutput:
    forward = np.linspace(2.25, lane.extent_m, 32)
    right = lane.center(forward)
    center = np.column_stack((forward, -right))
    left_edge = center + (0., .92)
    right_edge = center - (0., .92)
    band = np.vstack((left_edge, right_edge[::-1]))
    pixels = np.column_stack((320. - 268.511 * band[:, 1] / band[:, 0],
                              240. + 268.511 * 1.35 / band[:, 0]))
    return RoadGuidanceOutput(valid=True, source=SOURCE, reason='相机跟线', speed_mps=speed,
                              center_ground=center, polygon_ground=band, polygon_px=pixels,
                              target_x_m=7., target_y_m=-lane.center(7.), lookahead_m=7.,
                              distance_m=lane.extent_m, width_m=1.84, near_connected=True,
                              confidence=max(0., 1. - lane.residual_m / .25))


def _separated_by_paint(image, lane, obstacle):
    """Verify a continuous stripe between the lane and a side car's visible contact area."""
    if (image is None or not lane.valid or obstacle.cls not in ('car', 'truck')
            or obstacle.detection_source != 'detector' or obstacle.observation_age_s > 0.
            or obstacle.wiper_contact_occluded or obstacle.wiper_overlap > 0.
            or obstacle.zone == 'truncated' or obstacle.distance_forward_m <= 2.25):
        return False
    left, top, right, bottom = obstacle.detector_box or obstacle.box
    if not (240. < bottom < image.shape[0] - 3 and left < right and top < bottom):
        return False
    side = 1 if left > 320. else -1
    inner, outer = (left, right) if side > 0 else (right, left)
    tracked_inner = obstacle.box[0] if side > 0 else obstacle.box[2]
    clipped = right >= image.shape[1] - 3 if side > 0 else left <= 3
    if obstacle.in_corridor and not (clipped and obstacle.detector_box is not None
                                     and side * (inner - tracked_inner) > .1 * (right - left)):
        return False
    depth = 268.511 * 1.35 / (bottom - 240.)
    if not 1.8 < depth <= lane.extent_m or side * (tracked_inner - 320.) <= 0.:
        return False
    inner_offset = side * ((inner - 320.) * depth / 268.511 - lane.center(depth))
    if inner_offset < .65 or (not clipped and (depth <= 2.25 or right - left < 1.5 * (bottom - top))):
        return False
    rows = np.arange(math.ceil(max(top, 240. + 268.511 * 1.35 / lane.extent_m)), math.floor(bottom) + 1)
    forward = 268.511 * 1.35 / (rows - 240.)
    slope = lane.slope + 2. * lane.quadratic * forward
    edge = lane.center(forward) + side * 1.75 * np.sqrt(1. + slope**2)
    stripe = 320. + edge * 268.511 / forward
    inside = side * (stripe - inner) >= 0.
    if (inside.sum() < 12 or not inside[-1] or side * (outer - stripe[-1]) * depth / 268.511 < .3
            or np.any(~inside[np.argmax(inside):])):
        return False
    offsets = np.arange(-.10, .101, .025)[:, None] + [-.22, -.025, 0., .025, .22]
    columns = np.rint(stripe[inside, None, None] + offsets * 268.511 / forward[inside, None, None]).astype(int)
    if columns.min() < 0 or columns.max() >= image.shape[1]:
        return False
    levels = image[rows[inside, None, None], columns].min(axis=3)
    paint = np.median(levels[:, :, 1:4], axis=2)
    visible = (paint >= 85.) & (paint - np.maximum(levels[:, :, 0], levels[:, :, 4]) >= 15.)
    gaps = ~visible[2:] & ~visible[1:-1] & ~visible[:-2]
    return bool(np.any((visible.mean(axis=0) >= .9) & ~gaps.any(axis=0) & visible[-1]))


def refine_lane_contacts(image, lane, obstacles):
    """Correct the tracker-expanded footprint before local advisory evaluation."""
    for obstacle in obstacles:
        if obstacle.in_corridor and _separated_by_paint(image, lane, obstacle):
            obstacle.in_corridor = False


def blocking_obstacle(result: FrameResult, lane: LaneEstimate, speed: float, image=None) -> tuple[int, float] | None:
    stop_range = max(6., 2.5 + speed * .9 + speed**2 / 6.)
    for index, obstacle in enumerate(result.obstacles):
        if confirmed_low_profile(obstacle):
            continue
        if obstacle.cls == 'object' and obstacle.carla_road_cover and obstacle.clear_kind == 'low':
            continue
        left, _, right, bottom = obstacle.box
        if bottom <= 240:
            continue
        depth = 268.511 * 1.35 / (bottom - 240.)
        measured = obstacle.distance_forward_m
        distance = min(depth, measured) if math.isfinite(measured) and measured > 0 else depth
        if distance > stop_range:
            continue
        center = lane.center(min(7., depth))
        if (left - 320.) * depth / 268.511 <= center + 1.1 and (right - 320.) * depth / 268.511 >= center - 1.1:
            if not _separated_by_paint(image, lane, obstacle):
                return index, distance
    return None


def obstacle_reason(result: FrameResult, lane: LaneEstimate, speed: float, image=None) -> str:
    blocker = blocking_obstacle(result, lane, speed, image)
    if blocker is None:
        return ''
    index, distance = blocker
    return f'本车道前方 {result.obstacles[index].cls} 约 {distance:.1f} m'


def side_opening(image, lane):
    """Look for the far curb giving way to a continuous patch of asphalt.

    The calibrated camera sees the opposite side of a four-lane road at
    14–21 m. In a bend the road itself can fill the entire side of the frame.
    """
    if not lane.valid or abs(lane.quadratic) > .006:
        return False
    gray = cv2.cvtColor(image[257:286], cv2.COLOR_BGR2GRAY)
    road = np.median(gray[10:, 125:200])
    if not 105 < road < 165:
        return False
    far = gray[:9, :120].reshape(9, 6, 20)
    levels = np.median(far, axis=(0, 2))
    return (np.ptp(levels) < 16 and np.max(np.abs(levels - road)) < 20
            and np.percentile(far, 10) > road - 35)


class LocalCruise:
    def __init__(self):
        self.camera = LaneCamera()
        self.projection = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
        self.junction_reason = ''
        self.opening_count = 0
        self.history = deque(maxlen=3)
        self.last_time = None
        self.last_index = None

    def _wait(self, result, reason, *, reset=True):
        if reset:
            self.history.clear()
        state = 'STOP' if result.advisory.state == 'STOP' else 'WAIT'
        advisory = replace(result.advisory, state=state, reason=reason, tip=reason, tip_level='stop')
        return replace(result, advisory=advisory, steering_wheel_turn=VehicleTurn(source=SOURCE, note=reason),
                       road_guidance=RoadGuidanceOutput(source=SOURCE, reason=reason), lane_capture_time=None)

    def update(self, image: np.ndarray, result: FrameResult, age_ms: float, playing: bool) -> FrameResult:
        captured = time.monotonic() - age_ms / 1000.
        previous_time, previous_index = self.last_time, self.last_index
        self.last_time, self.last_index = result.t_s, result.frame_idx
        if result.advisory.state == 'STOP':
            self.opening_count = 0
            return self._wait(result, result.advisory.reason or '急停')
        if self.junction_reason:
            return self._wait(result, self.junction_reason)
        if not playing or not 0. <= age_ms <= MAX_AGE_S * 1000. or not math.isfinite(result.t_s):
            self.opening_count = 0
            return self._wait(result, '等待新鲜相机画面')
        if previous_time is not None and (result.frame_idx <= previous_index or
                                          not 0. < result.t_s - previous_time <= MAX_GAP_S):
            self.opening_count = 0
            return self._wait(result, '画面不连续')
        if result.wiper_active:
            self.opening_count = 0
            return self._wait(result, '视野遮挡，等待清晰画面')
        lane = result.lane_estimate or self.camera.estimate(image)
        if lane.reason == 'camera_format':
            self.opening_count = 0
            return self._wait(result, REASONS[lane.reason])
        # At an unsigned branch there may be no stop line on our side. A
        # confirmed junction ends this local drive even if a light turns green.
        self.opening_count = self.opening_count + 1 if side_opening(image, lane) else 0
        marking = find_stop_marking(image, self.projection, [o.box for o in result.obstacles],
                                    dict(max_distance_m=13., station_m=.15))
        if marking and marking.distance_m <= 10.5:
            kind = '停止线' if marking.kind == 'stop_line' else '人行横道'
            self.junction_reason = f'{kind}前停车，等待人工选向'
        elif self.opening_count >= 3:
            self.junction_reason = '前方疑似侧路，停车等待人工选向'
        if self.junction_reason:
            return self._wait(result, self.junction_reason)
        if result.advisory.state not in ('CRUISE', 'SLOW'):
            return self._wait(result, result.advisory.reason or result.advisory.state)
        speed = result.prediction.raw_speed_mps
        if result.prediction.speed_source != 'carla_telemetry' or not math.isfinite(speed) or speed < 0:
            return self._wait(result, '等待仿真车速')
        if result.signal and result.signal.state in ('red', 'yellow'):
            return self._wait(result, '红黄灯停车')
        if not lane.valid:
            return self._wait(result, REASONS.get(lane.reason, '车道不明确'))
        blocker = blocking_obstacle(result, lane, speed, image)
        if blocker is not None:
            index, distance = blocker
            stopped = self._wait(result, f'本车道前方 {result.obstacles[index].cls} 约 {distance:.1f} m')
            stopped.lane_blocker = blocker
            return stopped
        if abs(lane.center(3.)) > .85 or abs(lane.center(7.)) > 1.85:
            return self._wait(result, '车道超出跟踪范围')
        if self.history and abs(self.history[-1].center(7.) - lane.center(7.)) > .65:
            return self._wait(result, '车道方向突变')
        self.history.append(lane)
        if len(self.history) < self.history.maxlen:
            return self._wait(result, f'确认车道 {len(self.history)}/3', reset=False)
        right_deg = median(item.wheel_deg() for item in self.history)
        angle = -right_deg * 15.
        direction = 'left' if angle > 0 else 'right' if angle < 0 else 'straight'
        guidance = result.road_guidance if result.lane_estimate is lane else guidance_for(lane, speed)
        turn = VehicleTurn(valid=True, source=SOURCE, angle_deg=angle, direction=direction,
                           steering_ratio=15., speed_mps=speed, measurement_kind='suggested',
                           confidence=guidance.confidence, note='相机跟线 · 预瞄 7 m')
        slow = result.advisory.state == 'SLOW' or abs(right_deg) > 2. or lane.extent_m < 8.5
        state = 'SLOW' if slow else 'CRUISE'
        reason = '本车道减速' if slow else '本车道巡航'
        advisory = replace(result.advisory, state=state, reason=reason, tip=reason,
                           tip_level='caution' if slow else 'ok')
        return replace(result, advisory=advisory, steering_wheel_turn=turn, road_guidance=guidance,
                       lane_capture_time=captured)
