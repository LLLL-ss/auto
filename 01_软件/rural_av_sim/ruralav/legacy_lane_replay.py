"""Archived, explicitly requested lane-only replay. Excluded from the deployment kit."""
from __future__ import annotations

import math
import time

import numpy as np

from .perception.obstacles import assign_zones
from .types import FrameResult, RoadGeometry


def _local_lane_center_px(center_ground, width, height):
    """Project only the current camera-lane estimate into its display image."""
    if center_ground is None:
        return None
    points = np.asarray(center_ground, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return None
    forward, left = points.T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pixels = np.column_stack((320. - 268.511 * left / forward,
                                  240. + 268.511 * 1.35 / forward))
    visible = (np.isfinite(points).all(axis=1) & np.isfinite(pixels).all(axis=1)
               & (forward > 0.) & (pixels[:, 0] >= 0.) & (pixels[:, 0] < width)
               & (pixels[:, 1] >= 0.) & (pixels[:, 1] < height))
    if np.count_nonzero(visible) < 2:
        return None
    return pixels[visible]


def lane_frame(self, idx, t, img, prob, obstacles, signal, wiper, occlusion, tm):
    """Use one measured corridor for both steering and obstacle checks on the local simulator."""
    from .planning.local_cruise import guidance_for, refine_lane_contacts, REASONS
    from .carla_road_cover import review_road_covers
    from .types import PredictionOutput, SteeringOutput

    started = time.perf_counter()
    lane = self.local_camera.estimate(img)
    speed, source = self.speed.observed_at(t)
    guidance = guidance_for(lane, speed) if lane.valid else None
    center_px = (_local_lane_center_px(guidance.center_ground, self.W, self.H)
                 if guidance is not None else None)
    mask = (prob >= self.cfg['segmentation']['prob_threshold']).astype(np.uint8)
    for ob in obstacles:
        x1, y1, x2, y2 = ob.box
        h, w = mask.shape
        mask[max(0, int(y1*h/self.H)):math.ceil(y2*h/self.H),
             max(0, int(x1*w/self.W)):math.ceil(x2*w/self.W)] = 0
    road = RoadGeometry(status='ok' if lane.valid else 'fail', unit='m',
                        confidence=guidance.confidence if guidance else 0.,
                        reason=REASONS.get(lane.reason, '本车道相机跟线'),
                        coef=-np.array([lane.offset_m, lane.slope, lane.quadratic]) if lane.valid else None,
                        x_near=2.25, x_far=lane.extent_m, width=3.5, support_mask=mask,
                        center_px=center_px)
    tm['road'] = (time.perf_counter() - started) * 1000.
    planned = time.perf_counter()
    corridor = guidance.polygon_px if guidance else None
    assign_zones(obstacles, corridor, self.horizon_v, self.H, self.zone_mid, self.zone_near, self.cam)
    self.ranger.update(obstacles, t)
    # This short path returns before the normal hazard assessment. Use
    # the same tracker, size limits and observation window after ranging.
    assessor = getattr(self, 'hazard_passing', None)
    if assessor is not None and assessor.enabled and self.cam.calibrated:
        assessor.update(obstacles, mask, self.cam, t, offset_m=self.ranger.offset, scale=1.)
    refine_lane_contacts(img, lane, obstacles)
    review_road_covers(img, obstacles, self.cam, local_lane=True)
    if signal is not None:
        self.lights.locate_stop(signal, img, self.cam, obstacles, t, self.vehicle_cls,
                                offset_m=self.ranger.offset, scale=1., road_mask=mask)
    advice = self.fsm.update(road, obstacles, t, self.cam.calibrated, signal=signal, speed_mps=speed,
                             corridor_available=lane.valid and speed > self.fsm.moving)
    prediction = PredictionOutput(raw_speed_mps=speed, speed_mps=speed, speed_source=source,
                                  reason='无导航模式使用本车道预瞄')
    tm['plan'] = (time.perf_counter() - planned) * 1000.
    tm['pipeline'] = sum(tm[key] for key in ('detect', 'segment', 'road', 'plan'))
    self.last_t = t
    return FrameResult(idx, t, road, SteeringOutput(), obstacles, advice, tm, mask,
                       calibrated=self.cam.calibrated, horizon_v=self.horizon_v, prediction=prediction,
                       wiper_active=wiper.active, wiper_mask=occlusion, signal=signal, lane_estimate=lane,
                       road_guidance=guidance)
