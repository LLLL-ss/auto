"""Visible-road preview heading, independent of measured vehicle yaw.

The reported angle is the tangent of the currently observed reference path
relative to the vehicle's forward axis. It is neither a steering actuator
command nor the bearing of a laterally offset target point.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from ..geometry.poly import polyval
from ..types import VehicleTurn
from .reference_filter import FilterResult


def _linked_pixels(mask, pixels, breaks=()):
    """Read the exact 8-connected links inside their image-clipped bounds."""
    x, y, width, height = cv2.boundingRect(pixels)
    region = mask[y:y + height, x:x + width]
    # A sub-pixel endpoint inside the image can round to its exclusive edge.
    if not region.size:
        return region.ravel()
    local = pixels - np.array([x, y], np.int32)
    lines = np.split(local, breaks) if len(breaks) else [local]
    raster = np.zeros(region.shape, np.uint8)
    cv2.polylines(raster, lines, False, 1, 1, cv2.LINE_8)
    return region[raster > 0]


class _RoadHeadingFilter:
    """Causal display smoothing without actuator acceleration or inertia.

    Every accepted update stays between the previous displayed value and
    the current three-sample median. The adaptive lowpass can suppress noise
    without carrying a stale angular velocity past a recovering road angle.
    """

    def __init__(self, max_gap_s=.35, rate_limit=180.):
        self.max_gap = max_gap_s
        self.rate_limit = rate_limit
        self.segment = 0
        self.reset()

    def reset(self):
        self.segment += 1
        self.history = deque(maxlen=3)
        self.t = self.raw = self.angle = self.previous_target = None
        self.derivative = self.rate = 0.
        self.last = FilterResult(segment=self.segment)

    @staticmethod
    def _alpha(cutoff, dt):
        return 1. / (1. + 1. / (2. * math.pi * cutoff * dt))

    def _empty(self, status):
        self.last = FilterResult(status=status, segment=self.segment)
        return self.last

    def update(self, target, timestamp):
        if not math.isfinite(target) or not math.isfinite(timestamp) or abs(target) > 179.:
            self.reset()
            return self._empty("nonfinite")
        dt = None if self.t is None else timestamp - self.t
        if dt == 0:
            return self.last
        if ((dt is not None and (dt < 0 or dt > self.max_gap))
                or (self.raw is not None and abs(target - self.raw) > 180.)):
            self.reset()
            self.t = timestamp
            return self._empty("discontinuity")
        self.t, self.raw = timestamp, target
        target = 0. if abs(target) <= .15 else target
        self.history.append(target)
        if len(self.history) < 3:
            return self._empty("warming_up")
        robust = sorted(self.history)[1]
        if self.angle is None:
            self.angle = self.previous_target = robust
            self.last = FilterResult(robust, 0., 0., "tracking", self.segment)
            return self.last
        self.derivative += self._alpha(1., dt) * ((robust - self.previous_target) / dt - self.derivative)
        self.previous_target = robust
        cutoff = min(10., 2. + .18 * abs(self.derivative))
        difference = self._alpha(cutoff, dt) * (robust - self.angle)
        # This bound limits display jumps; unlike an actuator constraint it
        # introduces no angular acceleration state or braking overshoot.
        if math.isfinite(self.rate_limit):
            difference = float(np.clip(difference, -self.rate_limit * dt, self.rate_limit * dt))
        previous = self.angle
        self.angle = float(np.clip(previous + difference, min(previous, robust), max(previous, robust)))
        self.rate = (self.angle - previous) / dt
        self.last = FilterResult(self.angle, self.rate, math.nan, "tracking", self.segment)
        return self.last


class RoadPreviewEstimator:
    def __init__(self, cfg, cam, selfcal=None):
        self.cam = cam
        self.options = cfg.get("steering", {}).get("road_preview", {})
        o = self.options
        self.horizon_s = float(o.get("horizon_s", 3.))
        self.min_distance_h = float(o.get("min_distance_h", 6.))
        self.max_distance_h = float(o.get("max_distance_h", 25.))
        self.fallback_distance_h = float(o.get("fallback_distance_h", 16.))
        self.tangent_window_h = float(o.get("tangent_window_h", 2.))
        self.min_confidence = float(o.get("min_confidence", .25))
        self.straight_deg = float(o.get("straight_deg", 3.))
        self.min_support = float(o.get("min_pavement_support", .90))
        self.height_m = cam.height_m if cam.calibrated else (selfcal or {}).get("cam_height_m", math.nan)
        try:
            self.height_m = float(self.height_m)
        except (ValueError, TypeError):
            self.height_m = math.nan
        self.filter = _RoadHeadingFilter(max_gap_s=float(o.get("max_gap_s", .35)))

    def reset(self):
        self.filter.reset()

    def _unavailable(self, reason):
        self.reset()
        return VehicleTurn(source="road_preview_heading", status="unavailable", note=reason)

    def _points(self, road, projection):
        if road.ref_ground is not None:
            points = np.asarray(road.ref_ground, float)
        elif (road.path_model != "polyline" and road.ref_coef is not None
              and np.isfinite(road.ref_coef).all()
              and math.isfinite(road.x_near) and math.isfinite(road.x_far)
              and 0 <= road.x_near < road.x_far):
            x = np.linspace(road.x_near, road.x_far, 257)
            points = np.column_stack((x, polyval(road.ref_coef, x)))
        else:
            return None
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all() or not math.isfinite(projection.height_m)
                or projection.height_m <= 0):
            return None
        points = points / projection.height_m
        # Producers supply increasing path progress. A hairpin can bring a
        # later point closer to the camera; radial distance cannot determine
        # traversal order or replace the producer's visible starting point.
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]
        points = points[keep]
        return points if len(points) >= 3 else None

    def _supported(self, road, projection, points, progress, lo, hi, target):
        """Check both samples and their rasterised links in current pavement."""
        if road.support_mask is None:
            return True
        mask = np.asarray(road.support_mask)
        if mask.ndim != 2 or not mask.size:
            return False
        h, w = mask.shape
        # Whole-path coverage cannot excuse an unsupported target or a short
        # offscreen tangent window. Verify this local evidence explicitly.
        local_s = np.unique(np.r_[np.linspace(lo, hi, 25), target])
        local_ground = np.column_stack([np.interp(local_s, progress, points[:, k]) for k in range(2)])
        local_uv = np.column_stack(projection.ground_to_image(*(local_ground * projection.height_m).T))
        local_pixel = local_uv * [w / projection.width, h / projection.height]
        if not np.isfinite(local_pixel).all():
            return False
        local_pixel = np.rint(local_pixel).astype(np.int32)
        if not ((local_pixel[:, 0] >= 0) & (local_pixel[:, 0] < w)
                & (local_pixel[:, 1] >= 0) & (local_pixel[:, 1] < h)).all():
            return False
        if not (mask[local_pixel[:, 1], local_pixel[:, 0]] > 0).all():
            return False
        if not (_linked_pixels(mask, local_pixel) > 0).all():
            return False
        sample_s = np.linspace(0., hi, max(24, min(600, int(hi / .08) + 1)))
        ground = np.column_stack([np.interp(sample_s, progress, points[:, k]) for k in range(2)])
        uv = np.column_stack(projection.ground_to_image(*(ground * projection.height_m).T))
        pixels = uv * [w / projection.width, h / projection.height]
        finite = np.isfinite(pixels).all(axis=1)
        inside = (finite & (pixels[:, 0] >= 0) & (pixels[:, 0] < w)
                  & (pixels[:, 1] >= 0) & (pixels[:, 1] < h))
        if inside.mean() < self.min_support:
            return False
        indices = np.flatnonzero(inside)
        if not len(indices):
            return False
        # Do not connect across a nonfinite or offscreen interval.
        breaks = np.flatnonzero(np.diff(indices) != 1) + 1
        observed = _linked_pixels(mask, np.rint(pixels[indices]).astype(np.int32), breaks)
        return bool(observed.size and np.mean(observed > 0) >= self.min_support)

    def update(self, road, t_s, speed_mps=math.nan):
        if not self.options.get("enabled", True):
            return self._unavailable("道路预瞄转向已关闭")
        cp = road.conf_parts
        if (not road.usable or road.status not in ("ok", "low")
                or not math.isfinite(road.confidence) or road.confidence < self.min_confidence):
            return self._unavailable("当前道路几何依据不足")
        if cp.get("motion_guided") or cp.get("verge_hold"):
            return self._unavailable("当前路径来自历史运动推算，等待本帧道路观测")
        if not math.isfinite(t_s):
            return self._unavailable("帧时间无效")
        projection = road.path_camera if road.path_camera is not None else self.cam
        points = self._points(road, projection)
        if points is None:
            return self._unavailable("当前可见路径点无效")
        progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        length = float(progress[-1])
        if length < .8:
            return self._unavailable("当前可见道路片段过短，无法可靠估计切线")
        use_speed = (math.isfinite(speed_mps) and 0 <= speed_mps <= 60
                     and math.isfinite(self.height_m) and self.height_m > 0)
        requested = speed_mps * self.horizon_s / self.height_m if use_speed else self.fallback_distance_h
        requested = float(np.clip(requested, self.min_distance_h, self.max_distance_h))
        near_distance = float(np.linalg.norm(points[0]))
        target = min(requested, length)
        # Uniform arc-length fitting gives the same tangent for sparse and
        # dense samples and preserves the local direction of an S bend.
        window = min(length, self.tangent_window_h)
        lo = max(0., target - window / 2.)
        hi = min(length, lo + window)
        lo = max(0., hi - window)
        sample_s = np.linspace(lo, hi, 25)
        sample = np.column_stack([np.interp(sample_s, progress, points[:, k]) for k in range(2)])
        coefficient = np.polynomial.polynomial.polyfit(sample_s - target, sample, 2)
        tangent = coefficient[1]
        if not np.isfinite(tangent).all() or np.linalg.norm(tangent) < .1:
            return self._unavailable("可见路径切线退化")
        if not self._supported(road, projection, points, progress, lo, hi, target):
            return self._unavailable("预瞄道路缺少当前路面支持")
        angle = math.degrees(math.atan2(tangent[1], tangent[0]))
        point = np.array([np.interp(target, progress, points[:, k]) for k in range(2)])
        uv = np.column_stack(projection.ground_to_image(*(point[None, :] * projection.height_m).T))[0]
        pixel = tuple(float(v) for v in uv) if np.isfinite(uv).all() else None
        filtered = self.filter.update(angle, float(t_s))
        low = (road.status == "low" or road.confidence < .55 or bool(cp.get("approach_connector"))
               or cp.get("inferred_fraction", 0.) > .25)
        note = "前方可见道路预瞄目标的切线相对车头角"
        if near_distance > 1.:
            note += "；近车段不可见"
        if requested > length + 1e-6:
            note += "；预瞄限于可见道路末端"
        if not use_speed:
            note += "；按固定可见距离预瞄"
        if low:
            note += "；路径含推算或道路置信度较低"
        valid = filtered.valid
        status = ("low" if low else "tracking") if valid else "warming_up"
        if not valid:
            note = "等待三帧连续道路观测；" + note
        output_angle = filtered.value
        direction = ("straight" if abs(output_angle) <= self.straight_deg
                     else "left" if output_angle > 0 else "right") if valid else "unknown"
        return VehicleTurn(
            valid=valid, angle_deg=output_angle, direction=direction,
            confidence=float(np.clip(road.confidence, 0., 1.)), note=note,
            source="road_preview_heading", raw_angle_deg=angle,
            preview_distance_h=target, preview_point_px=pixel,
            preview_bearing_deg=math.degrees(math.atan2(point[1], point[0])), status=status)
