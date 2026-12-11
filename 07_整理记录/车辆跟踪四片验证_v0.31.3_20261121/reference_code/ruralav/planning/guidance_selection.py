"""Keep equivalent current-road estimators from swapping on tiny score changes."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np


def select_current_guidance(guidance, supported_motion, cfg):
    """Prefer an observed near band over a detached distant road fragment.

    The motion supplement has already passed current full-width pavement and
    motion-quality checks. It cannot be used to revive an invalid prediction.
    A strong bend also rejects a large near-range jump with tiny overlap.
    """
    if not supported_motion.valid:
        return guidance
    if not guidance.valid:
        return supported_motion
    road = np.asarray(guidance.center_ground, float)
    motion = np.asarray(supported_motion.center_ground, float)
    if (road.ndim != 2 or motion.ndim != 2 or road.shape[1:] != (2,) or motion.shape[1:] != (2,)
            or len(road) < 2 or len(motion) < 2 or not np.isfinite(road).all() or not np.isfinite(motion).all()):
        return guidance
    if road[0, 0] > motion[-1, 0]+.2:
        return supported_motion
    wheel = cfg.get("steering_wheel", {})
    x, y = supported_motion.target_x_m, supported_motion.target_y_m
    base, ratio = wheel.get("wheelbase_m", math.nan), wheel.get("steering_ratio", math.nan)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, base, ratio)) or x*x+y*y <= .04:
        return guidance
    angle = ratio*math.degrees(math.atan(base*2.*y/(x*x+y*y)))
    threshold = float(wheel.get("corridor_control", {}).get("straight_enter_deg", 10.))
    gap = float(cfg.get("road_guidance", {}).get("source_max_start_gap_m", 8.))
    if abs(angle) > threshold and road[0, 0]-motion[0, 0] > gap:
        return supported_motion
    return guidance


class RoadGuidanceSelector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.branch = self.pending = self.previous_t = None

    @staticmethod
    def _near_extension(candidate, reference):
        """Prefer a supported near extension of the same observed road.

        A distant polynomial can have higher fit confidence solely because
        its near observations were discarded. Confidence alone should not
        hide a full-width local road band that agrees in their overlap.
        """
        a, b = (np.asarray(g.center_ground, float) for g in (candidate, reference))
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1:] != (2,) or b.shape[1:] != (2,)
                or min(len(a), len(b)) < 3 or not np.isfinite(a).all() or not np.isfinite(b).all()
                or np.any(np.diff(a[:, 0]) <= 1e-6) or np.any(np.diff(b[:, 0]) <= 1e-6)
                or b[0, 0]-a[0, 0] < 2.
                or candidate.distance_m < .8*reference.distance_m):
            return False
        lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
        if hi-lo < 3.:
            return False
        xx = np.linspace(lo, hi, 25)
        return bool(np.percentile(np.abs(np.interp(xx, a[:, 0], a[:, 1])-
                                         np.interp(xx, b[:, 0], b[:, 1])), 90.) <= .75)

    def update(self, primary, preview, timestamp, *, paired_support=False):
        if self.previous_t is not None:
            if timestamp < self.previous_t or timestamp-self.previous_t > .35:
                self.reset()
        duplicate = timestamp == self.previous_t
        self.previous_t = timestamp
        if paired_support:
            # The two candidates are not equivalent: do not retain a connector
            # solely to debounce branch labels. Both trackers already confirm freshness.
            self.branch, self.pending = "primary", None
            return replace(primary, reason=primary.reason+"；单侧预瞄点未到观测段，采用当前双侧边界复核的主路径")
        choices = {"primary": primary, "preview": preview}
        valid = {key: value for key, value in choices.items() if value.valid}
        if not valid:
            self.branch = self.pending = None
            return preview
        # A fresh observation always takes priority over occlusion transport.
        fresh = {key: value for key, value in valid.items() if value.source != "wiper_road_guidance"}
        available = fresh or valid
        best = max(available, key=lambda key: (available[key].confidence, key == "primary"))
        for key in available:
            if self._near_extension(available[key], available[best]):
                best = key
        nearer = (self.branch in available and best != self.branch
                  and self._near_extension(available[best], available[self.branch]))
        if self.branch not in available:
            self.branch, self.pending = best, None
        elif nearer:
            # Both bands already passed independent current-road confirmation;
            # their overlap establishes continuity without a second wait.
            self.branch, self.pending = best, None
        elif best == self.branch or (not nearer and available[best].confidence <= available[self.branch].confidence+.10):
            self.pending = None
        elif not duplicate:
            if self.pending is None or self.pending[0] != best:
                self.pending = (best, timestamp, 1)
            else:
                self.pending = (best, self.pending[1], self.pending[2]+1)
            if self.pending[2] >= 3 and timestamp-self.pending[1]+1e-9 >= .12:
                self.branch, self.pending = best, None
        return choices[self.branch]


class RoadMotionGuidanceSelector:
    """Confirm the return from motion to road geometry across distinct frames.

    The two road estimators already have hysteresis, but their combined output
    used to replace a valid motion preview immediately on each brief recovery.
    Confirmation here uses current, already checked candidates only; an invalid
    active source always yields immediately to an available one.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.branch = self.pending = self.previous_t = None

    @staticmethod
    def _consistent(first, second, tolerance=.5):
        a, b = (np.asarray(points, float) for points in (first, second))
        if (a.ndim != 2 or b.ndim != 2 or a.shape[1:] != (2,) or b.shape[1:] != (2,)
                or min(len(a), len(b)) < 3 or not np.isfinite(a).all() or not np.isfinite(b).all()
                or np.any(np.diff(a[:, 0]) <= 1e-6) or np.any(np.diff(b[:, 0]) <= 1e-6)):
            return False
        near, far = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
        if far-near < 3.:
            return False
        xx = np.linspace(near, far, 25)
        return bool(np.percentile(abs(np.interp(xx, a[:, 0], a[:, 1])-
                                      np.interp(xx, b[:, 0], b[:, 1])), 90.) <= tolerance)

    def update(self, road, motion, cfg, timestamp):
        if not math.isfinite(timestamp):
            self.reset()
            return road
        if self.previous_t is not None and (timestamp < self.previous_t or timestamp-self.previous_t > .35):
            self.reset()
        duplicate = timestamp == self.previous_t
        self.previous_t = timestamp
        desired = select_current_guidance(road, motion, cfg)
        if not road.valid or not motion.valid:
            self.branch = ("road" if road.valid else "motion" if motion.valid else None)
            self.pending = None
            return desired
        if desired is motion:
            self.branch, self.pending = "motion", None
            return motion
        if self.branch is None:
            self.branch = "road" if self._consistent(road.center_ground, motion.center_ground, .75) else "motion"
        if self.branch == "road":
            self.pending = None
            return road
        if not duplicate:
            if self.pending is None or not self._consistent(road.center_ground, self.pending[2]):
                self.pending = (timestamp, 1, np.array(road.center_ground, copy=True))
            else:
                self.pending = (self.pending[0], self.pending[1]+1, np.array(road.center_ground, copy=True))
            if (self.pending[1] >= 3 and timestamp-self.pending[0]+1e-9 >=
                    float(cfg.get("road_guidance", {}).get("confirm_s", .12))):
                self.branch, self.pending = "road", None
                return road
        return motion


class GuidanceRangeFilter:
    """Expand only inside today's band, including changes of estimator source.

    A prefix/suffix is removed from an already validated full-width polygon;
    no old road is drawn. Unsupported endpoints contract immediately. This
    final filter also covers the motion supplement's independent near range.
    """
    def __init__(self, cfg, image_height):
        self.options = cfg.get("road_guidance", {})
        self.image_height = image_height
        self.reset()

    def reset(self):
        self.points = self.last_valid_t = self.previous_t = None

    def update(self, guidance, timestamp):
        if not math.isfinite(timestamp):
            self.reset()
            return guidance
        if self.previous_t is not None and (timestamp < self.previous_t or timestamp-self.previous_t > .35):
            self.reset()
        self.previous_t = timestamp
        if not guidance.valid:
            return guidance
        points = np.asarray(guidance.center_ground, float)
        polygon = np.asarray(guidance.polygon_ground, float)
        pixels = np.asarray(guidance.polygon_px, float)
        n = len(points) if points.ndim == 2 else 0
        ordered = (n >= 3 and points.shape == (n, 2) and polygon.shape == pixels.shape == (2*n, 2)
                   and np.isfinite(points).all() and np.isfinite(polygon).all() and np.isfinite(pixels).all()
                   and np.all(np.diff(points[:, 0]) > 1e-6))
        tau = float(self.options.get("endpoint_tau_s", .25))
        if (ordered and tau > 0. and self.points is not None and self.last_valid_t is not None
                and 0. < timestamp-self.last_valid_t <= .35):
            old = self.points
            lo, hi = max(old[0, 0], points[0, 0]), min(old[-1, 0], points[-1, 0])
            xx = np.linspace(lo, hi, 17)
            same_road = (lo < hi and np.percentile(np.abs(
                np.interp(xx, points[:, 0], points[:, 1])-np.interp(xx, old[:, 0], old[:, 1])), 90.) <= .75)
            if same_road:
                alpha = 1.-math.exp(-(timestamp-self.last_valid_t)/tau)
                near = max(points[0, 0], old[0, 0]+alpha*(points[0, 0]-old[0, 0]))
                far = min(points[-1, 0], old[-1, 0]+alpha*(points[-1, 0]-old[-1, 0]))
                # Round growing endpoints outwards within the current band.
                # Rounding both inward discards every sub-sample advance near
                # convergence, so a recovered band never regains its length.
                first = max(0, int(np.searchsorted(points[:, 0], near+1e-9, side="right"))-1)
                stop = min(n, int(np.searchsorted(points[:, 0], far-1e-9, side="left"))+1)
                ids = np.arange(first, stop)
                if len(ids) >= 3:
                    current = points[ids]
                    side_ids = np.r_[ids, 2*n-1-ids[::-1]]
                    current_pixels = pixels[side_ids]
                    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(current, axis=0), axis=1))]
                    length = float(lengths[-1])
                    if (length >= float(self.options.get("min_length_m", 3.))
                            and np.ptp(current_pixels[:, 1]) >= self.image_height*float(self.options.get("min_visible_height_ratio", .08))):
                        lookahead = min(length, max(float(self.options.get("preview_distance_m", 8.)),
                            guidance.speed_mps*float(self.options.get("lookahead_time_s", 2.))-
                            float(np.linalg.norm(current[0]))))
                        target = [float(np.interp(lookahead, lengths, current[:, k])) for k in range(2)]
                        guidance = replace(guidance, center_ground=current, polygon_ground=polygon[side_ids],
                            polygon_px=current_pixels, target_x_m=target[0], target_y_m=target[1],
                            lookahead_m=float(np.linalg.norm(target)), distance_m=length,
                            temporally_smoothed=guidance.temporally_smoothed or len(ids) < n)
                        points = current
        self.points = points.copy() if ordered else None
        self.last_valid_t = timestamp if ordered else None
        return guidance
