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


def extend_painted_guidance(road, painted, camera, pavement, vehicle_width_m):
    """Join a measured near lane to a longer, same-road current observation.

    Both inputs have already passed independent current-frame pavement and
    obstacle checks. Their common lane-width interval provides a conservative
    bridge. The returned band is retained only when its complete raster still
    falls on this frame's unobstructed pavement mask.
    """
    if (not road or not road.valid or not painted or not painted.valid
            or road.pavement_unverified or painted.pavement_unverified
            or road.observation_age_s != 0. or painted.observation_age_s != 0.
            or road.distance_m <= painted.distance_m+1.):
        return painted
    try:
        path_a, path_b = (np.asarray(value, float) for value in
                          (painted.center_ground, road.center_ground))
        polygon_a, polygon_b = (np.asarray(value, float) for value in
                                (painted.polygon_ground, road.polygon_ground))
        mask = np.asarray(pavement)
        if (path_a.ndim != 2 or path_b.ndim != 2 or path_a.shape[1:] != (2,)
                or path_b.shape[1:] != (2,) or min(len(path_a), len(path_b)) < 3
                or polygon_a.shape != (2*len(path_a), 2)
                or polygon_b.shape != (2*len(path_b), 2)
                or mask.ndim != 2 or mask.size == 0 or camera is None
                or not np.isfinite(path_a).all() or not np.isfinite(path_b).all()
                or not np.isfinite(polygon_a).all() or not np.isfinite(polygon_b).all()
                or np.any(np.diff(path_a[:, 0]) <= 1e-6)
                or np.any(np.diff(path_b[:, 0]) <= 1e-6)):
            return painted

        def offsets(path, polygon):
            left, right = polygon[:len(path)], polygon[len(path):][::-1]
            slopes = np.gradient(path[:, 1], path[:, 0])
            normals = np.column_stack((-slopes, np.ones_like(slopes)))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            lo = np.einsum('ij,ij->i', left-path, normals)
            hi = np.einsum('ij,ij->i', right-path, normals)
            if np.nanmedian(lo) < np.nanmedian(hi):
                lo, hi = hi, lo
            if not np.isfinite(np.r_[lo, hi]).all() or np.nanmedian(lo-hi) <= 0.:
                return None
            return lo, hi

        band_a, band_b = offsets(path_a, polygon_a), offsets(path_b, polygon_b)
        if band_a is None or band_b is None:
            return painted
        lo, hi = max(path_a[0, 0], path_b[0, 0]), min(path_a[-1, 0], path_b[-1, 0])
        if hi-lo < 3.:
            return painted

        def at(path, pair, x):
            return (np.interp(x, path[:, 0], path[:, 1]),
                    np.interp(x, path[:, 0], pair[0]),
                    np.interp(x, path[:, 0], pair[1]))

        first = min(path_a[0, 0], path_b[0, 0])
        last = max(path_a[-1, 0], path_b[-1, 0])
        step = .20
        # 0.25 m paint stations and a 0.20 m mesh coincide every metre.
        # Roundoff can turn one of those stations into two points only an
        # ulp apart, which the heading check correctly refuses to traverse.
        # Use the range filter's metric tolerance and retain both endpoints.
        x = np.sort(np.r_[path_a[:, 0], path_b[:, 0], np.arange(first, last, step)])
        x = x[np.r_[True, np.diff(x) > 1e-6]]
        x = np.r_[x[x < last-1e-6], last]
        ya, la, ra = at(path_a, band_a, x)
        yb, lb, rb = at(path_b, band_b, x)
        common = (x >= lo-1e-8) & (x <= hi+1e-8)
        use_a = np.where(x < lo, path_a[0, 0] <= path_b[0, 0],
                         np.where(x > hi, path_a[-1, 0] >= path_b[-1, 0], True))
        centre = np.where(use_a, ya, yb)
        left = np.where(use_a, ya+la, yb+lb)
        right = np.where(use_a, ya+ra, yb+rb)
        if common.any():
            delta = hi-lo
            transition = max(lo, hi-min(1.75, .45*delta))
            phase = np.clip((x[common]-transition)/max(hi-transition, 1e-6), 0., 1.)
            blend = phase*phase*(3.-2.*phase)
            if path_b[0, 0] < path_a[0, 0]-1e-6:
                # A pavement prefix must meet the paint continuously, even
                # when their grids have different starting stations.
                entry = np.clip((x[common]-lo)/(hi-transition), 0., 1.)
                blend += 1.-entry*entry*(3.-2.*entry)
            yc = (1.-blend)*ya[common]+blend*yb[common]
            upper, lower = np.minimum(ya[common]+la[common], yb[common]+lb[common]), \
                           np.maximum(ya[common]+ra[common], yb[common]+rb[common])
            half = np.minimum((upper-yc).clip(min=0.), (yc-lower).clip(min=0.))
            if np.any(2.*half < float(vehicle_width_m)+.10):
                return painted
            centre[common], left[common], right[common] = yc, yc+half, yc-half

        if np.any(np.abs(np.diff(centre)) >= math.tan(math.radians(70.))*np.diff(x)):
            return painted
        ground = np.column_stack((x, centre))
        polygon = np.vstack((np.column_stack((x, left)), np.column_stack((x, right))[::-1]))
        u_l, v_l = camera.ground_to_image(x, left)
        u_r, v_r = camera.ground_to_image(x, right)
        pixels = np.vstack((np.column_stack((u_l, v_l)), np.column_stack((u_r, v_r))[::-1]))
        if not np.isfinite(pixels).all():
            return painted
        import cv2
        raster = np.rint(pixels*np.array([mask.shape[1]/camera.width,
                                         mask.shape[0]/camera.height])).astype(np.int32)
        support = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(support, [raster], 1)
        area = support != 0
        if (not area.any() or float(np.mean(mask[area] >= .5)) < .985
                or np.min(left-right) < float(vehicle_width_m)+.10):
            return painted
        # Extending the visible band must not switch pure pursuit from
        # measured paint to a much more distant target on alternate frames.
        length = float(np.sum(np.linalg.norm(np.diff(ground, axis=0), axis=1)))
        return replace(painted, reason=painted.reason+"；近处采用标线、远处延续同帧路面引导",
                       center_ground=ground, polygon_ground=polygon, polygon_px=pixels,
                       distance_m=length, width_m=float(np.min(left-right)),
                       temporally_smoothed=painted.temporally_smoothed or road.temporally_smoothed,
                       partially_visible=painted.partially_visible or road.partially_visible)
    except (AttributeError, TypeError, ValueError, IndexError, FloatingPointError):
        return painted


class RoadGuidanceSelector:
    def __init__(self, max_gap_s=.35):
        self.max_gap = float(max_gap_s)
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
            if timestamp < self.previous_t or timestamp-self.previous_t > self.max_gap:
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
    def __init__(self, max_gap_s=.35):
        self.max_gap = float(max_gap_s)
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
        if self.previous_t is not None and (timestamp < self.previous_t or timestamp-self.previous_t > self.max_gap):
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
    def __init__(self, cfg, image_height, max_gap_s=None):
        self.options = cfg.get("road_guidance", {})
        self.image_height = image_height
        self.max_gap = float(self.options.get("max_gap_s", .35) if max_gap_s is None else max_gap_s)
        self.reset()

    def reset(self):
        self.points = self.last_valid_t = self.previous_t = None

    def update(self, guidance, timestamp):
        if not math.isfinite(timestamp):
            self.reset()
            return guidance
        if self.previous_t is not None and (timestamp < self.previous_t or timestamp-self.previous_t > self.max_gap):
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
                and 0. < timestamp-self.last_valid_t <= self.max_gap):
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
                        if (guidance.source in ("painted_lane", "visual_fork") and
                                current[0, 0] <= guidance.target_x_m <= current[-1, 0]):
                            target = [guidance.target_x_m, guidance.target_y_m]
                        guidance = replace(guidance, center_ground=current, polygon_ground=polygon[side_ids],
                            polygon_px=current_pixels, target_x_m=target[0], target_y_m=target[1],
                            lookahead_m=float(np.linalg.norm(target)), distance_m=length,
                            temporally_smoothed=guidance.temporally_smoothed or len(ids) < n)
                        points = current
        self.points = points.copy() if ordered else None
        self.last_valid_t = timestamp if ordered else None
        return guidance
