"""Current visible-road guidance, separate from a timed motion forecast.

Only a contiguous, full-width band supported by this frame can guide steering.
The camera's unseen near field is deliberately not connected to the band.
"""
from __future__ import annotations

import math
from collections import deque
from copy import copy
from dataclasses import replace

import cv2
import numpy as np

from ..types import RoadGeometry, RoadGuidanceOutput
from ..geometry.camera import CameraModel
from ..geometry.poly import polyval
from .prediction import constant_turn
from .observation import interrupted
from .verge_confidence import collect as collect_verge_evidence
from .geometric_reasoning import validated_candidate_score


def _median_value(values):
    """Median of the finite one-dimensional residuals used to rank a road candidate."""
    values = np.asarray(values)
    middle = len(values)//2
    if len(values) % 2:
        return float(np.partition(values, middle)[middle])
    return float(np.partition(values, (middle-1, middle))[middle-1:middle+1].mean())


def _first_supported_runs(feasible, samples, minimum_length):
    """Find the first sufficiently long interval for each lateral offset, in order."""
    padded = np.zeros((feasible.shape[1], len(samples) + 2), bool)
    padded[:, 1:-1] = feasible.T
    # Each row starts and ends outside the road, so transitions come in pairs.
    # Row-major order preserves the tie-break order of the original offsets.
    columns, boundaries = np.nonzero(padded[:, 1:] != padded[:, :-1])
    starts, stops = boundaries[::2], boundaries[1::2]
    lengths = samples[stops - 1] - samples[starts]
    candidates = []
    for i in np.flatnonzero((stops - starts >= 3) & (lengths >= minimum_length)):
        selected = int(columns[2*i])
        if not candidates or selected != candidates[-1][2]:
            candidates.append((int(starts[i]), int(stops[i]), selected, float(lengths[i])))
    return candidates


def _level_camera(camera):
    return (type(camera) is CameraModel and camera.pitch == camera.yaw == 0.
            and camera.dist is None and camera.H is None and 'ground_to_image' not in vars(camera))


def _project(camera, x, y, scale):
    """Keep CameraModel's double precision and near plane on a level pinhole camera."""
    if scale != 1.:
        x, y = x/scale, y/scale
    if not _level_camera(camera):
        return camera.ground_to_image(x, y)
    # The zero-angle rotations reduce exactly to Z=x, X=-y and Y=height.
    # Preserve multiply-before-divide for the half-pixel rounding boundaries.
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    depth = np.where((x > 1e-6) & np.isfinite(x) & np.isfinite(y), x, np.nan)
    return camera.cx - camera.fx*y/depth, camera.cy + (float(camera.fy)*camera.height_m)/depth


def _crawl_limits(cfg):
    """A short stop and a long stop must use the same confirmation rules."""
    road = cfg.get("road_guidance", {})
    floor = float(road.get("min_speed_mps", .8))
    if not road.get("crawl", {}).get("enabled", True):
        return floor, floor
    low = cfg.get("steering_wheel", {}).get("corridor_control", {}).get("low_speed", {})
    return floor, max(floor, min(floor+.05, float(low.get("min_speed_mps", .8))))


class VisibleRoadGuidance:
    def __init__(self, cfg, cam, selfcal=None, vehicle=None, *, stabilize_extent=True):
        self.options = cfg.get("road_guidance", {})
        _, self.stop_threshold = _crawl_limits(cfg)
        self.confirmation_gap = float(self.options.get("max_gap_s", .35))
        self.confirmation_window = float(self.options.get("window_s", .70))
        self.cam = cam
        self.height_m = (selfcal or {}).get("cam_height_m", math.nan)
        self.vehicle = vehicle or {}
        self.stabilize_extent = stabilize_extent
        self.reset()

    def reset(self):
        self.history = deque()
        self.previous_t = None
        self.last_result = RoadGuidanceOutput()
        self.anchor_t = None
        self.tracked_points = None
        self.tracked_t = None
        self.tracked_projection = None
        self.tracked_scale = None
        self.geometry_points = None
        self.geometry_dt = None
        self.recovery_confirmed = False
        self.anchor_curvature = None
        self.low_speed_active = False

    def _empty(self, reason, enabled=True):
        self.history.clear()
        self.last_result = RoadGuidanceOutput(enabled=enabled, reason=reason)
        return self.last_result

    @staticmethod
    def _normal(points):
        # Unit spacing and first-order endpoint differences, as in np.gradient.
        if points.dtype.kind in 'iu':
            points = points.astype(float)
        tangent = np.empty_like(points)
        tangent[1:-1] = (points[2:] - points[:-2]) / 2.
        tangent[0], tangent[-1] = points[1]-points[0], points[-1]-points[-2]
        dx, dy = tangent.T
        length = np.maximum(np.sqrt(dx*dx + dy*dy), 1e-9)
        return np.column_stack((-dy/length, dx/length))

    def _scale(self, road, projection):
        try:
            value = 1. if road.unit == "m" else float(self.height_m)/projection.height_m
        except (TypeError, ValueError, ZeroDivisionError):
            return math.nan
        return value if math.isfinite(value) and value > 0 else math.nan

    def _section_support(self, pixel, mask, shape):
        return self._section_support_uv(pixel[:, 0], pixel[:, 1], mask, shape)

    def _section_support_uv(self, u, v, mask, shape):
        """Distinguish a camera side crop from an observed non-road pixel.

        Preserve the world-space vehicle width. At least half of each section,
        including its centre, must actually be visible and supported; only the
        horizontal camera border can crop the remainder. An interior pavement
        gap, object hole or vertical near-plane cut remains a hard failure.
        """
        h, w = mask.shape
        # Both comparisons reject non-finite v. A non-finite u must not count
        # as an ordinary side crop, even when v lies within the image.
        vertical = np.isfinite(u) & (v >= 0.) & (v < h-.5)
        inside = vertical & (u >= 0.) & (u < w-.5)
        if not mask.size:
            return np.zeros(shape[:-1], bool), np.zeros(shape, bool)
        complete = inside.all()
        if not complete:
            # Use a safe dummy index for rejected samples and clear it below.
            u, v = np.where(inside, u, 0.), np.where(inside, v, 0.)
        values = mask[np.rint(v).astype(np.intp), np.rint(u).astype(np.intp)]
        observed = values.astype(bool, copy=False) if values.dtype in (np.uint8, bool) else values >= .5
        if not complete:
            observed &= inside
        actual = observed.reshape(shape)
        if complete or not self.options.get("allow_side_clipping", True):
            return actual.all(axis=-1), actual
        accepted = observed | (vertical & ~inside)
        valid = (accepted.reshape(shape).all(axis=-1)
                 & (inside.reshape(shape).sum(axis=-1) >= (shape[-1]+1)//2)
                 & actual[..., shape[-1]//2])
        return valid, actual

    def _checked_band(self, points, half, projection, scale, mask, occlusion=None, *, check_sections=False):
        """Check the interior as well as every full-width cross section.

        Only the caller's explicit current wiper pixels may be unobserved;
        an ordinary segmentation gap or object hole is never filled here.
        """
        if (len(points) < 3 or not np.isfinite(points).all()
                or mask.ndim != 2 or not mask.size):
            return None
        h, w = mask.shape
        normal = self._normal(points)
        polygon = np.vstack((points+half*normal, (points-half*normal)[::-1]))
        pixels = np.column_stack(_project(projection, *polygon.T, scale))
        if not np.isfinite(pixels).all():
            return None
        # Rasterise inside the polygon's bounding box (one pixel of margin, so
        # the 3x3 erosion sees the same neighbours as on the full image). The
        # tests below are the same as on a full-size raster.
        scaled = np.rint(pixels*[w/projection.width, h/projection.height]).astype(np.int32)
        x0, y0 = max(int(scaled[:, 0].min())-1, 0), max(int(scaled[:, 1].min())-1, 0)
        x1, y1 = min(int(scaled[:, 0].max())+2, w), min(int(scaled[:, 1].max())+2, h)
        if x1 <= x0 or y1 <= y0:
            return None
        raster = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(raster, [scaled-[x0, y0]], 1)
        total = cv2.countNonZero(raster)
        if not total:
            return None
        hidden_full = None
        if occlusion is not None:
            blocked = np.asarray(occlusion)
            if blocked.ndim != 2 or not blocked.size:
                return None
            hidden_full = cv2.resize((blocked > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if (check_sections or np.any(pixels < 0.) or np.any(pixels[:, 0] >= projection.width-.5)
                or np.any(pixels[:, 1] >= projection.height-.5)):
            # Threshold the sampled pixels only. The producer may reuse its
            # mask buffer, so array identity cannot establish current support.
            support = mask if hidden_full is None else (mask >= .5) | hidden_full
            valid = self._width_support(points, normal, np.linspace(-half, half, 17),
                                        projection, scale, support)
            if not valid.all():
                return None
        local = mask[y0:y1, x0:x1]
        if local.dtype == np.uint8 and hidden_full is None:
            # Integer masks meet the 0.5 threshold exactly at nonzero pixels.
            # Count misses on the full raster and on its 3x3-eroded interior.
            unsupported = cv2.inRange(local, 0, 0)
            holes = cv2.countNonZero(cv2.bitwise_and(unsupported, raster))
            if (total-holes)/total < .99:
                return None
            interior = cv2.erode(raster, None)
            if cv2.countNonZero(cv2.bitwise_and(unsupported, interior)):
                return None
            return polygon, pixels
        covered = raster > 0
        hidden = None if hidden_full is None else hidden_full[y0:y1, x0:x1]
        visible = covered if hidden is None else covered & ~hidden
        if occlusion is not None:
            visible_fraction = float(visible.sum()/covered.sum())
            if (not np.any(covered & hidden)
                    or visible_fraction < float(self.options.get("wiper_bridge_min_visible_fraction", .55))):
                return None
        if not visible.any() or np.mean(local[visible] >= .5) < .99:
            return None
        interior = cv2.erode(raster, np.ones((3, 3), np.uint8)) > 0
        if hidden is not None:
            interior &= ~hidden
        if np.any(local[interior] < .5):
            return None
        return polygon, pixels

    def _width_support(self, points, normal, offsets, projection, scale, mask):
        h, w = mask.shape
        x = points[:, 0, None] + normal[:, 0, None] * offsets
        y = points[:, 1, None] + normal[:, 1, None] * offsets
        u, v = _project(projection, x.ravel(), y.ravel(), scale)
        valid, _ = self._section_support_uv(
            u * (w / projection.width), v * (h / projection.height), mask, x.shape)
        return valid

    def _transport(self, projection, scale, transform):
        if (self.tracked_points is None or self.tracked_projection is None
                or transform is None or not math.isfinite(scale)):
            return None
        try:
            matrix = np.asarray(transform, float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or np.linalg.cond(matrix) > 1e12):
                return None
            uv = np.column_stack(self.tracked_projection.ground_to_image(
                *(self.tracked_points/self.tracked_scale).T))
            moved = cv2.perspectiveTransform(uv[:, None, :], matrix)[:, 0]
            points = np.column_stack(projection.image_to_ground(*moved.T))*scale
        except (cv2.error, np.linalg.LinAlgError, TypeError, ValueError):
            return None
        before = np.linalg.norm(np.diff(self.tracked_points, axis=0), axis=1).sum()
        after = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        if (not np.isfinite(points).all() or np.any(points[:, 0] <= .2)
                or before <= 0 or not .75 <= after/before <= 1.25):
            return None
        return points

    def _supported_prefix(self, points, half, projection, scale, mask):
        """Retain the observed near band before a newly unsupported tail.

        Sparse cross-sections can miss an interior hole. Never bridge it or
        skip to the far side; a sufficiently long, fully checked prefix is
        still useful when the full candidate fails its raster check.
        """
        band = self._checked_band(points, half, projection, scale, mask, check_sections=True)
        if band is not None:
            return points, band
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        first = max(3, int(np.searchsorted(lengths, float(self.options.get("min_length_m", 3.))))+1)
        if first >= len(points):
            return None
        band = self._checked_band(points[:first], half, projection, scale, mask, check_sections=True)
        if band is None:
            return None
        lo, hi = first, len(points)
        while hi-lo > 1:
            middle = (lo+hi)//2
            checked = self._checked_band(points[:middle], half, projection, scale, mask, check_sections=True)
            if checked is None:
                hi = middle
            else:
                lo, band = middle, checked
        return points[:lo], band

    def _stabilize_extent(self, points, half, projection, scale, mask):
        """Expand newly visible range gradually, but drop lost support now.

        Lateral fit smoothing alone leaves a band flickering between a near
        and a distant start. Endpoints are constrained to this frame's range;
        no old unsupported part is ever retained to make it look continuous.
        """
        previous = self.geometry_points
        tau = float(self.options.get("endpoint_tau_s", .25))
        if (previous is None or self.geometry_dt is None or tau <= 0.
                or np.any(np.diff(previous[:, 0]) <= 1e-6)
                or np.any(np.diff(points[:, 0]) <= 1e-6)):
            return points, False
        overlap_near = max(float(points[0, 0]), float(previous[0, 0]))
        overlap_far = min(float(points[-1, 0]), float(previous[-1, 0]))
        if overlap_far-overlap_near < float(self.options.get("min_length_m", 3.)):
            return points, False
        # Endpoint history from a different road branch must not clip the
        # current turn to a small remnant or prolong the former direction.
        xx = np.linspace(overlap_near, overlap_far, 17)
        difference = np.interp(xx, points[:, 0], points[:, 1])-np.interp(xx, previous[:, 0], previous[:, 1])
        if np.percentile(np.abs(difference), 90.) > .75:
            return points, False
        alpha = 1.-math.exp(-max(self.geometry_dt, 0.)/tau)
        near = float(points[0, 0])
        far = float(points[-1, 0])
        if near < previous[0, 0]:
            near = max(near, float(previous[0, 0])+alpha*(near-float(previous[0, 0])))
        if far > previous[-1, 0]:
            far = min(far, float(previous[-1, 0])+alpha*(far-float(previous[-1, 0])))
        if near <= points[0, 0]+1e-8 and far >= points[-1, 0]-1e-8:
            return points, False
        xx = np.linspace(near, far, max(3, int(math.ceil((far-near)/.2))+1))
        candidate = np.column_stack((xx, np.interp(xx, points[:, 0], points[:, 1])))
        length = np.linalg.norm(np.diff(candidate, axis=0), axis=1).sum()
        if length < float(self.options.get("min_length_m", 3.)):
            return points, False
        band = self._checked_band(candidate, half, projection, scale, mask)
        if (band is None or np.ptp(band[1][:, 1]) < projection.height*
                float(self.options.get("min_visible_height_ratio", .08))):
            return points, False
        return candidate, True

    def _smooth_points(self, points, half, projection, scale, mask):
        previous = self.geometry_points
        tau = float(self.options.get("geometry_tau_s", .16))
        if (previous is None or tau <= 0 or self.geometry_dt is None
                or np.any(np.diff(previous[:, 0]) <= 1e-6)
                or np.any(np.diff(points[:, 0]) <= 1e-6)):
            return points, False
        overlap = (points[:, 0] >= previous[0, 0]) & (points[:, 0] <= previous[-1, 0])
        if overlap.sum() < max(3, .7*len(points)):
            return points, False
        old_y = np.interp(points[:, 0], previous[:, 0], previous[:, 1])
        difference = old_y-points[:, 1]
        # A real road change/reversal must not be dragged behind a former fit.
        if np.percentile(np.abs(difference[overlap]), 90.) > .75:
            return points, False
        current_curvature = np.median(2.*points[overlap, 1]/
            np.maximum(np.sum(points[overlap]*points[overlap], axis=1), 1e-6))
        previous_curvature = np.median(2.*old_y[overlap]/
            np.maximum(points[overlap, 0]**2+old_y[overlap]**2, 1e-6))
        # Curvature itself is not jitter: a steady bend still needs filtering.
        # Bypass history only for a real change, especially a turn reversal.
        if (abs(current_curvature-previous_curvature) >
                float(self.options.get("geometry_turn_curvature_1pm", .007))
                or current_curvature*previous_curvature < 0.
                and min(abs(current_curvature), abs(previous_curvature)) > .003):
            return points, False
        alpha = 1.-math.exp(-max(self.geometry_dt, 0.)/tau)
        candidate = points.copy()
        candidate[overlap, 1] += (1.-alpha)*difference[overlap]
        # Reject rather than clip an old path through today's verge or hole.
        if self._checked_band(candidate, half, projection, scale, mask, check_sections=True) is None:
            return points, False
        return candidate, bool(np.max(np.abs(candidate-points)) > 1e-8)

    def _near_reference(self, points, road, projection, scale):
        """Propose a vehicle-aligned connection to a currently observed verge.

        Junctions often expose only a far longitudinal edge. Its projected
        height must not make us discard the visible near pavement. The cubic
        joins that edge with matching tangent and a forward vehicle tangent;
        it grants no support: the usual full-width and interior checks must
        validate every displayed section against this frame's object-free mask.
        """
        if (not road.conf_parts.get("visible_verge")
                or np.any(np.diff(points[:, 0]) <= 1e-6)):
            return points
        near, _ = projection.image_to_ground(projection.cx, .97*projection.height)
        near = float(np.asarray(near).ravel()[0])*scale
        far = float(points[0, 0])
        gap = far-near
        if (not math.isfinite(near) or near <= 0. or gap < 3.
                or gap > float(self.options.get("near_connection_max_gap_m", 50.))):
            return points
        # Estimate the observed tangent over a physical span, not two noisy
        # contour pixels. Never extrapolate a backward/sideways branch.
        end = min(len(points)-1, max(2, int(np.searchsorted(points[:, 0], far+3.))))
        slope = (points[end, 1]-points[0, 1])/(points[end, 0]-far)
        if not math.isfinite(slope) or abs(slope) > 1.:
            return points
        y = float(points[0, 1])
        a, b = (3.*y-far*slope)/far**2, (far*slope-2.*y)/far**3
        xx = np.linspace(near, far, max(3, int(math.ceil(gap/.2))+1))[:-1]
        connection = np.column_stack((xx, a*xx**2+b*xx**3))
        return np.vstack((connection, points))

    def _bridge(self, road, t_s, speed_mps, occlusion, transported, projection, scale):
        maximum_age = float(self.options.get("wiper_bridge_max_age_s", .18))
        age = t_s-self.anchor_t if self.anchor_t is not None else math.inf
        mask = np.asarray(road.support_mask)
        current_target = np.array([self.last_result.target_x_m, self.last_result.target_y_m])
        current_curvature = (2.*current_target[1]/float(current_target@current_target)
            if np.isfinite(current_target).all() and current_target[0] > .2 else None)
        opposite_current_road = (current_curvature is not None and self.anchor_curvature is not None
            and current_curvature*self.anchor_curvature < 0.
            and min(abs(current_curvature), abs(self.anchor_curvature)) > .003)
        if (not self.options.get("enabled", True)
                or occlusion is None or not np.any(occlusion) or transported is None
                or opposite_current_road
                or not 0. < age <= maximum_age+1e-9
                or not math.isfinite(speed_mps)
                or speed_mps <= self.stop_threshold):
            return None
        half = .5*float(self.vehicle.get("width_m", self.options.get("width_m", 1.8)))+float(self.options.get("margin_m", .25))
        band = self._checked_band(transported, half, projection, scale, mask, occlusion)
        if band is None:
            return None
        polygon, pixels = band
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(transported, axis=0), axis=1))]
        length = float(lengths[-1])
        if (length < float(self.options.get("min_length_m", 3.))
                or np.ptp(pixels[:, 1]) < projection.height*float(self.options.get("min_visible_height_ratio", .08))):
            return None
        lookahead = min(length, max(float(self.options.get("preview_distance_m", 8.)),
            speed_mps*float(self.options.get("lookahead_time_s", 2.))-float(np.linalg.norm(transported[0]))))
        target = np.array([np.interp(lookahead, lengths, transported[:, k]) for k in range(2)])
        partial = bool(np.any(pixels[:, 0] < 0.) or np.any(pixels[:, 0] >= projection.width-.5))
        return RoadGuidanceOutput(valid=True, source="wiper_road_guidance",
            reason=f"雨刷短时道路跟踪 {age:.2f}秒；可见区域经本帧路面复核，非新道路观测"+
                   ("；侧缘出画，仅显示可见部分" if partial else ""),
            confidence=min(.5, self.anchor_confidence), speed_mps=speed_mps,
            center_ground=transported, polygon_ground=polygon, polygon_px=pixels,
            target_x_m=float(target[0]), target_y_m=float(target[1]),
            lookahead_m=float(np.linalg.norm(target)), distance_m=length, width_m=2.*half,
            observation_age_s=age, temporally_smoothed=False, partially_visible=partial)

    def update(self, road, t_s, speed_mps, occlusion_mask=None, transform=None, *, _search=None):
        if not math.isfinite(t_s):
            self.reset()
            return self._empty("当前帧时间无效")
        previous_t = self.previous_t
        if previous_t is not None and t_s == previous_t:
            return self.last_result
        # A low-rate camera can deliver consecutive usable frames more than 350 ms apart.
        if previous_t is not None and (t_s < previous_t or t_s-previous_t > max(.35, self.confirmation_gap)):
            self.reset()
            previous_t = None
        self.previous_t = t_s
        projection = road.path_camera if road.path_camera is not None else self.cam
        scale = self._scale(road, projection)
        transported = self._transport(projection, scale, transform) if self.tracked_t == previous_t else None
        self.geometry_points = transported
        self.geometry_dt = None if previous_t is None else t_s-previous_t
        if (self.geometry_points is None and previous_t is not None
                and self.tracked_t == previous_t and t_s-previous_t <= .15):
            self.geometry_points = self.tracked_points
        was_bridge = self.last_result.valid and self.last_result.source == "wiper_road_guidance"
        self.recovery_confirmed = bool(was_bridge and transported is not None
            and self.anchor_t is not None and t_s-self.anchor_t <= .25)
        saved_history = self.history.copy()
        current = self._current(road, t_s, speed_mps, _search)
        bridge = self._bridge(road, t_s, speed_mps, occlusion_mask, transported, projection, scale)
        shortened_by_wiper = bool(bridge is not None and current.valid and
            (current.distance_m < .8*bridge.distance_m
             or np.linalg.norm(current.center_ground[0]-bridge.center_ground[0]) > 1.5))
        if current.valid and not shortened_by_wiper:
            current.verge_evidence = collect_verge_evidence(road, projection, scale, None if was_bridge else transported)
            self.anchor_t, self.anchor_confidence = t_s, current.confidence
            self.anchor_curvature = 2.*current.target_y_m/(current.target_x_m**2+current.target_y_m**2)
            self.tracked_points = current.center_ground.copy()
        else:
            if bridge is not None:
                self.history = saved_history
                self.last_result = bridge
                self.tracked_points = transported
            else:
                self.tracked_points = None
        if self.tracked_points is not None:
            # Dynamic-horizon updates mutate the live camera in place. Keep
            # the previous frame's projection and calibration arrays intact.
            snapshot = copy(projection)
            for name in ("H", "dist"):
                values = getattr(projection, name, None)
                if values is not None:
                    setattr(snapshot, name, np.array(values, copy=True))
            self.tracked_t, self.tracked_projection, self.tracked_scale = t_s, snapshot, scale
        else:
            self.tracked_t = None
        return self.last_result

    def _runs(self, points, normal, shifts, offsets, samples, projection, scale, mask):
        """Full-width feasibility for one observed reference, independent of tracker history."""
        lateral = shifts[:, None] + offsets[None, :]
        h, w = mask.shape
        feasible = np.empty((len(points), len(shifts)), bool)
        step = max(1, 20_000//lateral.size) if _level_camera(projection) else len(points)
        for start in range(0, len(points), step):
            rows = slice(start, start+step)
            x = points[rows, 0, None, None] + normal[rows, 0, None, None] * lateral
            y = points[rows, 1, None, None] + normal[rows, 1, None, None] * lateral
            u, v = _project(projection, x.ravel(), y.ravel(), scale)
            valid, supported = self._section_support_uv(
                u * (w / projection.width), v * (h / projection.height), mask, x.shape)
            original_supported = supported[:, len(shifts)//2, len(offsets)//2]
            feasible[rows] = valid & original_supported[:, None]
        return _first_supported_runs(feasible, samples, float(self.options.get("min_length_m", 3.)))

    def _current(self, road, t_s, speed_mps, search=None):
        o = self.options
        if not o.get("enabled", True):
            self.anchor_t = self.anchor_curvature = None
            self.low_speed_active = False
            return self._empty("道路引导已关闭", False)
        # Unknown or physically invalid speed cannot drive the preview target.
        if not math.isfinite(speed_mps) or speed_mps < 0.:
            self.anchor_t = self.anchor_curvature = None
            self.low_speed_active = False
            return self._empty("当前车速缺失或无效，暂停道路引导")
        # A known stop is normal at a red light or after an obstacle. Discard
        # the moving corridor's confirmation once, then rebuild from this and
        # subsequent current frames. A long stationary wait therefore retains
        # guidance only when fresh pavement remains fully supported.
        # The crawl gate initially reports its display floor at a stop. Start
        # confirmation there, so expiry does not discard fresh observations.
        if speed_mps <= self.stop_threshold:
            if not self.low_speed_active:
                self.low_speed_active = True
                self.anchor_t = self.anchor_curvature = None
                return self._empty("低速或停车后，等待当前道路连续确认")
        else:
            self.low_speed_active = False
        cp = road.conf_parts
        if (not road.usable or road.status not in ("ok", "low")
                or not math.isfinite(road.confidence)
                or road.confidence < float(o.get("min_confidence", .45))
                or cp.get("verge_hold") or cp.get("motion_guided")):
            return self._empty("等待本帧可靠道路观测，不沿用历史走廊")
        projection = road.path_camera if road.path_camera is not None else self.cam
        try:
            scale = 1. if road.unit == "m" else float(self.height_m)/projection.height_m
        except (TypeError, ValueError, ZeroDivisionError):
            scale = math.nan
        if not math.isfinite(scale) or scale <= 0.:
            return self._empty("道路米制尺度缺失，无法换算道路建议转角")
        if road.ref_ground is not None:
            points = np.asarray(road.ref_ground, float)*scale
        elif (road.ref_coef is not None and math.isfinite(road.x_near)
              and math.isfinite(road.x_far) and road.x_far > road.x_near):
            xx = np.linspace(road.x_near, road.x_far, 129)
            points = np.column_stack((xx, polyval(road.ref_coef, xx)))*scale
        else:
            return self._empty("当前可见道路路径缺失")
        mask = np.asarray(road.support_mask)
        if (points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3
                or not np.isfinite(points).all() or mask.ndim != 2 or not mask.size):
            return self._empty("当前道路路径或路面支持无效")
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
        points = points[keep]
        if len(points) < 3 or points[-1, 0] <= points[0, 0]:
            return self._empty("道路路径方向或长度无效")
        before_connection = points
        points = self._near_reference(points, road, projection, scale)
        near_connected = points is not before_connection
        progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        distance = min(float(progress[-1]), float(o.get("max_distance_m", 25.)))
        samples = np.linspace(0., distance, max(3, int(distance/.20)+1))
        points = np.column_stack([np.interp(samples, progress, points[:, k]) for k in range(2)])
        normal = self._normal(points)
        width = float(self.vehicle.get("width_m", o.get("width_m", 1.8)))
        half = .5*width+float(o.get("margin_m", .25))
        if not math.isfinite(half) or half <= 0:
            return self._empty("道路引导带宽配置无效")
        # Every section must fit the full assumed width. Never narrow a band
        # into a thread to make a non-drivable shoulder look feasible.
        offsets = np.linspace(-half, half, 17)
        # A keep-right reference may run closer to a verge than half a car's
        # width. Search nearby centres on this same road before rejecting it.
        # Every candidate still has the full width and current-frame support.
        room = float(road.width)*scale if math.isfinite(road.width) else 0.
        max_shift = min(float(o.get("max_lateral_adjustment_m", 1.8)), .3*room)
        shifts = np.linspace(-max_shift, max_shift, 37) if max_shift > 0 else np.array([0.])
        # The two fits can describe the same observed road. Only pure width
        # and raster queries can be shared. Ranking and history remain local.
        if search is None:
            search = {}
        if 'runs' not in search:
            search['runs'] = self._runs(points, normal, shifts, offsets, samples, projection, scale, mask)
        candidates = search['runs']
        if not candidates:
            return self._empty("当前道路连续支持范围过短")
        # Ignore tiny isolated fragments before a usable visible section, but
        # never skip a meaningful supported section to reach across a hole.
        nearest = min(item[0] for item in candidates)
        candidates = [item for item in candidates if samples[item[0]]-samples[nearest] <= .4]
        previous = self.geometry_points
        previous_is_monotonic = (previous is not None
            and np.all(np.diff(previous[:, 0]) > 1e-6))

        # Compare parallel bands over the steering preview. A passing vehicle
        # can hide a far edge while the whole near path remains visible. Extra
        # metres beyond that target should not shift the entire path sideways.
        # Keep the full run for the width and raster checks and for display.
        preview = float(o.get("preview_distance_m", 8.))
        travel = speed_mps*float(o.get("lookahead_time_s", 2.))
        horizon = max(preview, travel-float(np.linalg.norm(points[nearest])))

        def candidate_score(item):
            start, end, shift, length = item
            continuity = 0.
            current = points[start:end]+normal[start:end]*shifts[shift]
            if previous_is_monotonic:
                overlap = (current[:, 0] >= previous[0, 0]) & (current[:, 0] <= previous[-1, 0])
                if overlap.sum() >= 3:
                    old_y = np.interp(current[overlap, 0], previous[:, 0], previous[:, 1])
                    continuity = _median_value(np.abs(current[overlap, 1]-old_y))
            delta = current[min(5, len(current)-1)]-current[0]
            slope = delta[1]/delta[0] if delta[0] > 1e-6 else 0.
            # A vehicle-centred circular arc has y ~= x*slope/2 near the
            # camera. Penalize lane-width translation, not genuine curvature.
            # This gives road and motion sources the same near-field origin.
            anchor_error = abs(current[0, 1]-.5*current[0, 0]*slope)
            return (min(length, horizon)-.5*abs(shifts[shift])-2.*(samples[start]-samples[nearest])
                    -float(o.get("ego_anchor_weight", 2.))*anchor_error
                    -float(o.get("lateral_continuity_weight", 1.5))*continuity)
        # Cross-sections alone can miss a small interior hole. Ranking such a
        # candidate first must not discard every other currently supported
        # parallel offset. Validate candidates before committing to the score.
        def check(first, stop, selected):
            key = first, stop, selected
            if key not in search:
                path = points[first:stop]+normal[first:stop]*shifts[selected]
                search[key] = path, self._supported_prefix(path, half, projection, scale, mask)
            return search[key]

        ranked = sorted(candidates, key=candidate_score, reverse=True)
        if o.get("topology_reasoning", False):
            # Detection first: score only full-width, raster-checked prefixes.
            # Raw extent beyond a hole must not win the relation ranking.
            validated = []
            for item in ranked:
                first, stop, selected, proposed_length = item
                candidate, checked = check(first, stop, selected)
                if (checked is not None and np.ptp(checked[1][1][:, 1]) >=
                        projection.height*float(o.get("min_visible_height_ratio", .08))):
                    checked_length = float(np.linalg.norm(np.diff(checked[0], axis=0), axis=1).sum())
                    score = validated_candidate_score(candidate_score(item), min(proposed_length, horizon),
                                                      checked[0], self.geometry_points)
                    score -= max(0., checked_length-horizon)
                    validated.append((score, (first, first+len(checked[0]), selected, proposed_length)))
            ranked = [item for _, item in sorted(validated, key=lambda pair: pair[0], reverse=True)]
        for first, stop, selected, _ in ranked:
            candidate, checked = check(first, stop, selected)
            if (checked is not None and np.ptp(checked[1][1][:, 1]) >=
                    projection.height*float(o.get("min_visible_height_ratio", .08))):
                break
        else:
            return self._empty("引导带内部存在未观测路面或障碍遮挡")
        # One parallel offset for the whole section cannot weave around a
        # local hole. The original reference itself must also stay observed.
        points = candidate
        if len(points) < 3:
            return self._empty("当前道路连续支持范围过短")
        adjusted_progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        within = adjusted_progress <= float(o.get("max_distance_m", 25.))+1e-9
        points = points[within]
        extent_smoothed = False
        if self.stabilize_extent:
            points, extent_smoothed = self._stabilize_extent(points, half, projection, scale, mask)
        points, lateral_smoothed = self._smooth_points(points, half, projection, scale, mask)
        smoothed = extent_smoothed or lateral_smoothed
        smoothed_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        points = points[smoothed_length <= float(o.get("max_distance_m", 25.))+1e-9]
        # The winning prefix has already passed every width and interior
        # check on this frame. Recompute both whenever its geometry changes.
        unchanged = np.array_equal(points, checked[0])
        if not unchanged:
            valid_width = self._width_support(points, self._normal(points), offsets, projection, scale, mask)
            failures = np.flatnonzero(~valid_width)
            if len(failures):
                points = points[:failures[0]]
        if len(points) < 3:
            return self._empty("调整后的完整车宽缺少当前路面支持")
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if length < float(o.get("min_length_m", 3.)):
            return self._empty("当前道路连续支持范围过短")
        if not unchanged:
            checked = self._supported_prefix(points, half, projection, scale, mask)
            if checked is None:
                return self._empty("引导带内部存在未观测路面或障碍遮挡")
        points, (polygon, pixels) = checked
        if unchanged:
            # Each tracker owns its published arrays, even for identical fits.
            points, polygon, pixels = points.copy(), polygon.copy(), pixels.copy()
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if np.ptp(pixels[:, 1]) < projection.height*float(o.get("min_visible_height_ratio", .08)):
            return self._empty("可见道路引导带过短，等待更多路面")
        # Select an actually visible target, looking ahead from the nearest
        # observed section. A low-speed 3m target would lie below this camera.
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        lookahead = min(length, max(preview, travel-float(np.linalg.norm(points[0]))))
        target = np.array([np.interp(lookahead, lengths, points[:, k]) for k in range(2)])
        if target[0] <= .2:
            return self._empty("道路预瞄目标不在车头前方")
        curvature = 2.*target[1]/float(target@target)
        # Confirm correspondence in angle space without making optical-flow
        # noise (which belongs to another model) veto current road evidence.
        recovery_age = t_s-self.anchor_t if self.anchor_t is not None else math.inf
        qualification = (0. < recovery_age <= float(o.get("confirmation_recovery_s", .20))+1e-9
                         and self.anchor_curvature is not None
                         and abs(curvature-self.anchor_curvature) <= .007
                         and (curvature*self.anchor_curvature >= 0.
                              or max(abs(curvature), abs(self.anchor_curvature)) < .003))
        recovered = bool(qualification or self.recovery_confirmed and self.history
            and abs(curvature-self.history[-1][1]) <= .007
            and (curvature*self.history[-1][1] >= 0.
                 or max(abs(curvature), abs(self.history[-1][1])) < .003))
        # Confirmation is about the direction of the road, not a fixed
        # curvature magnitude.  A real bend changes its fitted magnitude as
        # the vehicle advances and as the visible horizon moves.  Requiring
        # the magnitude to stay within 0.04 1/m turned those ordinary same-
        # direction updates into repeated confirmation loss at low analysis
        # rates.  A reversal still starts a new sequence, as does a time gap.
        # ``history`` is empty on the first usable frame and after a reset.
        # Keep the reversal check conditional so confirmation can start from
        # that frame without indexing an empty deque.
        direction_reversed = bool(
            self.history
            and curvature*self.history[-1][1] < 0.
            and min(abs(curvature), abs(self.history[-1][1])) > .003
        )
        if self.history and (interrupted(t_s, [stamp for stamp, _ in self.history], self.confirmation_gap)
                             or direction_reversed):
            self.history.clear()
            recovered = False
        self.history.append((t_s, curvature))
        while self.history and self.history[0][0] < t_s-self.confirmation_window-1e-9:
            self.history.popleft()
        confirmed = (recovered or len(self.history) >= 3
                     and t_s-self.history[0][0]+1e-9 >= float(o.get("confirm_s", .12)))
        partial = bool(np.any(pixels[:, 0] < 0.) or np.any(pixels[:, 0] >= projection.width-.5))
        self.last_result = RoadGuidanceOutput(
            valid=confirmed, confidence=min(road.confidence, .45) if partial else road.confidence, speed_mps=speed_mps,
            reason=(("本帧路面复核的路口近段连接；非未来3秒位移" if near_connected else
                     "本帧路面约束的可见道路引导；近车不可见段未外推；非未来3秒位移")+
                    ("；侧缘出画，仅显示可见部分" if partial else "")
                    if confirmed else "等待三帧连续道路观测"),
            center_ground=points, polygon_ground=polygon, polygon_px=pixels if confirmed else None,
            target_x_m=float(target[0]), target_y_m=float(target[1]),
            lookahead_m=float(np.linalg.norm(target)), distance_m=length,
            width_m=2.*half, observation_age_s=0., temporally_smoothed=smoothed,
            partially_visible=partial, near_connected=near_connected)
        return self.last_result

def visible_guidance_pair(preview, primary, preview_road, primary_road, t, speed, transform,
                          preview_occlusion, primary_occlusion):
    """Share geometric queries only inside this pair of updates on one exposure."""
    same = (preview_road is primary_road and type(preview) is type(primary) is VisibleRoadGuidance
            and preview.cam is primary.cam and preview.options is primary.options
            and preview.vehicle.get('width_m') == primary.vehicle.get('width_m')
            and (primary_road.unit == 'm' or preview.height_m == primary.height_m))
    options = {'_search': {}} if same else {}
    first = preview.update(preview_road, t, speed, occlusion_mask=preview_occlusion,
                           transform=transform, **options)
    second = primary.update(primary_road, t, speed, occlusion_mask=primary_occlusion,
                            transform=transform, **options)
    return first, second


class CrawlSpeedGate:
    """Speed handed to the road guidance while crawling and during a short stop.

    The speed readout is in whole km/h. A hairpin or a three-point turn is driven at
    0-3 km/h with short stops, and the corridor used to vanish every time the readout
    fell to 2 km/h or less. The guidance now runs from 1 km/h, and a stop of at most
    stop_hold_s after the vehicle last moved is treated as crawling: the corridor is
    still built from this frame's road only. The display floor must stay in
    the range that requires a verified start. A longer stop uses measured
    speed and rebuilds its confirmation from current pavement.
    """

    def __init__(self, cfg):
        options = cfg.get("road_guidance", {})
        crawl = options.get("crawl", {})
        self.enabled = bool(crawl.get("enabled", True))
        self.floor, self.hold_speed = _crawl_limits(cfg)
        self.hold = float(crawl.get("stop_hold_s", 5.))
        self.reset()

    def reset(self):
        self.moving_t = None
        self.held = False

    def update(self, speed_mps, t_s):
        self.held = False
        if not math.isfinite(speed_mps) or speed_mps < 0. or not math.isfinite(t_s):
            self.moving_t = None
            return speed_mps
        if speed_mps > self.floor:
            self.moving_t = t_s
            return speed_mps
        if (self.enabled and self.floor < self.hold_speed and self.moving_t is not None
                and 0. <= t_s-self.moving_t <= self.hold):
            self.held = True
            return self.hold_speed
        self.moving_t = None
        return speed_mps


class PavementSupportedMotionGuidance:
    """Show current motion only after this frame supports its full width.

    This spatial preview never alters the timed prediction or searches for a
    different turn direction. It is unavailable at low speed, during a model
    bridge, or without current accepted motion and pavement observations.
    """
    SOURCE = "pavement_supported_motion_preview"

    def __init__(self, cfg, cam, selfcal=None, vehicle=None, *, stabilize_extent=True):
        self.cam = cam
        self.height_m = (selfcal or {}).get("cam_height_m", math.nan)
        self.options = cfg.get("road_guidance", {})
        spatial_cfg = {**cfg, "road_guidance": {
            **self.options, "max_lateral_adjustment_m": 0.,
            "geometry_tau_s": 0., "lateral_continuity_weight": 0.,
            "confirmation_recovery_s": 0.}}
        self.visible = VisibleRoadGuidance(spatial_cfg, cam, selfcal, vehicle,
                                          stabilize_extent=stabilize_extent)

    def reset(self):
        self.visible.reset()

    def _empty(self, reason):
        self.reset()
        return RoadGuidanceOutput(
            enabled=bool(self.options.get("enabled", True)), source=self.SOURCE, reason=reason)

    def update(self, prediction, t_s, mask, current_speed_mps):
        if not self.options.get("enabled", True):
            return self._empty("路面支持的运动空间预览已关闭")
        speeds = (current_speed_mps, getattr(prediction, "speed_mps", math.nan),
                  getattr(prediction, "raw_speed_mps", math.nan))
        if not all(math.isfinite(value) and value > 2. for value in speeds):
            return self._empty("低速、静止或车速缺失，不使用运动趋势补充道路引导")
        if (prediction is None or not prediction.valid
                or prediction.source != "constant_speed_yaw"
                or prediction.motion_observation_status != "observed"
                or prediction.wiper_guard_active
                or not math.isfinite(prediction.motion_observation_age_s)
                or prediction.motion_observation_age_s > 1e-9
                or not math.isfinite(prediction.yaw_rate_deg_s)
                or not math.isfinite(prediction.yaw_rate_std_deg_s)
                or prediction.yaw_rate_std_deg_s < 0.
                or not math.isfinite(prediction.confidence)
                or prediction.confidence < float(self.options.get("min_confidence", .45))):
            return self._empty("当前运动观测不可靠或来自遮挡预测，不使用运动空间预览")
        try:
            scale = 1. if self.cam.calibrated else float(self.height_m)/self.cam.height_m
        except (TypeError, ValueError, ZeroDivisionError):
            scale = math.nan
        if not math.isfinite(scale) or scale <= 0.:
            return self._empty("当前运动预览米制尺度缺失")
        speed = float(prediction.speed_mps)
        maximum = min(25., float(self.options.get("max_distance_m", 25.)))
        yaw = float(prediction.yaw_rate_deg_s)
        if abs(yaw) > 1e-9:
            maximum = min(maximum, speed*80./abs(yaw))
        points, _ = constant_turn(speed, yaw, np.linspace(0., maximum/speed, 160))
        road = RoadGeometry(
            status="low", confidence=min(.55, prediction.confidence),
            unit=self.cam.unit, path_model="polyline", ref_ground=points/scale,
            path_camera=self.cam, support_mask=mask, width=4./scale)
        guidance = self.visible.update(road, t_s, current_speed_mps)
        return replace(guidance, source=self.SOURCE,
                       reason=(("当前运动趋势经本帧可见路面复核；空间预览，非3秒位移" if guidance.partially_visible else
                                "当前运动趋势经本帧完整路面带宽复核；空间预览，非3秒位移")
                               +("；侧缘出画，仅显示可见部分" if guidance.partially_visible else "")
                               if guidance.valid else guidance.reason))

