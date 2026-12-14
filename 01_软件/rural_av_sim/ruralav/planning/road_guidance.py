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
from ..geometry.poly import polyval
from .prediction import constant_turn
from .verge_confidence import collect as collect_verge_evidence
from .geometric_reasoning import validated_candidate_score


class VisibleRoadGuidance:
    def __init__(self, cfg, cam, selfcal=None, vehicle=None, *, stabilize_extent=True):
        self.options = cfg.get("road_guidance", {})
        self.confirmation_gap = float(self.options.get("max_gap_s", .15))
        self.confirmation_window = float(self.options.get("window_s", .30))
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

    def _empty(self, reason, enabled=True):
        self.history.clear()
        self.last_result = RoadGuidanceOutput(enabled=enabled, reason=reason)
        return self.last_result

    @staticmethod
    def _normal(points):
        tangent = np.gradient(points, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
        return np.column_stack((-tangent[:, 1], tangent[:, 0]))

    def _scale(self, road, projection):
        try:
            value = 1. if road.unit == "m" else float(self.height_m)/projection.height_m
        except (TypeError, ValueError, ZeroDivisionError):
            return math.nan
        return value if math.isfinite(value) and value > 0 else math.nan

    def _section_support(self, pixel, mask, shape):
        """Distinguish a camera side crop from an observed non-road pixel.

        Preserve the world-space vehicle width. At least half of each section,
        including its centre, must actually be visible and supported; only the
        horizontal camera border can crop the remainder. An interior pavement
        gap, object hole or vertical near-plane cut remains a hard failure.
        """
        h, w = mask.shape
        finite = np.isfinite(pixel).all(axis=1)
        vertical = finite & (pixel[:, 1] >= 0.) & (pixel[:, 1] < h-.5)
        inside = vertical & (pixel[:, 0] >= 0.) & (pixel[:, 0] < w-.5)
        observed = np.zeros(len(pixel), bool)
        ij = np.rint(pixel[inside]).astype(np.int32)
        observed[inside] = mask[ij[:, 1], ij[:, 0]] >= .5
        accepted = observed.copy()
        if self.options.get("allow_side_clipping", True):
            accepted |= vertical & ~inside
        seen = inside.reshape(shape)
        actual = observed.reshape(shape)
        valid = (accepted.reshape(shape).all(axis=-1)
                 & (seen.sum(axis=-1) >= (shape[-1]+1)//2)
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
        pixels = np.column_stack(projection.ground_to_image(*(polygon/scale).T))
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
        covered = raster > 0
        if not covered.any():
            return None
        hidden_full = None
        if occlusion is not None:
            blocked = np.asarray(occlusion)
            if blocked.ndim != 2 or not blocked.size:
                return None
            hidden_full = cv2.resize((blocked > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        clipped = bool(np.any(pixels < 0.) or np.any(pixels[:, 0] >= projection.width-.5)
                       or np.any(pixels[:, 1] >= projection.height-.5))
        if check_sections or clipped:
            sections = points[:, None, :]+normal[:, None, :]*np.linspace(-half, half, 17)[None, :, None]
            section_px = np.column_stack(projection.ground_to_image(*(sections.reshape(-1, 2)/scale).T))
            section_px *= [w/projection.width, h/projection.height]
            cached = getattr(self, "_support_cache", None)
            if cached is None or cached[0] is not mask:
                cached = self._support_cache = (mask, mask >= .5)
            support = cached[1] if hidden_full is None else cached[1] | hidden_full
            valid, _ = self._section_support(section_px, support, (len(points), 17))
            if not valid.all():
                return None
        local = mask[y0:y1, x0:x1]
        hidden = None if hidden_full is None else hidden_full[y0:y1, x0:x1]
        visible = covered if hidden is None else covered & ~hidden
        visible_fraction = float(visible.sum()/covered.sum())
        if occlusion is not None:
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
                or speed_mps <= float(self.options.get("min_speed_mps", .8))):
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

    def update(self, road, t_s, speed_mps, occlusion_mask=None, transform=None):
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
        current = self._current(road, t_s, speed_mps)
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

    def _current(self, road, t_s, speed_mps):
        o = self.options
        if not o.get("enabled", True):
            self.anchor_t = self.anchor_curvature = None
            return self._empty("道路引导已关闭", False)
        if not math.isfinite(speed_mps) or speed_mps <= float(o.get("min_speed_mps", .8)):
            self.anchor_t = self.anchor_curvature = None
            return self._empty("静止、极低速或当前车速缺失，暂停道路引导")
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
        tangent = np.gradient(points, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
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
        sections = (points[:, None, None, :]+normal[:, None, None, :]*
                    (shifts[None, :, None, None]+offsets[None, None, :, None]))
        ground = sections.reshape(-1, 2)/scale
        uv = np.column_stack(projection.ground_to_image(*ground.T))
        h, w = mask.shape
        pixel = uv*[w/projection.width, h/projection.height]
        feasible, supported = self._section_support(pixel, mask, (len(points), len(shifts), len(offsets)))
        original_supported = supported[:, len(shifts)//2, len(offsets)//2]
        feasible &= original_supported[:, None]
        candidates = []
        minimum_length = float(o.get("min_length_m", 3.))
        for selected in range(len(shifts)):
            ids = np.flatnonzero(feasible[:, selected])
            for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1):
                if len(run) < 3:
                    continue
                first, stop = int(run[0]), int(run[-1])+1
                length = float(samples[stop-1]-samples[first])
                if length >= minimum_length:
                    candidates.append((first, stop, selected, length))
                    break
        if not candidates:
            return self._empty("当前道路连续支持范围过短")
        # Ignore tiny isolated fragments before a usable visible section, but
        # never skip a meaningful supported section to reach across a hole.
        nearest = min(item[0] for item in candidates)
        candidates = [item for item in candidates if samples[item[0]]-samples[nearest] <= .4]
        def candidate_score(item):
            start, end, shift, length = item
            continuity = 0.
            previous = self.geometry_points
            if (previous is not None and np.all(np.diff(previous[:, 0]) > 1e-6)):
                current = points[start:end]+normal[start:end]*shifts[shift]
                overlap = (current[:, 0] >= previous[0, 0]) & (current[:, 0] <= previous[-1, 0])
                if overlap.sum() >= 3:
                    old_y = np.interp(current[overlap, 0], previous[:, 0], previous[:, 1])
                    continuity = float(np.median(np.abs(current[overlap, 1]-old_y)))
            current = points[start:end]+normal[start:end]*shifts[shift]
            delta = current[min(5, len(current)-1)]-current[0]
            slope = delta[1]/delta[0] if delta[0] > 1e-6 else 0.
            # A vehicle-centred circular arc has y ~= x*slope/2 near the
            # camera. Penalize lane-width translation, not genuine curvature.
            # This gives road and motion sources the same near-field origin.
            anchor_error = abs(current[0, 1]-.5*current[0, 0]*slope)
            return (length-.5*abs(shifts[shift])-2.*(samples[start]-samples[nearest])
                    -float(o.get("ego_anchor_weight", 2.))*anchor_error
                    -float(o.get("lateral_continuity_weight", 1.5))*continuity)
        # Cross-sections alone can miss a small interior hole. Ranking such a
        # candidate first must not discard every other currently supported
        # parallel offset. Validate candidates before committing to the score.
        ranked = sorted(candidates, key=candidate_score, reverse=True)
        if o.get("topology_reasoning", False):
            # Detection first: score only full-width, raster-checked prefixes.
            # Raw extent beyond a hole must not win the relation ranking.
            validated = []
            for item in ranked:
                first, stop, selected, proposed_length = item
                candidate = points[first:stop]+normal[first:stop]*shifts[selected]
                checked = self._supported_prefix(candidate, half, projection, scale, mask)
                if (checked is not None and np.ptp(checked[1][1][:, 1]) >=
                        projection.height*float(o.get("min_visible_height_ratio", .08))):
                    score = validated_candidate_score(candidate_score(item), proposed_length,
                                                     checked[0], self.geometry_points)
                    validated.append((score, (first, first+len(checked[0]), selected, proposed_length)))
            ranked = [item for _, item in sorted(validated, key=lambda pair: pair[0], reverse=True)]
        for first, stop, selected, _ in ranked:
            candidate = points[first:stop]+normal[first:stop]*shifts[selected]
            checked = self._supported_prefix(candidate, half, projection, scale, mask)
            if (checked is not None and np.ptp(checked[1][1][:, 1]) >=
                    projection.height*float(o.get("min_visible_height_ratio", .08))):
                break
        else:
            return self._empty("引导带内部存在未观测路面或障碍遮挡")
        # One parallel offset for the whole section cannot weave around a
        # local hole. The original reference itself must also stay observed.
        points = points+normal*shifts[selected]
        points, normal = points[first:stop], normal[first:stop]
        if len(points) < 3:
            return self._empty("当前道路连续支持范围过短")
        adjusted_progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        within = adjusted_progress <= float(o.get("max_distance_m", 25.))+1e-9
        points, normal = points[within], normal[within]
        extent_smoothed = False
        if self.stabilize_extent:
            points, extent_smoothed = self._stabilize_extent(points, half, projection, scale, mask)
        points, lateral_smoothed = self._smooth_points(points, half, projection, scale, mask)
        smoothed = extent_smoothed or lateral_smoothed
        smoothed_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        points = points[smoothed_length <= float(o.get("max_distance_m", 25.))+1e-9]
        # Width is measured normal to the adjusted path, not the original fit.
        tangent = np.gradient(points, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        sections = points[:, None, :]+normal[:, None, :]*offsets[None, :, None]
        uv = np.column_stack(projection.ground_to_image(*(sections.reshape(-1, 2)/scale).T))
        pixel = uv*[w/projection.width, h/projection.height]
        valid_width, _ = self._section_support(pixel, mask, (len(points), len(offsets)))
        failures = np.flatnonzero(~valid_width)
        if len(failures):
            points, normal = points[:failures[0]], normal[:failures[0]]
        if len(points) < 3:
            return self._empty("调整后的完整车宽缺少当前路面支持")
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if length < float(o.get("min_length_m", 3.)):
            return self._empty("当前道路连续支持范围过短")
        checked = self._supported_prefix(points, half, projection, scale, mask)
        if checked is None:
            return self._empty("引导带内部存在未观测路面或障碍遮挡")
        points, (polygon, pixels) = checked
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if np.ptp(pixels[:, 1]) < projection.height*float(o.get("min_visible_height_ratio", .08)):
            return self._empty("可见道路引导带过短，等待更多路面")
        # Select an actually visible target, looking ahead from the nearest
        # observed section. A low-speed 3m target would lie below this camera.
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        lookahead = min(length, max(float(o.get("preview_distance_m", 8.)),
                                  speed_mps*float(o.get("lookahead_time_s", 2.))-
                                  float(np.linalg.norm(points[0]))))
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
        if self.history and (t_s-self.history[-1][0] > self.confirmation_gap
                             or abs(curvature-self.history[-1][1]) > .04
                             or curvature*self.history[-1][1] < 0.
                             and min(abs(curvature), abs(self.history[-1][1])) > .003):
            self.history.clear()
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

class CrawlSpeedGate:
    """Speed handed to the road guidance while crawling and during a short stop.

    The speed readout is in whole km/h. A hairpin or a three-point turn is driven at
    0-3 km/h with short stops, and the corridor used to vanish every time the readout
    fell to 2 km/h or less. The guidance now runs from 1 km/h, and a stop of at most
    stop_hold_s after the vehicle last moved is treated as crawling: the corridor is
    still built from this frame's road only, it is just not switched off. A longer
    stop (red light, waiting) ends it as before.
    """

    def __init__(self, cfg):
        options = cfg.get("road_guidance", {})
        crawl = options.get("crawl", {})
        self.enabled = bool(crawl.get("enabled", True))
        self.floor = float(options.get("min_speed_mps", .8))
        self.hold = float(crawl.get("stop_hold_s", 5.))
        self.reset()

    def reset(self):
        self.moving_t = None
        self.held = False

    def update(self, speed_mps, t_s):
        self.held = False
        if not math.isfinite(speed_mps) or not math.isfinite(t_s):
            self.moving_t = None
            return speed_mps
        if speed_mps > self.floor:
            self.moving_t = t_s
            return speed_mps
        if (self.enabled and self.moving_t is not None and 0. <= t_s-self.moving_t <= self.hold):
            self.held = True
            return self.floor+.05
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

