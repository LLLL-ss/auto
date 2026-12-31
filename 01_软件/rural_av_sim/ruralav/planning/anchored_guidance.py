"""Vehicle-anchored display corridor with a fixed base.

The validated road guidance starts wherever this frame's reference line
crosses the camera's near ground limit. That start point moves with the
fitted reference and with every change of estimator, so the drawn band used
to slide at the image bottom.

This stage draws one continuous band whose base never moves:

* **Fixed base.** The bottom edge is the vehicle width on the vehicle's own
  heading line at the lowest visible ground row. Its two corners are fixed
  image pixels (computed once from the stable camera), so neither the fitted
  road, the estimator in use, nor the dynamic pitch can move it. The band
  leaves the base straight ahead and joins the guidance path with a cubic
  Hermite blend over ``blend_m``. The base is a display convention, not a
  measured lateral position; the removed offset is exported.
* **One path, several sources, in this order:** (1) validated road guidance,
  (2) the observed motion trend whose band lies on this frame's pavement,
  (3) the observed motion trend without pavement confirmation (road out of
  the narrow view), limited to ``hold_max_s`` and flagged
  ``pavement_unverified``, (4) the last drawn path, kept for at most
  ``coast_s`` when no current observation exists (wiper sweep), flagged and
  aged. Nothing is drawn beyond those limits.
* **Continuity.** The centre line is low-pass filtered per station and the
  drawn length is filtered (3-frame median, bounded grow/shrink rate), so a
  one-frame pavement dropout or a source switch does not make the band jump.

Beyond the blend, the band of a road source is re-checked against this
frame's pavement mask and cut where it is not supported. Inside the blend the
band is the vehicle's own immediate path; its pavement fraction is reported
(``near_pavement_fraction``) instead of being used to move the base.
The timed 3 s motion forecast stays independent.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from ..types import RoadGuidanceOutput
from .prediction import constant_turn

SOURCE = "motion_trend_guidance"


class VehicleAnchoredGuidance:
    def __init__(self, cfg, cameras, selfcal=None, vehicle=None):
        self.road_options = cfg.get("road_guidance", {})
        self.options = self.road_options.get("vehicle_anchor", {}) or {}
        self.road_bottom = float(cfg.get("road", {}).get("roi_bottom_ratio", 1.))
        self.restart_speed = float(cfg.get("steering_wheel", {}).get("corridor_control", {})
                                   .get("low_speed", {}).get("min_speed_mps", .8))
        # The image analyser runs at roughly 4–5 frames/s in live and CARLA
        # modes.  Keep all continuity decisions on the same configured gap so
        # one slow analysis interval does not discard a valid corridor.
        self.max_gap = float(self.road_options.get("max_gap_s", .35))
        self.cameras = [camera for camera in cameras if camera is not None]
        self.height_m = (selfcal or {}).get("cam_height_m", math.nan)
        self.vehicle = vehicle or {}
        self.body = .5*float(self.vehicle.get("width_m", self.road_options.get("width_m", 1.8)))
        self.half = self.body+float(self.road_options.get("margin_m", .25))
        self.base_u = None            # fixed pixel columns of the base corners (left, right)
        self.boxes = []               # this frame's detected objects (image pixels)
        self.reset()

    @property
    def enabled(self):
        return bool(self.options.get("enabled", True))

    def reset(self):
        self.previous = None          # (x stations, y) of the last displayed centre
        self.previous_t = None
        self.last_raw = None
        self.extent = None            # displayed length along x beyond the base
        self.extents = deque(maxlen=max(1, int(self.options.get("length_median_frames", 3))))
        self.unverified_start = None  # start of the current pavement-unverified stretch
        self.yaws = deque()           # recent observed yaw rates (t, deg/s) for the measured arc
        self.last = None              # last drawn band from a current observation

    # ------------------------------------------------------------------ utils
    def _scale(self, camera):
        try:
            value = 1. if camera.calibrated else float(self.height_m)/camera.height_m
        except (TypeError, ValueError, ZeroDivisionError):
            return math.nan
        return value if math.isfinite(value) and value > 0 else math.nan

    def _project(self, camera, scale, points):
        return np.column_stack(camera.ground_to_image(*(np.asarray(points, float)/scale).T))

    def _camera_for(self, guidance):
        """Pick the projection that reproduces the source polygon (cameras differ by dynamic pitch)."""
        polygon = None if guidance.polygon_ground is None else np.asarray(guidance.polygon_ground, float)
        pixels = None if guidance.polygon_px is None else np.asarray(guidance.polygon_px, float)
        best, error = None, math.inf
        for camera in self.cameras:
            scale = self._scale(camera)
            if not math.isfinite(scale):
                continue
            if polygon is None or pixels is None or polygon.shape != pixels.shape:
                return camera, scale
            uv = self._project(camera, scale, polygon)
            ok = np.isfinite(uv).all(axis=1) & np.isfinite(pixels).all(axis=1)
            if not ok.any():
                continue
            value = float(np.median(np.linalg.norm(uv[ok]-pixels[ok], axis=1)))
            if value < error:
                best, error = (camera, scale), value
                if error == 0.:  # Exact match. Later projections cannot improve this tie.
                    break
        return best if best is not None else (None, math.nan)

    def _base(self, camera, scale):
        """Ground position of the fixed base corners (left, right) for this frame's camera."""
        row = float(self.options.get("bottom_row_ratio", .995))*camera.height
        if not self.options.get("lock_base", True):
            x, _ = camera.image_to_ground(camera.cx, row)
            x = float(np.asarray(x).ravel()[0])*scale
            if not math.isfinite(x) or x <= 0:
                return None
            return np.array([[x, self.half], [x, -self.half]])
        if self.base_u is None:
            # The last camera is the stable one (no dynamic pitch) when two are given.
            for reference in reversed(self.cameras):
                s = self._scale(reference)
                if not math.isfinite(s):
                    continue
                x, _ = reference.image_to_ground(reference.cx, row)
                x = float(np.asarray(x).ravel()[0])*s
                if not math.isfinite(x) or x <= 0:
                    continue
                uv = self._project(reference, s, [[x, self.half], [x, -self.half]])
                if np.isfinite(uv).all():
                    self.base_u = (float(uv[0, 0]), float(uv[1, 0]))
                    break
        if self.base_u is None:
            return None
        gx, gy = camera.image_to_ground(np.array(self.base_u), np.array([row, row]))
        corners = np.column_stack((gx, gy))*scale
        if not np.isfinite(corners).all() or np.any(corners[:, 0] <= 0):
            return None
        return corners

    @staticmethod
    def _monotonic(points, max_heading_deg=70.):
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 2 or not np.isfinite(points).all():
            return None
        step = np.diff(points, axis=0)
        norm = np.linalg.norm(step, axis=1)
        forward = step[:, 0] > math.cos(math.radians(max_heading_deg))*np.maximum(norm, 1e-9)
        bad = np.flatnonzero(~forward)
        stop = int(bad[0])+1 if len(bad) else len(points)
        points = points[:stop]
        return points if len(points) >= 2 else None

    # ----------------------------------------------------------- core shaping
    def _pin(self, source_points, x0, maximum, start_y=0.):
        """Return centre samples (x stations, y) leaving the base straight ahead, and the removed offset."""
        points = self._monotonic(source_points)
        if points is None:
            return None, math.nan
        far = min(float(points[-1, 0]), x0+maximum)
        if far-x0 < float(self.road_options.get("min_length_m", 3.)):
            return None, math.nan
        stations = np.arange(x0, far+1e-9, float(self.options.get("station_m", .25)))
        if len(stations) < 3:
            return None, math.nan
        if points[0, 0] > x0:
            # Source starts beyond the camera's near limit: extend it back along its first tangent.
            end = min(len(points)-1, max(1, int(np.searchsorted(points[:, 0], points[0, 0]+2.))))
            slope = (points[end, 1]-points[0, 1])/max(points[end, 0]-points[0, 0], 1e-6)
            slope = float(np.clip(slope, -1., 1.))
            y = np.where(stations < points[0, 0], points[0, 1]+slope*(stations-points[0, 0]),
                         np.interp(stations, points[:, 0], points[:, 1]))
        else:
            y = np.interp(stations, points[:, 0], points[:, 1])
        offset = float(y[0])-start_y
        blend = float(self.options.get("blend_m", 8.))
        i1 = int(np.searchsorted(stations, min(x0+blend, float(stations[-1]))-1e-9))
        i1 = min(max(i1, 2), len(stations)-1)
        x1 = float(stations[i1])
        lo, hi = max(0, i1-2), min(len(stations)-1, i1+2)
        m1 = float((y[hi]-y[lo])/max(stations[hi]-stations[lo], 1e-6))
        p1 = float(y[i1])
        h = x1-x0
        t = (stations[:i1+1]-x0)/h
        # Zero slope at the base: the bottom edge stays square to the vehicle axis.
        h00, h01, h11 = 2*t**3-3*t**2+1, -2*t**3+3*t**2, t**3-t**2
        y = y.copy()
        y[:i1+1] = h00*start_y+h01*p1+h11*h*m1
        return np.column_stack((stations, y)), offset

    def _smooth(self, centre, t_s):
        tau = float(self.options.get("tau_s", .2))
        previous, previous_t = self.previous, self.previous_t
        smoothed = False
        if (previous is not None and previous_t is not None and tau > 0.
                and 0. < t_s-previous_t <= self.max_gap):
            xs, ys = previous
            inside = (centre[:, 0] >= xs[0]) & (centre[:, 0] <= xs[-1])
            if inside.sum() >= 3:
                alpha = 1.-math.exp(-(t_s-previous_t)/tau)
                old = np.interp(centre[inside, 0], xs, ys)
                delta = np.zeros(len(centre))
                current = centre[inside, 1]
                if self.last_raw is not None:
                    # Opposite frame-to-frame errors on the same stations
                    # cancel. A persistent bend gets the normal response from
                    # its second sample. Never invent stations beyond either fit.
                    raw = self.last_raw
                    x = centre[inside, 0]
                    prior = np.interp(x, raw[:, 0], raw[:, 1])
                    alternates = ((x >= raw[0, 0]) & (x <= raw[-1, 0])
                                  & ((current-old)*(prior-old) < 0.)
                                  & (np.abs(current-prior) <= .75))
                    current = np.where(alternates, .5*(current+prior), current)
                delta[inside] = old + alpha*(current-old) - centre[inside, 1]
                # Newly visible range beyond the previous one keeps the last
                # correction instead of stepping back to the raw source.
                ids = np.flatnonzero(inside)
                delta[:ids[0]] = delta[ids[0]]
                delta[ids[-1]+1:] = delta[ids[-1]]
                start = centre[0, 1]
                centre = centre.copy()
                centre[:, 1] += delta
                centre[0, 1] = start      # the base itself is never filtered away
                smoothed = True
        return centre, smoothed

    def _extend(self, centre, t_s, speed_mps, far_limit):
        """Continue a road band that ends earlier than the last drawn one along that last path.

        The source band is often cut for a single frame (a wiper, a passing
        object, a weak far edge). The continuation is only a candidate: the
        caller re-checks it against this frame's pavement and drops what is
        not supported, so the length changes gradually instead of jumping.
        """
        if (not self.options.get("extend_with_previous", True) or self.previous is None
                or self.previous_t is None or not 0. < t_s-self.previous_t <= self.max_gap):
            return centre
        xs, ys = self.previous
        if math.isfinite(speed_mps):
            xs = xs-max(speed_mps, 0.)*(t_s-self.previous_t)      # the vehicle has moved forward
        end = float(centre[-1, 0])
        step = float(self.options.get("station_m", .25))
        stations = np.arange(end+step, min(float(xs[-1]), far_limit)+1e-9, step)
        if len(stations) < 2 or end < xs[0]:
            return centre
        # A translated straight tail after a bend can still lie entirely on
        # asphalt in a neighbouring lane. Check the tangents before joining.
        span = min(1., end-centre[0, 0], stations[-1]-end)
        incoming = centre[-1, 1]-np.interp(end-span, centre[:, 0], centre[:, 1])
        outgoing = np.interp(end+span, xs, ys)-np.interp(end, xs, ys)
        if abs(incoming-outgoing) > .1*span:
            return centre
        shift = float(centre[-1, 1]-np.interp(end, xs, ys))
        return np.vstack((centre, np.column_stack((stations, np.interp(stations, xs, ys)+shift))))

    def _smooth_join(self, centre):
        """Round seams on the uniform metric grid before checking both edges."""
        step = float(self.options.get("station_m", .25))
        sigma = .75 / step
        radius = min(len(centre)-1, int(math.ceil(3.*sigma)))
        # Odd reflection preserves both endpoints and a straight line of any slope.
        y = np.pad(centre[:, 1], radius, mode="reflect", reflect_type="odd")
        filtered = cv2.GaussianBlur(y[:, None], (1, 2*radius+1), sigma)[radius:-radius, 0]
        result = centre.copy()
        result[1:-1, 1] = filtered[1:-1]
        return result

    def _sides(self, centre, corners):
        """Left/right edges; the first cross-section is exactly the fixed base."""
        tangent = np.gradient(centre, axis=0)
        tangent[0] = (1., 0.)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        # The base width in metres follows the fixed pixels; fade to the nominal width.
        blend = max(float(self.options.get("blend_m", 8.)), 1e-6)
        t = np.clip((centre[:, 0]-centre[0, 0])/blend, 0., 1.)
        half0 = .5*float(np.linalg.norm(corners[0]-corners[1]))
        fade = 2.*t**3-3.*t**2+1.
        half = self.half+(half0-self.half)*fade
        left, right = centre+half[:, None]*normal, centre-half[:, None]*normal
        left[0], right[0] = corners[0], corners[1]
        return left, right, normal

    def _blocked(self, left, right, camera, scale):
        """Index of the first cross-section that touches a detected object box (len if none)."""
        if not self.boxes or not len(left):
            return len(left)
        # Vehicle body width, without the safety margin: an object beside the
        # path (a parked car) must not shorten the band.
        inset = .5*(1.-self.body/self.half)
        # A perspective projection maps a line to a line. With lens distortion
        # follow the projected curve with four subsegments between each
        # original pair of vertices, keeping all seven original contacts.
        samples = 25 if camera.dist is not None else 2
        weights = np.linspace(inset, 1.-inset, samples)[None, :, None]
        ground = left[:, None, :]*(1.-weights)+right[:, None, :]*weights
        uv = self._project(camera, scale, ground.reshape(-1, 2)).reshape(ground.shape)
        a, b = uv[:, :-1], uv[:, 1:]
        # A homography can cross infinity in either direction. Clip each
        # branch in ground coordinates before testing its visible segments.
        # For a pinhole only the part in front of the camera can be seen.
        station = None
        if camera.H is not None or not np.isfinite(uv).all():
            if camera.H is None:
                normal = np.array([math.cos(camera.yaw), math.sin(camera.yaw)])*math.cos(camera.pitch)
                depth = ground @ normal / scale + camera.height_m*math.sin(camera.pitch)
                planes = (depth,)
                near = 1.e-6
            else:
                row = np.linalg.inv(camera.H)[2]
                depth = ground @ row[:2] / scale + row[2]
                planes = (depth, -depth)
                near = 1.e-12
            sections = []
            for z in planes:
                p, q = z[:, :-1], z[:, 1:]
                crossing = (p >= near) != (q >= near)
                if not crossing.any():
                    continue
                # Keep the finite endpoint and intersect the other end with
                # the near plane. Never connect points across a projection pole.
                u, v = ground[:, :-1][crossing], ground[:, 1:][crossing]
                # Interpolating exactly on the cutoff can round back onto
                # the invalid side. Bound the rounding by the segment depths.
                z0, z1 = p[crossing], q[crossing]
                padding = 32.*np.finfo(float).eps*np.maximum(np.abs(z0), np.abs(z1))
                t = np.clip((near+padding-z0)/(z1-z0), 0., 1.)
                edge = self._project(camera, scale, u+t[:, None]*(v-u))
                end = np.where((p[crossing] >= near)[:, None], a[crossing], b[crossing])
                sections.append((np.nonzero(crossing)[0], end, edge))
            if sections:
                valid = (depth[:, :-1] >= near) & (depth[:, 1:] >= near)
                if camera.H is not None:
                    valid |= (depth[:, :-1] <= -near) & (depth[:, 1:] <= -near)
                sections.append((np.nonzero(valid)[0], a[valid], b[valid]))
                station, a, b = (np.concatenate(parts) for parts in zip(*sections))

        # Separating axis test for a closed segment and an axis-aligned box:
        # the image axes and the segment normal. Keep subpixel coordinates
        # (cv2.clipLine rounds to integers). Only clip the box to the image.
        low, high = np.minimum(a, b), np.maximum(a, b)
        dx, dy = np.moveaxis(b-a, -1, 0)
        tol = 32.*np.finfo(float).eps*max(camera.width, camera.height)
        hit = np.zeros(dx.shape, bool)
        for x1, y1, x2, y2 in self.boxes:
            x1, y1 = max(x1, 0.), max(y1, 0.)
            x2, y2 = min(x2, camera.width), min(y2, camera.height)
            if x2 < x1 or y2 < y1:
                continue
            overlap = ((low[..., 0] <= x2+tol) & (high[..., 0] >= x1-tol)
                       & (low[..., 1] <= y2+tol) & (high[..., 1] >= y1-tol))
            if overlap.any():
                x, y = .5*(x1+x2)-a[..., 0], .5*(y1+y2)-a[..., 1]
                radius = np.abs(dx)*(.5*(y2-y1)+tol) + np.abs(dy)*(.5*(x2-x1)+tol)
                hit |= overlap & (np.abs(dx*y-dy*x) <= radius)
        if station is not None:
            return int(station[hit].min(initial=len(left)))
        ids = np.flatnonzero(hit.any(axis=1))
        return int(ids[0]) if len(ids) else len(left)

    def _fraction(self, pixels, camera, mask, *, bottom=None):
        h, w = mask.shape
        # Clip after computing the projection scale. The bonnet exclusion
        # crops the raster, it must never rescale the observed pavement.
        mask = mask[:bottom]
        raster = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(raster, [np.rint(pixels*[w/camera.width, h/camera.height]).astype(np.int32)], 1)
        total = cv2.countNonZero(raster)
        if not total:
            return math.nan, raster
        # A binary raster minus unsigned support saturates at zero exactly
        # where the road reaches 0.5, including masks encoded as 2 or 255.
        support = mask if mask.dtype == np.uint8 else (mask >= .5).astype(np.uint8)
        misses = cv2.countNonZero(cv2.subtract(raster, support))
        return (total-misses)/total, raster

    def _covered(self, pixels, camera, mask, *, bottom=None):
        """Same rule as the source band: visible pixels on this frame's pavement, interior fully."""
        fraction, raster = self._fraction(pixels, camera, mask, bottom=bottom)
        if not math.isfinite(fraction) or fraction < .99:
            return False
        # Erosion is a subset of this exact raster. Even one missing pixel
        # still needs the interior test, including the clipped bonnet row.
        if fraction == 1.:
            return True
        interior = cv2.erode(raster, None)
        if mask.dtype == np.uint8:
            return not cv2.countNonZero(cv2.subtract(interior, mask[:bottom]))
        return bool(np.all(mask[:bottom][interior > 0] >= .5))

    def _support(self, centre, corners, camera, scale, mask, mode):
        """Number of leading stations supported by this frame, and the near pavement fraction.

        mode "source": the path is a validated road band; the blend zone is the
        vehicle's own immediate path and is not gated, the part beyond it must
        be on pavement (longest supported prefix, never shorter than the blend).
        mode "motion": the whole band must be on pavement (the blend zone may
        graze a verge with its safety margin); otherwise 0.
        mode "free": no pavement check.
        Always cut where the centre leaves the image.
        """
        uv = self._project(camera, scale, centre)
        inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0.) & (uv[:, 0] < camera.width-.5)
                  & (uv[:, 1] >= 0.) & (uv[:, 1] < camera.height+.5))
        out = np.flatnonzero(~inside)
        stop = int(out[0]) if len(out) else len(centre)
        minimum = float(self.road_options.get("min_length_m", 3.))
        first = int(np.searchsorted(centre[:, 0]-centre[0, 0], minimum))+1
        if stop < 3:
            return 0, math.nan
        left, right, _ = self._sides(centre[:stop], corners)
        blocked = self._blocked(left, right, camera, scale)
        if blocked < stop:
            # An object stands in the band: draw only up to it, also when that is
            # shorter than the usual minimum (a vehicle close ahead), never onto it.
            gap = int(round(float(self.options.get("object_gap_m", .5))/float(self.options.get("station_m", .25))))
            stop = blocked-gap
            short = int(np.searchsorted(centre[:, 0]-centre[0, 0], float(self.options.get("object_min_length_m", 1.))))+1
            if stop < max(short, 3):
                return 0, math.nan
            first = min(first, stop)
            left, right = left[:stop], right[:stop]
        elif stop < max(first, 3):
            return 0, math.nan
        k = int(np.searchsorted(centre[:stop, 0], centre[0, 0]+float(self.options.get("blend_m", 8.)), side="right"))
        k = max(3, min(k, stop))
        near = math.nan
        if mask is not None:
            body = self.body/self.half
            mid = .5*(left[:k]+right[:k])
            px = self._project(camera, scale, np.vstack((mid+body*(left[:k]-mid), (mid+body*(right[:k]-mid))[::-1])))
            if np.isfinite(px).all():
                near, _ = self._fraction(px, camera, mask)
        if mode == "free" or mask is None:
            return stop, near

        def far_ok(n, start):
            if n-start < 2:
                return True
            px = self._project(camera, scale, np.vstack((left[start:n], right[start:n][::-1])))
            return bool(np.isfinite(px).all()) and self._covered(px, camera, mask)

        if mode == "motion":
            h, w = mask.shape
            ij = np.rint(uv[:stop]*[w/camera.width, h/camera.height]).astype(np.int64)
            ij[:, 0] = np.clip(ij[:, 0], 0, w-1)
            ij[:, 1] = np.clip(ij[:, 1], 0, h-1)
            off = mask[ij[:, 1], ij[:, 0]] < .5
            run = int(self.options.get("off_road_run", 3))
            if off.any():
                hits = np.flatnonzero(np.convolve(off.astype(int), np.ones(run, int), "valid") >= run)
                if len(hits):
                    stop = min(stop, int(hits[0]))
            if stop < max(first, 3) or off[:max(1, min(stop, 4))].any():
                return 0, near
            near_min = float(self.options.get("near_min_support", .97))

            def ok(n):
                whole = self._project(camera, scale, np.vstack((left[:n], right[:n][::-1])))
                if not np.isfinite(whole).all():
                    return False
                if self._covered(whole, camera, mask):
                    return True
                kk = min(k, n)
                c = .5*(left[:kk]+right[:kk])
                px = self._project(camera, scale, np.vstack((c+body*(left[:kk]-c), (c+body*(right[:kk]-c))[::-1])))
                if not np.isfinite(px).all():
                    return False
                fraction, _ = self._fraction(px, camera, mask)
                return math.isfinite(fraction) and fraction >= near_min and far_ok(n, kk-1)
            low = first
        else:
            def ok(n):
                return far_ok(n, k-1)
            low = min(k, stop)
        k = min(k, stop)
        if ok(stop):
            return stop, near
        if mode == "motion" and not ok(low):
            return 0, near
        lo, hi = low, stop
        while hi-lo > 1:
            middle = (lo+hi)//2
            if ok(middle):
                lo = middle
            else:
                hi = middle
        return lo, near

    def _restart_support(self, guidance, centre, corners, camera, scale, mask):
        """Return full-width verification and a separate veto for missing visible pavement."""
        if (mask is None or not mask.size or guidance.pavement_unverified
                or guidance.observation_age_s != 0.
                or guidance.source not in ('visible_road_guidance', 'painted_lane', 'visual_fork')):
            return False, True
        station = float(self.options.get('station_m', .25))
        x = guidance.target_x_m
        if (not centre[0, 0] < x <= centre[-1, 0]+station
                or abs(np.interp(x, *centre.T)-guidance.target_y_m) > self.half-self.body):
            return False, True
        # A fixed display base may lie on the bonnet. Do not skip a hole in
        # the road to find the first supported section. Only use the fixed ROI.
        end = int(np.searchsorted(centre[:, 0], x))+1
        left, right, _ = self._sides(centre, corners)
        a, b = (self._project(camera, scale, side[:end]) for side in (left, right))
        visible = np.flatnonzero(np.maximum(a[:, 1], b[:, 1]) <= camera.height*self.road_bottom)
        if len(visible) < 3:
            return False, True
        start = int(visible[0])
        if x-centre[start, 0] < float(self.road_options.get('min_length_m', 3.)):
            return False, True
        # Ground stations are 25 cm apart. Starting at the first one above
        # the ROI edge can miss an entire strip of ground in front of the
        # bonnet. Clip the full projected polygon at the actual image row.
        bottom = int(mask.shape[0] * self.road_bottom)
        px = np.vstack((a, b[::-1]))
        if bottom <= 0 or not np.isfinite(px).all() or not self._covered(px, camera, mask, bottom=bottom):
            return False, True
        # A low camera can have both near edges outside the image. Visible
        # pavement alone never proves that the entire vehicle width fits.
        full = not guidance.partially_visible and np.all((px >= 0.) & (px < [camera.width-.5, camera.height]))
        return bool(full), False

    def _length(self, supported_m, available_m, t_s, speed_mps):
        """Displayed length: 3-frame median of the supported length with bounded grow/shrink rates."""
        self.extents.append(supported_m)
        target = float(np.median(self.extents)) if len(self.extents) == self.extents.maxlen else supported_m
        value = target
        if self.extent is not None and self.previous_t is not None and 0. < t_s-self.previous_t <= self.max_gap:
            dt = t_s-self.previous_t
            grow = float(self.options.get("length_grow_mps", 20.))*dt
            # A 200–350 ms interval used to reveal 4–7 m of far road in
            # one exposure. Limit jumps at low speed, while still allowing
            # expansion at camera rate. Loss of support always wins below.
            if math.isfinite(speed_mps):
                grow = min(grow, max(1., speed_mps*dt))
            shrink = float(self.options.get("length_shrink_mps", 40.))*dt
            value = float(np.clip(target, self.extent-shrink, self.extent+grow))
        return min(value, supported_m, available_m)

    def _polygon(self, centre, corners, camera, scale):
        left, right, _ = self._sides(centre, corners)
        polygon = np.vstack((left, right[::-1]))
        pixels = self._project(camera, scale, polygon)
        if not np.isfinite(pixels).all():
            return None
        if np.ptp(pixels[:, 1]) < camera.height*float(self.road_options.get("min_visible_height_ratio", .04)):
            return None
        partial = bool(np.any(pixels[:, 0] < 0.) or np.any(pixels[:, 0] >= camera.width-.5))
        length = float(np.sum(np.linalg.norm(np.diff(centre, axis=0), axis=1)))
        return polygon, pixels, length, partial

    def _trim(self, built, centre, camera, scale, mask, *, starting=False):
        """Crawling: pull the sides of the near band in to this frame's pavement edge.

        The first metres of the band are the fixed base and are not checked against the
        pavement, because at speed the vehicle really passes there. In a hairpin driven at
        walking pace it does not: the road leaves the view sideways and the fixed base
        covers the kerb and the ditch beside it. Each near cross-section then keeps only
        the part that is pavement, counted outwards from its centre; a section whose
        centre is off the pavement keeps a narrow strip, so the band stays in one piece.
        Sections outside the image and beyond the blend zone are left as they are.
        """
        if mask is None or built is None:
            return built
        # _polygon already constructed these sides for this exact prefix.
        # Keep the original polygon intact in case the trim is rejected.
        left, right = np.split(built[0].copy(), 2)
        right = right[::-1]
        near = centre[:, 0]-centre[0, 0] <= float(self.options.get("blend_m", 8.))+1e-9
        steps = np.linspace(0., 1., 9)
        h, w = mask.shape
        changed = False
        for side in (left, right):
            points = centre[:, None, :]+steps[None, :, None]*(side-centre)[:, None, :]
            uv = self._project(camera, scale, points.reshape(-1, 2)).reshape(len(centre), len(steps), 2)
            seen = (np.isfinite(uv).all(axis=2) & (uv[..., 0] >= 0.) & (uv[..., 0] < camera.width-.5)
                    & (uv[..., 1] >= 0.) & (uv[..., 1] < camera.height-.5))
            ij = np.rint(np.nan_to_num(uv)*[w/camera.width, h/camera.height]).astype(np.int64)
            if starting:
                # A bonnet below the configured observation area does not
                # turn an otherwise fully visible start into a side crop.
                seen &= ij[..., 1] < int(h*self.road_bottom)
            paved = mask[np.clip(ij[..., 1], 0, h-1), np.clip(ij[..., 0], 0, w-1)] >= .5
            ok = np.minimum.accumulate(paved | ~seen, axis=1)
            keep = np.maximum(steps[np.maximum(ok.sum(axis=1)-1, 0)], steps[2])
            keep[~near] = 1.
            if np.any(keep < 1.):
                changed = True
                side[:] = centre+keep[:, None]*(side-centre)
        if not changed:
            return built
        polygon = np.vstack((left, right[::-1]))
        pixels = self._project(camera, scale, polygon)
        if not np.isfinite(pixels).all():
            return built
        return polygon, pixels, built[2], True

    @staticmethod
    def _target(centre, speed_mps, options):
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
        lookahead = min(float(lengths[-1]), max(float(options.get("preview_distance_m", 8.)),
                        speed_mps*float(options.get("lookahead_time_s", 2.))-float(np.linalg.norm(centre[0]))))
        return np.array([np.interp(lookahead, lengths, centre[:, k]) for k in range(2)])

    # ------------------------------------------------------------- fallback
    def _with_motion(self, road, arc):
        """Lean the near part of a road path on the arc the vehicle is measurably driving.

        Over the next 15-20 m the measured arc tells where the vehicle goes far
        better than the fitted road reference (on the development videos the
        median distance to the path actually driven, 15 m ahead in bends, is
        0.14 m for the arc and 0.36 m for the road reference). Farther ahead
        only the road geometry knows what comes. The weight of the arc is
        ``motion_weight`` up to ``motion_full_until_m`` and falls linearly to
        zero at ``motion_zero_at_m``. The result is still checked against this
        frame's pavement like any road band.
        """
        o = self.options
        weight = float(o.get("motion_weight", 0.))
        if weight <= 0. or arc is None:
            return road
        path, curve = self._monotonic(road), self._monotonic(arc)
        if path is None or curve is None:
            return road
        full, zero = float(o.get("motion_full_until_m", 12.)), float(o.get("motion_zero_at_m", 30.))
        x = path[:, 0]
        share = weight*np.clip((zero-x)/max(zero-full, 1e-6), 0., 1.)*(x <= curve[-1, 0])
        fused = path.copy()
        fused[:, 1] += share*(np.interp(x, curve[:, 0], curve[:, 1])-path[:, 1])
        return fused

    def _motion_points(self, prediction, speed_mps, t_s=math.nan, smooth=False):
        o = self.options
        if not o.get("motion_fallback", True) or prediction is None:
            return None
        speeds = (speed_mps, getattr(prediction, "speed_mps", math.nan), getattr(prediction, "raw_speed_mps", math.nan))
        minimum = float(o.get("fallback_min_speed_mps", 2.))
        if not all(math.isfinite(v) and v > minimum for v in speeds):
            return None
        if (not prediction.valid or prediction.source != "constant_speed_yaw"
                or prediction.motion_observation_status != "observed"
                or prediction.wiper_guard_active
                or not math.isfinite(prediction.motion_observation_age_s)
                or prediction.motion_observation_age_s > 1e-9
                or not math.isfinite(prediction.yaw_rate_deg_s)
                or not math.isfinite(prediction.confidence)
                or prediction.confidence < float(self.road_options.get("min_confidence", .45))):
            return None
        speed = float(prediction.speed_mps)
        yaw = float(prediction.yaw_rate_deg_s)
        # The frame-to-frame yaw estimate alternates by several deg/s; at 15 m that
        # is more than half a metre of sideways swing. Use the recent median.
        window = float(o.get("motion_median_window_s", 0.))
        if window > 0. and math.isfinite(t_s):
            if self.yaws and not 0. <= t_s-self.yaws[-1][0] <= self.max_gap:
                self.yaws.clear()
            if not self.yaws or self.yaws[-1][0] != t_s:
                self.yaws.append((t_s, yaw))
            while self.yaws and self.yaws[0][0] < t_s-window-1e-9:
                self.yaws.popleft()
            if smooth:
                yaw = float(np.median([value for _, value in self.yaws]))
        maximum = min(40., float(self.road_options.get("max_distance_m", 25.))+15.)
        if abs(yaw) > 1e-9:
            maximum = min(maximum, speed*80./abs(yaw))
        points, _ = constant_turn(speed, yaw, np.linspace(0., maximum/speed, 200))
        return points

    def _direction_points(self, points, x0):
        """Tight turn: the measured arc turns away before the nearest visible ground (x0).

        Nothing of the real path is inside this narrow view, so the same arc is
        drawn starting at the base: it shows the measured turn direction and
        curvature, not a position. Only used when the true arc cannot be shown.
        """
        return np.asarray(points, float)+[x0, 0.]

    def _unverified_allowed(self, t_s):
        """Motion-only band without pavement confirmation, for at most hold_max_s in a row."""
        if not self.options.get("turn_hold", True):
            return False
        if self.unverified_start is None:
            self.unverified_start = t_s
        return t_s-self.unverified_start <= float(self.options.get("hold_max_s", 6.))

    def _coast(self, guidance, t_s, speed_mps):
        """No current observation (e.g. wiper sweep): keep the last drawn path briefly, flagged and aged."""
        last = self.last
        limit = float(self.options.get("coast_s", .6))
        if last is None or not 0. < t_s-last["t"] <= limit:
            return guidance
        if last["unverified"] and (self.unverified_start is None or t_s-self.unverified_start
                                   > float(self.options.get("hold_max_s", 6.))):
            # Keeping an unconfirmed band counts against the same time limit;
            # it can never be prolonged past it.
            return guidance
        if not math.isfinite(speed_mps) or speed_mps <= float(self.road_options.get("min_speed_mps", .8)):
            return guidance
        camera, scale = last["camera"], last["scale"]
        corners = self._base(camera, scale)
        if corners is None:
            return guidance
        centre = last["centre"].copy()
        centre[0] = corners.mean(axis=0)
        left, right, _ = self._sides(centre, corners)
        blocked = self._blocked(left, right, camera, scale)
        if blocked < len(centre):       # an object entered the kept band: never draw onto it
            gap = int(round(float(self.options.get("object_gap_m", .5))/float(self.options.get("station_m", .25))))
            centre = centre[:max(0, blocked-gap)]
            if len(centre) < 3 or centre[-1, 0]-centre[0, 0] < float(self.options.get("object_min_length_m", 1.)):
                return guidance
        built = self._polygon(centre, corners, camera, scale)
        if built is None:
            return guidance
        polygon, pixels, length, partial = built
        age = t_s-last["t"]
        self.previous_t = t_s           # keeps the filters continuous across the gap
        return RoadGuidanceOutput(
            enabled=True, valid=True, source=last["source"],
            reason=f"本帧无可靠道路与运动观测，短时保持{age:.2f}秒前的走廊；路面未经本帧确认，非3秒位移",
            confidence=float(min(last["confidence"], float(self.options.get("hold_max_confidence", .30)))),
            speed_mps=float(speed_mps), center_ground=centre, polygon_ground=polygon, polygon_px=pixels,
            target_x_m=last["target"][0], target_y_m=last["target"][1], lookahead_m=last["lookahead"],
            distance_m=length, width_m=2.*self.half, observation_age_s=float(age), temporally_smoothed=True,
            partially_visible=partial, near_connected=False, vehicle_anchored=True,
            anchor_offset_m=last["offset"], pavement_unverified=True)

    # ---------------------------------------------------------------- update
    def update(self, guidance, prediction, t_s, mask, speed_mps, boxes=None):
        self.boxes = [box for box in (boxes or []) if all(math.isfinite(v) for v in box)]
        if not self.enabled or guidance is None or not guidance.enabled:
            return guidance
        if not math.isfinite(t_s):
            self.reset()
            return guidance
        if self.previous_t is not None and (t_s < self.previous_t or t_s-self.previous_t > self.max_gap):
            started = self.unverified_start
            backwards = t_s < self.previous_t
            self.reset()
            # A blank stretch after an expired unconfirmed band must not restart its
            # time limit; only a pavement-checked band (or a seek) clears it.
            if not backwards:
                self.unverified_start = started
        return self._update(guidance, prediction, t_s, mask, speed_mps)

    def _update(self, guidance, prediction, t_s, mask, speed_mps):
        maximum = float(self.road_options.get("max_distance_m", 25.))
        hold = min(maximum, float(self.options.get("hold_distance_m", 12.)))
        attempts = []
        # The band drawn when no road guidance exists follows this frame's own
        # motion (a lagging median arc leaves the pavement in quick junction
        # turns); the arc mixed into a road path is the steadier recent median.
        points = self._motion_points(prediction, speed_mps, t_s)
        if guidance.valid:
            camera, scale = self._camera_for(guidance)
            # Steering follows paint directly. Preserve the same geometry
            # in the overlay even when the car is understeering.
            path = guidance.center_ground
            if guidance.source not in ("painted_lane", "visual_fork"):
                steady = self._motion_points(prediction, speed_mps, t_s, smooth=True)
                path = self._with_motion(path, steady)
            attempts.append(("source", path, camera, scale, maximum))
        if points is not None and self.cameras:
            camera = self.cameras[0]
            attempts.append(("motion", points, camera, self._scale(camera), maximum))
            attempts.append(("free", points, camera, self._scale(camera), hold))
        for mode, source_points, camera, scale, limit in attempts:
            if camera is None or not math.isfinite(scale):
                continue
            corners = self._base(camera, scale)
            if corners is None:
                continue
            start = corners.mean(axis=0)
            centre, offset = self._pin(source_points, float(start[0]), limit, float(start[1]))
            indication = False
            if centre is None and mode != "source":
                centre, offset = self._pin(self._direction_points(source_points, float(start[0])),
                                           float(start[0]), limit, float(start[1]))
                indication = centre is not None
            if centre is None:
                continue
            raw = centre
            # A low-speed return to measured paint already required several
            # current observations. A different guide's centre and tail may
            # describe another lane. Rebuild from the new source before
            # checking the full body, road mask and target on this exposure.
            reacquired = (mode == "source" and guidance.source == "painted_lane"
                          and 0. <= speed_mps <= self.restart_speed and self.last is not None
                          and self.last["source"] != guidance.source
                          and not guidance.pavement_unverified and guidance.observation_age_s == 0.)
            centre, smoothed = (centre, False) if reacquired else self._smooth(centre, t_s)
            if mode == "source" and not reacquired:
                centre = self._extend(centre, t_s, speed_mps, float(start[0])+limit)
                if guidance.source == "painted_lane" and centre[-1, 0] > guidance.target_x_m:
                    centre = self._smooth_join(centre)
            count, near = self._support(centre, corners, camera, scale, mask, mode)
            if count < 3:
                continue
            if mode == "free":
                # Without pavement confirmation the band needs one of two reasons:
                # a real turn (the road is leaving this narrow view), or recognised
                # pavement under the vehicle's own immediate path. Driving nearly
                # straight at something that is not pavement (a fence, a wall)
                # draws nothing.
                yaw = abs(float(getattr(prediction, "yaw_rate_deg_s", math.nan)))
                turning = math.isfinite(yaw) and yaw >= float(self.options.get("hold_min_yaw_deg_s", 6.))
                on_road = math.isfinite(near) and near >= float(self.options.get("hold_min_near_pavement", .5))
                if not (turning or on_road) or not self._unverified_allowed(t_s):
                    continue
            available = float(centre[-1, 0]-centre[0, 0])
            extent = self._length(float(centre[count-1, 0]-centre[0, 0]), available, t_s, speed_mps)
            supported = float(centre[count-1, 0]-centre[0, 0])
            extent = max(extent, min(supported, float(self.road_options.get("min_length_m", 3.))))
            shown = int(np.searchsorted(centre[:, 0]-centre[0, 0], extent+1e-9, side="right"))
            shown = max(3, min(shown, count))
            built = self._polygon(centre[:shown], corners, camera, scale)
            if built is None:
                continue
            if (mode == "source" and math.isfinite(speed_mps)
                    and speed_mps <= float(self.options.get("low_speed_trim_mps", 2.))):
                built = self._trim(built, centre[:shown], camera, scale, mask,
                                   starting=0. <= speed_mps <= self.restart_speed)
            polygon, pixels, length, partial = built
            drawn = centre[:shown]
            self.last_raw = raw[:shown].copy()
            self.previous, self.previous_t = (drawn[:, 0].copy(), drawn[:, 1].copy()), t_s
            self.extent = float(drawn[-1, 0]-drawn[0, 0])
            if mode != "free":
                self.unverified_start = None
            if mode == "source":
                # The chassis may have braked since exposure. An operator's
                # speed setting can also remain nonzero throughout a stop.
                restart, blocked = self._restart_support(guidance, centre[:count], corners, camera, scale, mask)
                result = replace(guidance, center_ground=drawn, polygon_ground=polygon, polygon_px=pixels,
                                 restart_path_verified=restart, restart_path_blocked=blocked,
                                 distance_m=length, temporally_smoothed=guidance.temporally_smoothed or smoothed,
                                 partially_visible=guidance.partially_visible or partial,
                                 vehicle_anchored=True, anchor_offset_m=offset, near_pavement_fraction=near)
            else:
                # Pure pursuit on the measured arc returns exactly its curvature; the
                # drawn band starts at the display base and would understate it.
                arc = self._monotonic(source_points)
                target = self._target(arc if arc is not None else drawn, speed_mps, self.road_options)
                if target[0] <= .2:
                    continue
                unverified = mode == "free"
                if unverified:
                    reason = "道路出画或路面未识别，按当前实测运动趋势指引；带内路面未经本帧确认，车头锚定显示，非3秒位移"
                    cap = float(self.options.get("hold_max_confidence", .30))
                else:
                    reason = "道路引导暂不可用，按当前实测运动趋势指引；经本帧路面复核，车头锚定显示，非3秒位移"
                    cap = float(self.options.get("fallback_max_confidence", .45))
                if indication:
                    reason += "；急弯实际轨迹在视野外，走廊仅示意转向方向与曲率"
                if partial:
                    reason += "；侧缘出画，仅显示可见部分"
                result = RoadGuidanceOutput(
                    enabled=True, valid=True, source=SOURCE, reason=reason,
                    confidence=float(min(prediction.confidence, cap)),
                    speed_mps=float(speed_mps), center_ground=drawn, polygon_ground=polygon, polygon_px=pixels,
                    target_x_m=float(target[0]), target_y_m=float(target[1]),
                    lookahead_m=float(np.linalg.norm(target)), distance_m=length, width_m=2.*self.half,
                    observation_age_s=0., temporally_smoothed=smoothed, partially_visible=partial,
                    near_connected=False, vehicle_anchored=True, anchor_offset_m=offset,
                    pavement_unverified=unverified, near_pavement_fraction=near)
            # Transported observations retain the timestamp of the original exposure.
            self.last = dict(t=t_s-result.observation_age_s, unverified=bool(result.pavement_unverified),
                             centre=drawn.copy(), camera=camera, scale=scale, source=result.source,
                             confidence=float(result.confidence), offset=offset,
                             target=(float(result.target_x_m), float(result.target_y_m)),
                             lookahead=float(result.lookahead_m))
            return result
        result = self._coast(guidance, t_s, speed_mps)
        if result is guidance and guidance.valid:
            # The fixed-base band cannot be drawn (typically an object directly in
            # front of the vehicle). The unpinned source band is not shown instead:
            # it would start somewhere else and slide.
            return replace(guidance, valid=False, reason="车头前方紧邻障碍物或近处无可显示路面，走廊暂停",
                           center_ground=None, polygon_ground=None, polygon_px=None)
        return result
