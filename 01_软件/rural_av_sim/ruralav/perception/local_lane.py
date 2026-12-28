"""Camera-only lane measurements on a projected ground grid."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class LaneEstimate:
    valid: bool = False
    reason: str = 'no_markings'
    offset_m: float = 0.
    slope: float = 0.
    quadratic: float = 0.
    left_rows: int = 0
    right_rows: int = 0
    residual_m: float = 0.
    extent_m: float = 0.
    # Longest consecutive observed edge in the ground grid, without interpolation.
    left_continuous_m: float = 0.
    right_continuous_m: float = 0.

    def center(self, forward_m):
        return self.offset_m + forward_m * (self.slope + self.quadratic * forward_m)

    def wheel_deg(self, preview_m=7.0):
        target = self.center(preview_m)
        distance = preview_m + 2.989
        return math.degrees(math.atan2(2. * 2.861 * target, distance**2 + target**2))


class LaneCamera:
    """Project paint candidates into a local ground plane with right-positive lateral coordinates."""

    image_shape = (480, 640, 3)
    native_grid = True
    required_extent = 7.25

    def __init__(self, camera=None):
        self.forward = np.arange(2.25, 14.01, .25)
        self.right = np.arange(-5., 5.01, .025)
        if camera is not None:
            self.native_grid = False
            self.image_shape = (camera.height, camera.width, 3)
            x, y = np.meshgrid(self.forward, -self.right, indexing="ij")
            u, v = camera.ground_to_image(x, y)
            self.column = u.reshape(x.shape).astype(np.float32)
            self.row = v.reshape(x.shape).astype(np.float32)
            return
        self.column = (320 + 268.511 * self.right[None, :] / self.forward[:, None]).astype(np.float32)
        self.row = np.broadcast_to(240 + 268.511 * 1.35 / self.forward[:, None], self.column.shape).astype(np.float32)

    def candidates(self, image):
        ground = cv2.remap(image, self.column, self.row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        blue, green, red = cv2.split(ground)
        bright = cv2.min(red, green)
        light = cv2.GaussianBlur(bright, (5, 1), 1.0).astype(np.float32)
        flank = cv2.GaussianBlur(bright, (9, 1), 2.).astype(np.float32)
        contrast = light - np.maximum(np.roll(flank, 10, axis=1), np.roll(flank, -10, axis=1))
        stripe = (contrast >= 15.) & (light >= 85.) & (blue.astype(float) < light + 25.)
        visible = ((self.column > 10) & (self.column < image.shape[1]-11)
                   & (self.row >= 1) & (self.row < image.shape[0]-1))
        stripe &= visible
        stripe[:, :10] = stripe[:, -10:] = False
        peaks = stripe & (light == cv2.dilate(light, np.ones((1, 7), np.uint8)))
        indices, columns = np.nonzero(peaks)
        lateral = self.right[columns]
        strength = contrast[indices, columns]
        # The two stripes of a double yellow line describe ONE boundary. Selecting
        # whichever peak happens to be brighter can move the fit by a stripe spacing.
        yellow = (cv2.subtract(bright, blue) >= 18) & (bright >= 95)
        yellow &= visible
        if not self._double_yellow(yellow):
            return indices, lateral, strength
        # Join the paint across the narrow gap. At distance the two stripes
        # already blend into a single band at the sensor's angular resolution.
        joined = cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        changes = np.diff(joined.astype(np.int8), axis=1, prepend=0, append=0)
        rows, starts = np.nonzero(changes == 1)
        _, ends = np.nonzero(changes == -1)
        centers = (self.right[starts] + self.right[ends - 1]) * .5
        widths = ends - starts
        divider = (widths >= 12) & (widths <= 32) & (centers < 1.)
        accepted = divider & (centers > -3.5)
        if np.count_nonzero(accepted & (self.forward[rows] <= 4.5)) < 5:
            return indices, lateral, strength
        # Where the divider is occluded, asphalt patches are not observations
        # of it. Keep only the opposite (white) lane boundary and measured paint.
        white = lateral > .5
        # A left bend can put the dashed right edge across the optical axis.
        # Recover it only beside a measured divider on the same ground row.
        far_white = ~white & (self.forward[indices] > 5.) & (strength >= 25.) & ~yellow[indices, columns]
        if np.any(far_white):
            same_row = indices[far_white, None] == rows[divider]
            separation = lateral[far_white, None] - centers[divider]
            white[far_white] = np.any(same_row & (separation >= 3.25) & (separation <= 4.1), axis=1)
        rows = np.r_[indices[white], rows[accepted]]
        points = np.r_[lateral[white], centers[accepted]]
        scores = np.r_[strength[white], np.full(np.count_nonzero(accepted), 40.)]
        order = np.argsort(rows, kind='stable')
        return rows[order], points[order], scores[order]

    def _double_yellow(self, yellow):
        # Confirm two distinct 10–25 cm bands before closing gaps. A single
        # curb stripe often has small yellow speckles on its shoulder.
        near = yellow[self.forward <= 4.5, :][:, np.abs(self.right + 1.75) < 1.]
        if np.count_nonzero(near) < 40:
            return False
        changes = np.diff(near.astype(np.int8), axis=1, prepend=0, append=0)
        rows, starts = np.nonzero(changes == 1)
        _, ends = np.nonzero(changes == -1)
        wide = (ends - starts >= 4) & (ends - starts <= 10)
        centers = .025 * (starts[wide] + ends[wide]) / 2.
        spacing = np.diff(centers)
        pairs = (np.diff(rows[wide]) == 0) & (spacing >= .22) & (spacing <= .38)
        paired_rows = np.unique(rows[wide][1:][pairs])
        return len(paired_rows) >= 5 and np.any(paired_rows[4:] - paired_rows[:-4] == 4)

    def _initial_model(self, forward, lateral, strength, search=.75):
        near = (forward <= 5.) & (np.abs(np.abs(lateral) - 1.75) < search)
        local_center = lateral - np.sign(lateral) * 1.75
        normal_band = np.count_nonzero(near) >= 5
        if normal_band:
            near &= np.abs(local_center - np.median(local_center[near])) < .28
        outer = np.count_nonzero(near) < 5
        if outer:
            # An outside bend can move the solid line outside the normal search band.
            # Require a continuous near edge as well as paired observations below.
            near = (forward <= 4.5) & (strength >= 25.) & (np.abs(lateral) >= 2.1) & (np.abs(lateral) <= 3.1)
            distances = np.unique(forward[near])
            if len(distances) < 6 or not np.any(distances[5:] - distances[:-5] == 1.25):
                return None
            edge = lateral[near]
            if np.any(np.sign(edge) != np.sign(edge[0])) or abs(edge[-1]) <= abs(edge[0]):
                return None
            near &= np.abs(local_center - np.median(local_center[near])) < .28
            if np.count_nonzero(near) < 5:
                return None
        anchor = np.median(local_center[near])
        origin = np.median(forward[near])
        far = (forward >= 5.) & (forward <= 10.)
        if np.count_nonzero(far) < 5:
            return None
        shifts = np.arange(-1.8, 1.81, .075)[:, None]
        scale = (forward[far]**2 - origin**2) / (49. - origin**2)
        predicted = anchor + shifts * scale
        derivative = shifts * (2 * forward[far]) / (49. - origin**2)
        width = 1.75 * np.sqrt(1 + derivative**2)
        residual = np.abs(np.abs(lateral[far] - predicted) - width)
        scores = np.maximum(0., 1. - (residual / .25)**2) * np.clip(strength[far] / 30., .5, 1.)
        starts = np.r_[0, np.flatnonzero(np.diff(forward[far])) + 1]
        on_left = lateral[far] < predicted
        left = np.maximum.reduceat(np.where(on_left, scores, 0.), starts, axis=1)
        right = np.maximum.reduceat(np.where(on_left, 0., scores), starts, axis=1)
        support = left.sum(axis=1) + right.sum(axis=1)
        best = np.argmax(support - .4 * np.abs(shifts[:, 0]))
        shift = shifts[best, 0]
        quadratic = shift / (49. - origin**2)
        offset = anchor - quadratic * origin**2
        half_width = 1.75
        if outer:
            strong = (strength[far] >= 25.) & (scores[best] > 0.)
            distance = forward[far]
            paired = np.intersect1d(distance[strong & on_left[best]], distance[strong & ~on_left[best]])
            far_confirmed = len(paired) >= 7 and np.any(paired[6:] - paired[:-6] == 1.5)
            if normal_band or not far_confirmed:
                half_width = self._dash_width(forward, lateral, strength, offset, quadratic,
                                              np.sign(edge[0]), far_confirmed)
                if half_width is None:
                    return None
        return offset, 0., quadratic, half_width

    @staticmethod
    def _dash_width(forward, lateral, strength, offset, quadratic, side, far_confirmed):
        """Check the normal lane width where a dash overlaps a continuous solid edge."""
        if quadratic * side <= 0.:
            return None
        center = offset + quadratic * forward**2
        scale = np.sqrt(1. + (2. * quadratic * forward)**2)
        gap = side * (lateral - center)
        strong = (strength >= 25.) & (forward <= (10. if far_confirmed else 8.5))
        solid = np.flatnonzero(strong & (np.abs(gap - 1.75 * scale) < .25))
        rows = np.unique(forward[solid])
        if not len(rows) or rows[0] > 3. or rows[-1] < 8.5 or np.any(np.diff(rows) > .25):
            return None
        dash = np.flatnonzero(strong & (np.abs(gap + 1.75 * scale) < .35))
        paired, outer, inner = np.intersect1d(forward[solid], forward[dash], return_indices=True)
        continuous = paired[6:] - paired[:-6] == 1.5
        if not np.any(continuous):
            return None
        near_dash = np.any((paired[:-6] <= 4.5) & continuous)
        if not near_dash:
            # A gap between dashes can hide the near pair. Reject a stripe
            # crossing our path even if both far boundaries look plausible.
            crossing = strong & (forward <= 4.5) & (np.abs(lateral) < .9)
            if not far_confirmed or len(np.unique(forward[crossing])) >= 3:
                return None
        widths = (gap[solid[outer]] - gap[dash[inner]]) / scale[solid[outer]]
        if widths.min() < 3.3 or widths.max() > 3.8 or np.ptp(widths) > .2:
            return None
        return float(np.median(widths) / 2.) if near_dash else 1.75

    @staticmethod
    def _curb(gray, depth, side, row_origin=0):
        """First sustained pavement drop along each outward ground scan."""
        radius = (2. if side > 0 else 6.) + np.arange(-1.1, 1.91, .025)
        u = (320 + side * 268.511 * radius / depth[:, None]).astype(np.float32)
        v = np.broadcast_to(240 + 268.511 * 1.35 / depth[:, None], u.shape).astype(np.float32)
        pavement = np.median(gray[np.rint(v[:, 0]).astype(int)-row_origin, 275:365], axis=1)[:, None]
        profile = cv2.remap(gray, u, v-row_origin, cv2.INTER_LINEAR)
        profile = cv2.GaussianBlur(profile, (5, 1), 1.).astype(np.float32)
        # Compare across 15 cm, then verify a darker face 27.5 cm out.
        # A lamppost or guardrail beyond the curb may have a much larger drop.
        drop = profile[:, :-6] - profile[:, 6:]
        limit = profile.shape[1] - 40  # leave 1 m to inspect the face and sidewalk
        inner = profile[:, :limit]
        valid = ((drop[:, :limit] >= 12.) & (abs(inner-pavement) < 12.)
                 & (profile[:, 11:limit+11] < pavement-12.))
        if not valid.any(axis=1).all():
            return None
        first = valid.argmax(axis=1)
        rows = np.arange(len(depth))
        nearby = first[:, None] + np.arange(5)
        edge = first + 3 + drop[rows[:, None], nearby].argmax(axis=1)
        # A flat shadow alone has no second transition onto the sidewalk.
        outside = edge + 30
        if (np.any(abs(u[rows, outside]-320) > 316)
                or np.mean(profile[rows, outside] > profile[rows, edge+8] + 4.) < .3):
            return None
        return side * radius[edge]

    def _curbed_street(self, image, indices, lateral):
        """Straight two-way streets with yellow dashes and an unpainted curb."""
        # Only the native simulator sensor sees both outer curbs. A rectified
        # preview may contain replicated border pixels beyond its original FOV.
        if type(self) is not LaneCamera or not self.native_grid or len(indices) < 10:
            return None
        distance = self.forward[indices]
        u = np.rint(320 + 268.511 * lateral / distance).astype(int)
        v = np.rint(self.row[indices, 0]).astype(int)
        blue, green, red = image[v, u].astype(float).T
        paint = (lateral < -1.15) & (lateral > -2.9) & (np.minimum(green, red)-blue >= 22.)
        rows, first = np.unique(indices[paint], return_index=True)
        if len(rows) < 10 or not np.any(rows[7:] - rows[:-7] == 7) or self.forward[rows[-1]] < 7.25:
            return None
        depth = self.forward[self.forward >= 3.]
        # Keep the original sampling grid and both interpolation neighbours.
        # The opposite curb uses a subset of this same strip.
        top = math.floor(240 + 268.511 * 1.35 / depth[-1])
        bottom = math.ceil(240 + 268.511 * 1.35 / depth[0]) + 1
        gray = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2GRAY)
        far = depth >= 7.
        curb = self._curb(gray, depth, 1, top)
        if curb is None:
            return None
        slope, offset = np.polyfit(depth, curb, 1)
        error = abs(curb - (offset + slope * depth))
        widths = offset + slope * self.forward[rows] - lateral[paint][first]
        width = np.median(widths)
        # A stripe inside the proposed lane could be a separate boundary.
        inside = np.abs(lateral - (offset + slope * distance - width/2)) < width/2 - .25
        if len(np.unique(indices[inside])) >= 3:
            return None
        # An opening on the opposite side can leave our own curb intact. The
        # outer curbs must stay parallel, with the paint equidistant from both.
        if (abs(slope) > .06 or error.max() > .12 or np.ptp(widths) > .25
                or not 3.7 <= width <= 4.35):
            return None
        # Our curb and divider already agree. Do not let a bright guardrail
        # beyond this curb substitute for missing evidence at an opening.
        opposite = self._curb(gray, depth[far], -1, top)
        if opposite is None:
            return LaneEstimate(reason='short_support')
        street = curb[far] - opposite
        if np.ptp(street) > .5 or abs(np.median(street) - 2*width) > .25:
            return LaneEstimate(reason='poor_fit')
        return LaneEstimate(True, 'tracking', float(offset-width/2), float(slope), 0.,
                            len(rows), len(curb), float(np.median(error)), float(depth[-1]))

    def accepts(self, image):
        return isinstance(image, np.ndarray) and image.shape == self.image_shape and image.dtype == np.uint8

    def estimate(self, image, *, previous=None, samples=None):
        """Fit only this exposure, optionally using its already extracted paint."""
        if not self.accepts(image):
            return LaneEstimate(reason='camera_format')
        indices, lateral, strength = self.candidates(image) if samples is None else samples
        if not len(indices):
            return LaneEstimate()
        # A guardrail beyond a measured curb can mimic a dashed white line.
        # Check the divider and both actual curb faces before fitting two stripes.
        street = self._curbed_street(image, indices, lateral)
        if street is not None:
            return street
        forward = self.forward[indices]
        model = self._initial_model(forward, lateral, strength)
        # On entry to a bend the inside marking can move across the near
        # search boundary. Retry only if the final fit has independent pairs.
        wider = model is None and not self.native_grid
        if wider:
            model = self._initial_model(forward, lateral, strength, search=.95)
        current = self._fit(indices, forward, lateral, strength, model, wider)
        if previous is not None and previous.valid and (not current.valid or current.residual_m > .045
                or abs(current.center(3.) - previous.center(3.)) > .35):
            # A stripe on the shoulder can attract the initial search. Try the
            # previous fit as a seed only. All three solves and all evidence
            # checks still use candidates from this exposure exclusively.
            seed = (previous.offset_m, previous.slope, previous.quadratic, 1.75)
            retry = self._fit(indices, forward, lateral, strength, seed, True)
            if retry.valid and (not current.valid or (retry.residual_m < current.residual_m
                    and retry.left_rows+retry.right_rows >= current.left_rows+current.right_rows)):
                return retry
        return current

    def _fit(self, indices, forward, lateral, strength, model, wider):
        if model is None:
            return LaneEstimate(reason='short_support')
        offset, slope, quadratic, half_width = model
        for extent, tolerance in ((9., .43), (10., .30), (10., .23)):
            prediction = offset + forward * (slope + quadratic * forward)
            derivative = slope + 2 * quadratic * forward
            side = np.where(lateral > prediction, 1., -1.)
            center = lateral - side * half_width * np.sqrt(1. + derivative**2)
            error = np.abs(center - prediction)
            accepted = (error < tolerance) & (forward <= extent)
            slots = indices * 2 + (side > 0)
            order = np.lexsort((-strength, error, slots))
            selected = order[accepted[order]]
            selected = selected[np.unique(slots[selected], return_index=True)[1]]
            if len(selected) < 12 or np.ptp(forward[selected]) < 3.5:
                return LaneEstimate(reason='short_support')
            distances = forward[selected]
            matrix = np.column_stack((np.ones_like(distances), distances, distances**2))
            normal = matrix.T @ matrix + np.diag([.15, 2., 14.])
            coefficients = np.linalg.solve(normal, matrix.T @ center[selected])
            offset, slope, quadratic = coefficients
            error = np.abs(center - (offset + forward * (slope + quadratic * forward)))
            accepted = error < tolerance
        supported = selected[accepted[selected]]
        if not len(supported):
            return LaneEstimate(reason='poor_fit')
        left_count = int(np.sum(side[supported] < 0))
        right_count = len(supported) - left_count
        residual = float(np.median(error[supported]))
        far = float(np.max(forward[supported]))
        # Close to the car, at least one edge must have actual paint support.
        # Far pairs of lane marks alone can straddle a vehicle changing lanes.
        close = supported[(forward[supported] <= 5.) & (strength[supported] >= 25.)]
        near_rows = np.unique(indices[close])
        near_continuous = len(near_rows) >= 3 and np.any(near_rows[2:] - near_rows[:-2] <= 3)
        reason = 'tracking'
        if wider:
            left = indices[supported[side[supported] < 0]]
            right = indices[supported[side[supported] > 0]]
            pairs = np.intersect1d(left, right)
            if residual > .08 or len(pairs) < 5 or not np.any(pairs[4:]-pairs[:-4] == 4):
                return LaneEstimate(reason='weak_anchor')
        if min(left_count, right_count) < 3:
            reason = 'one_side'
        elif not near_continuous:
            reason = 'weak_anchor'
        elif len(supported) < 16 or far < self.required_extent or np.min(forward[supported]) > 4.5:
            reason = 'short_support'
        elif abs(offset) > 1.1 or abs(slope) > .36 or abs(quadratic) > .045 or residual > .14:
            reason = 'poor_fit'
        def continuous(rows):
            if len(rows) < 2:
                return 0.
            stations = np.sort(self.forward[rows])
            breaks = np.flatnonzero(np.diff(stations) > .25 + 1e-6)
            starts = np.r_[0, breaks+1]
            ends = np.r_[breaks, len(rows)-1]
            return float(np.max(stations[ends] - stations[starts]))

        return LaneEstimate(reason == 'tracking', reason, float(offset), float(slope), float(quadratic),
                            left_count, right_count, residual, far,
                            continuous(indices[supported[side[supported] < 0]]),
                            continuous(indices[supported[side[supported] > 0]]))
