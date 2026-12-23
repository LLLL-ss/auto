"""Short-lived smoothing and map-guard for the CARLA display mask only."""
from dataclasses import replace
import math

import cv2
import numpy as np

from .carla_path import projected_actors


class CarlaSurfaceFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t = self.score = self.small = self.mask_shown = None

    @staticmethod
    def _route_support(image, shape):
        """Return the map-route support polygon in display-mask coordinates.

        CARLA's JPEG metadata carries a camera-space route polygon.  It is a
        display guard only.  The detector's road mask and all control paths
        remain untouched, so a missing or malformed packet leaves the vision
        mask as-is instead of inventing a road boundary.
        """
        path = getattr(image, 'carla_path', None)
        guidance = getattr(path, 'guidance', None)
        polygon = getattr(guidance, 'polygon_px', None)
        if polygon is None:
            return None
        polygon = np.asarray(polygon, dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            return None
        if not np.isfinite(polygon).all():
            return None
        H, W = image.shape[:2]
        h, w = shape
        if H <= 0 or W <= 0 or h <= 0 or w <= 0:
            return None
        points = np.rint(polygon * np.array((w / W, h / H), np.float32)).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        support = np.zeros((h, w), np.uint8)
        cv2.fillPoly(support, [points.reshape(-1, 1, 2)], 1)
        return support

    def update(self, image, result):
        mask = result.road_mask
        if mask is None or not mask.any() or not math.isfinite(result.t_s):
            self.reset()
            return result
        h, w = mask.shape
        H, W = image.shape[:2]
        dt = result.t_s - self.t if self.t is not None else math.inf
        small = cv2.resize(image, (64, 48), interpolation=cv2.INTER_AREA)
        current = (mask > 0).astype(np.float32)
        smoothed = False
        if 0. <= dt <= .65 and self.score.shape == mask.shape:
            change = cv2.absdiff(small, self.small)
            parked = abs(result.vehicle_turn.speed_mps) < .2
            # An occasional slow analysis frame should not reset a stationary
            # view. Check all channels and local changes on the pavement too.
            still = parked and change[24:].max() <= 10 and change.mean() < 2.
            if ((still or (dt <= .45 and cv2.mean(change)[1] < 23.))
                    and np.count_nonzero((self.score >= .5) != current) < .12 * mask.size):
                # Two-sample bursts are common when waiting behind a vehicle.
                # Current occlusions are always applied after smoothing.
                tau = .40 if parked else .105
                alpha = min(.24 if still else .40, 1.-math.exp(-dt/tau))
                cv2.accumulateWeighted(current, self.score, alpha)
                smoothed = True
        if not smoothed:
            self.score = current
        self.t, self.small = result.t_s, small
        if smoothed and self.mask_shown is not None and self.mask_shown.shape == mask.shape:
            # A Schmitt threshold keeps low-amplitude frame-to-frame noise stable.
            self.mask_shown[self.score <= .35] = 0
            self.mask_shown[self.score >= .65] = 1
        else:
            self.mask_shown = (self.score >= .5).astype(np.uint8)
        shown = self.mask_shown.copy()
        excluded = np.zeros((h, w), np.uint8)
        # Cuboid projections use inclusive pixel bounds. Only clip this
        # display copy, so an actor leaving the lane cannot leave a hole.
        for actor in projected_actors(image):
            x1, y1, x2, y2 = actor.box
            excluded[y1*h//H:math.ceil((y2+1)*h/H), x1*w//W:math.ceil((x2+1)*w/W)] = 1
        for ob in result.obstacles:
            x1, y1, x2, y2 = ob.box
            if all(map(math.isfinite, ob.box)):
                a, c = np.clip([int(x1*w/W), math.ceil(x2*w/W)], 0, w)
                b, d = np.clip([int(y1*h/H), math.ceil(y2*h/H)], 0, h)
                excluded[b:d, a:c] = 1
        shown[excluded > 0] = 0
        if result.wiper_mask is not None:
            wiper = cv2.resize(result.wiper_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            excluded[wiper] = 1
            shown[wiper] = 0
        # The edge of a display-only cutout is not evidence of a road boundary.
        exclusion_border = cv2.dilate(excluded, np.ones((3, 3), np.uint8))
        route_support = self._route_support(image, shown.shape)
        if route_support is not None:
            # The camera model's corridor is a conservative display clip. It
            # prevents a broad segmentation blob from tinting a sidewalk or
            # the neighbouring lane while preserving the original road mask.
            shown &= route_support
        # Use visible outside edges only. Never connect isolated spans across
        # a junction or turn the top of the mask into a horizontal road edge.
        # This runs after all display-only exclusions, so an obstacle or an
        # off-route sidewalk cannot become a painted boundary.
        ys = np.flatnonzero(shown.any(axis=1))
        ys = ys[ys >= h * .48]
        road = result.road
        if len(ys) >= 5:
            sides = []
            for side_index, side in enumerate((shown, shown[:, ::-1])):
                x = side[ys].argmax(axis=1).astype(np.float32)
                edge_x = x.astype(np.int32) if side_index == 0 else w-1-x.astype(np.int32)
                valid = ((x >= 1) & (np.abs(np.diff(x, prepend=x[0])) <= .055*w)
                         & (np.diff(ys, prepend=ys[0]) <= 1))
                valid &= exclusion_border[ys, edge_x] == 0
                if route_support is not None:
                    route_edge = (route_support[ys].argmax(axis=1) if side_index == 0 else
                                  w-1-route_support[ys, ::-1].argmax(axis=1))
                    valid &= edge_x != route_edge
                smooth = x.copy()
                indices = np.flatnonzero(valid)
                for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                    if len(run) >= 3:
                        smooth[run] = cv2.GaussianBlur(x[run, None], (1, 7), 1.35).ravel()
                if side_index:
                    smooth = w-1-smooth
                edge = np.column_stack((smooth * W/w, ys * H/h))
                edge[~valid] = np.nan
                sides.append(edge)
            road = replace(road, visible_edge_px=np.vstack((sides[0], [np.nan, np.nan], sides[1])))
        return replace(result, road=road, road_mask=shown)
