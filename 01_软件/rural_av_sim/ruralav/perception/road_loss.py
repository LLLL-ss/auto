"""Lost pavement review: road that the fast model had a moment ago and drops in this frame.

On rutted dirt, fresh gravel or construction surfaces the fast segmentation model
(B0) is unstable: from one frame to the next it removes a quarter of the
carriageway and returns it, so the drawn road gets holes, its edge zigzags across
the lane and the corridor loses its pavement confirmation. The larger model (B2)
reads these surfaces steadily but costs several times more, so it is consulted
only when a large part of the road seen during the last half second (moved along
with the measured speed and yaw) is missing in this frame, and at a bounded rate.

Its answer can only *restore* pixels that were road during that half second and
that it calls road with high probability now, and only in broad patches: a thin
strip along the verge is where the two models merely disagree about the edge, and
filling it would widen the road onto the shoulder. It never adds road that was not
there, never removes road, and never touches detected objects or the wiper.
A real loss (a vehicle moving in, the road turning away) is not confirmed by the
larger model, the memory then follows the fast model and it is not asked again
for a while.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def ego_ground_homography(cam, metres_per_unit, forward_m, yaw_rad):
    """Image homography of the ground plane, previous frame -> this frame, from the measured ego motion.

    forward_m: distance driven between the frames; yaw_rad: heading change (left positive).
    Returns None when the camera cannot place enough ground points.
    """
    if not all(math.isfinite(v) for v in (metres_per_unit, forward_m, yaw_rad)) or metres_per_unit <= 0:
        return None
    width, height = float(cam.width), float(cam.height)
    top = cam.horizon_v()+.08*height
    if not math.isfinite(top) or top >= .95*height:
        return None
    u, v = np.meshgrid(np.linspace(.05*width, .95*width, 7), np.linspace(top, .98*height, 6))
    u, v = u.ravel(), v.ravel()
    x, y = (np.asarray(a, float)*metres_per_unit for a in cam.image_to_ground(u, v))
    keep = np.isfinite(x) & np.isfinite(y) & (x > forward_m+.5)
    if keep.sum() < 8:
        return None
    u, v, x, y = u[keep], v[keep], x[keep]-forward_m, y[keep]
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    nu, nv = (np.asarray(a, float) for a in cam.ground_to_image((c*x+s*y)/metres_per_unit, (-s*x+c*y)/metres_per_unit))
    keep = np.isfinite(nu) & np.isfinite(nv)
    if keep.sum() < 8:
        return None
    transform, _ = cv2.findHomography(np.column_stack((u, v))[keep], np.column_stack((nu, nv))[keep], 0)
    return transform


class LostPavementReview:
    def __init__(self, cfg):
        o = cfg.get("road", {}).get("loss_review", {})
        self.enabled = bool(o.get("enabled", True))
        self.threshold = float(cfg["segmentation"]["prob_threshold"])
        self.min_area = float(o.get("min_area_ratio", .008))        # of the frame
        self.min_share = float(o.get("min_road_share", .05))         # of the remembered road
        self.keep_factor = float(o.get("keep_factor", .5))           # thresholds while already restoring
        self.road_min = float(o.get("model_road_probability", .70))
        self.interval = float(o.get("min_interval_s", .18))
        self.valid = float(o.get("license_valid_s", .20))
        self.idle_interval = float(o.get("idle_interval_s", 1.0))
        self.margin = int(o.get("edge_margin_px", 2))
        self.broad = float(o.get("min_breadth_ratio", .033))         # of the work width
        self.max_gap = float(o.get("max_gap_s", .3))
        self.memory_s = float(o.get("memory_s", .5))
        self.reset()

    def reset(self):
        self.age = None                 # seconds since each pixel was last road, in the latest frame's image
        self.previous_t = None
        self.license = None             # last answer of the larger model, moved along with the ground
        self.license_t = None
        self.useful = False
        self.active = False             # restored something in the previous frame
        self.last_fraction = 0.
        self.last_suspect = 0.
        self.recent = None

    def describe(self):
        return {"enabled": self.enabled, "trigger": "broad part of the road of the last %.1f s missing" % self.memory_s,
                "model": "refinement model, rate limited", "min_interval_s": self.interval,
                "effect": "restores previously observed road in broad patches only; never adds new road or removes road"}

    def _enough(self, count, size):
        factor = self.keep_factor if self.active else 1.
        return count >= factor*max(self.min_area*size, self.min_share*np.count_nonzero(self.recent))

    def _broad(self, region):
        """Keep the patches of a bool region that are broad somewhere; drop thin strips. None if nothing is left."""
        k = max(5, int(round(self.broad*region.shape[1])) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        core = cv2.erode(region.astype(np.uint8), kernel)
        if not core.any():
            return None
        return region & (cv2.dilate(core, kernel, iterations=2) > 0)

    def begin(self, prob, t, transform=None, image_size=None):
        """Move the memory of recently observed road into this frame.

        transform: ground homography previous -> current in image pixels (image_size = (W, H)),
        see ego_ground_homography. Without it the memory cannot be placed and is dropped.
        Returns True when enough of the remembered road is missing in this frame to look closer.
        """
        self.recent = None
        self.last_suspect = self.last_fraction = 0.
        if not self.enabled:
            return False
        if (self.age is None or self.age.shape != prob.shape or transform is None or image_size is None
                or not 0 < t-self.previous_t <= self.max_gap):
            self.age = self.license = self.license_t = None
            self.active = False
            return False
        h, w = prob.shape
        scale = np.diag([w/float(image_size[0]), h/float(image_size[1]), 1.])
        moved = scale @ np.asarray(transform, float) @ np.linalg.inv(scale)
        age = cv2.warpPerspective(self.age, moved, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=1e6)
        self.age = age+np.float32(t-self.previous_t)
        self.previous_t = t
        if self.license is not None:
            self.license = cv2.warpPerspective(self.license, moved, (w, h), flags=cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.)
        self.recent = self.age <= self.memory_s+1e-6
        if not self._enough(np.count_nonzero(self.recent & (prob < self.threshold)), prob.size):
            self.recent = None
            return False
        return True

    def suspect(self, prob, image_size, boxes=(), occlusion=None):
        """Broad patches of recently observed road that this frame rejects (work resolution bool) or None."""
        if self.recent is None:
            return None
        h, w = prob.shape
        before = self.recent.astype(np.uint8)
        if self.margin > 0:
            before = cv2.erode(before, np.ones((2*self.margin+1, 2*self.margin+1), np.uint8))
        lost = (before > 0) & (prob < self.threshold)
        for x1, y1, x2, y2 in boxes:
            a, c = np.clip([int(x1*w/image_size[0])-3, int(x2*w/image_size[0])+4], 0, w)
            b, d = np.clip([int(y1*h/image_size[1])-3, int(y2*h/image_size[1])+4], 0, h)
            lost[b:d, a:c] = False
        if occlusion is not None and np.any(occlusion):
            lost[cv2.resize((occlusion > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = False
        lost = self._broad(lost)
        if lost is None or not self._enough(np.count_nonzero(lost), prob.size):
            return None
        self.last_suspect = np.count_nonzero(lost)/float(prob.size)
        return lost

    def wants_model(self, t):
        if self.license_t is None or t < self.license_t:
            return True
        # An answer that restored nothing is not asked again for a while.
        return t-self.license_t >= (self.interval if self.useful else self.idle_interval)

    def observe(self, model_prob, t):
        self.license, self.license_t = np.asarray(model_prob, np.float32).copy(), t
        self.useful = False

    def apply(self, prob, lost, t):
        """Restore the lost patches that the last model answer (fresh enough) calls road."""
        self.last_fraction = 0.
        if lost is None or self.license is None or not 0 <= t-self.license_t <= self.valid+1e-9:
            return prob
        recover = self._broad(lost & (self.license >= self.road_min))
        if recover is None or not self._enough(np.count_nonzero(recover), prob.size):
            return prob
        out = prob.copy()
        out[recover] = np.maximum(out[recover], np.maximum(self.license[recover], self.road_min))
        self.last_fraction = float(recover.mean())
        self.useful = True
        return out

    def commit(self, prob, t, usable=True):
        """Remember this frame's road (after any restoration)."""
        if not self.enabled:
            return
        self.active = self.last_fraction > 0.
        if not usable:
            self.age = self.previous_t = self.license = self.license_t = None
            self.active = False
            return
        road = prob >= self.threshold
        if self.age is None or self.age.shape != prob.shape or self.previous_t != t:
            self.age = np.full(prob.shape, 1e6, np.float32)
        self.age[road] = 0.
        self.previous_t = t
