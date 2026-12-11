"""Shaded pavement review: dark ground beside the road that the fast model rejects.

Under trees or on wet asphalt in shade the fast segmentation model (B0) labels
part of the carriageway as vegetation or wall, and the drivable area gets a
hole that is not there. The larger model (B2) reads these patches correctly but
costs several times more, so it is consulted only when this frame shows a large
dark patch directly beside the observed road in the near field, and at a bounded
rate. Its answer can only *add* dark pixels that it calls road with high
probability and that connect to the road the fast model already found; it never
removes road and never touches bright regions, vegetation it rejects, or
detected objects. Between consultations the last answer may license the same
patch for a few frames; the patch itself is always this frame's dark region.
"""
from __future__ import annotations

import cv2
import numpy as np


class ShadowPavementReview:
    def __init__(self, cfg):
        o = cfg.get("road", {}).get("shadow_review", {})
        self.enabled = bool(o.get("enabled", True))
        self.threshold = float(cfg["segmentation"]["prob_threshold"])
        self.dark = float(o.get("dark_gray", 70.))
        self.dark_ratio = float(o.get("dark_road_ratio", .6))
        self.min_area = float(o.get("min_area_ratio", .012))
        self.top_ratio = float(o.get("top_ratio", .45))
        self.road_min = float(o.get("model_road_probability", .70))
        self.interval = float(o.get("min_interval_s", .18))
        self.valid = float(o.get("license_valid_s", .20))
        self.idle_interval = float(o.get("idle_interval_s", 1.0))
        self.spread = float(o.get("license_spread_px_per_frame", 10.))
        self.chroma_floor = float(o.get("chroma_floor", 3.))
        self.chroma_gate = float(o.get("chroma_gate", 6.))
        self.min_recovered = float(o.get("min_recovered_ratio", .006))
        self.broad = float(o.get("min_breadth_ratio", .033))
        self.reset()

    def reset(self):
        self.license = None
        self.license_t = None
        self.useful = False
        self.last_fraction = 0.
        self.last_suspect = 0.
        self.consulted = False

    def describe(self):
        return {"enabled": self.enabled, "trigger": "near-field dark patch beside observed road",
                "model": "refinement model, rate limited", "min_interval_s": self.interval,
                "effect": "adds dark pavement only; never removes road"}

    def suspect(self, prob, image, horizon_v, boxes=(), occlusion=None):
        """This frame's dark, rejected ground touching the road in the near field (work resolution)."""
        self.last_suspect = 0.
        if not self.enabled:
            return None
        full_h, full_w = prob.shape
        # Half the work resolution is ample for a patch test and keeps the
        # per-frame cost of the trigger small; most frames stop at the count.
        p = prob[::2, ::2]
        h, w = p.shape
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        road = p >= self.threshold
        sure = p >= .8
        if np.count_nonzero(sure) < .02*h*w:
            return None
        level = min(self.dark, self.dark_ratio*float(np.median(gray[sure])))
        top = max(int(self.top_ratio*h), int(round(horizon_v*h/image.shape[0]))+3)
        dark = (gray < level) & ~road
        dark[:top] = False
        # Burned-in text (GPS line) is not ground.
        dark[int(.88*h):int(.97*h), :int(.42*w)] = False
        if np.count_nonzero(dark) < self.min_area*h*w:
            return None
        sx, sy = w/image.shape[1], h/image.shape[0]
        for x1, y1, x2, y2 in boxes:
            a, c = np.clip([int(x1*sx)-2, int(x2*sx)+3], 0, w)
            b, d = np.clip([int(y1*sy)-2, int(y2*sy)+3], 0, h)
            dark[b:d, a:c] = False
        if occlusion is not None:
            dark[cv2.resize(occlusion, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = False
        # Shade removes light, not hue: shaded asphalt keeps the road's neutral
        # chroma, while mud, soil and grass keep their own colour even when dark.
        chroma = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 1:].astype(np.float32)
        reference = chroma[sure]
        centre = np.median(reference, axis=0)
        spread = np.maximum(1.4826*np.median(np.abs(reference-centre), axis=0), self.chroma_floor)
        dark &= np.sum(((chroma-centre)/spread)**2, axis=2) < self.chroma_gate
        if np.count_nonzero(dark) < self.min_area*h*w:
            return None
        dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        near_road = cv2.dilate(road.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
        if n <= 1:
            return None
        touching = np.unique(labels[near_road & (dark > 0)])
        keep = [i for i in touching if i and stats[i, cv2.CC_STAT_AREA] >= self.min_area*h*w]
        if not keep:
            return None
        patch = cv2.resize(np.isin(labels, keep).astype(np.uint8), (full_w, full_h),
                           interpolation=cv2.INTER_NEAREST) > 0
        self.last_suspect = float(patch.mean())
        return patch

    def wants_model(self, t):
        if self.license_t is None or t < self.license_t:
            return True
        # An answer that recovered nothing is not asked again for a while.
        return t-self.license_t >= (self.interval if self.useful else self.idle_interval)

    def observe(self, model_prob, t):
        self.license, self.license_t = model_prob, t
        self.useful = False
        self.consulted = True

    def apply(self, prob, patch, t):
        """Add the dark patch where the last model answer (fresh enough) calls it road."""
        self.last_fraction = 0.
        if patch is None or self.license is None or not 0 <= t-self.license_t <= self.valid+1e-9:
            return prob
        license = self.license
        age = t-self.license_t
        if age > 1e-6 and self.spread > 0:
            # The scene moved a little since the model looked at it.
            k = 2*int(np.ceil(self.spread*age*16.))+1
            license = cv2.dilate(license, np.ones((k, k), np.uint8))
        recover = patch & (license >= self.road_min)
        if np.count_nonzero(recover) < self.min_recovered*prob.size:
            return prob
        # Only a broad patch counts. A thin dark strip along the verge is the
        # shadow of a kerb, barrier or hedge base, which the larger model also
        # tends to call road; filling it would widen the road into the barrier.
        k = max(5, int(round(self.broad*prob.shape[1])) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        core = cv2.erode(recover.astype(np.uint8), kernel)
        if not core.any():
            return prob
        recover = (recover & (cv2.dilate(core, kernel, iterations=2) > 0)).astype(np.uint8)
        joined = ((prob >= self.threshold) | (recover > 0)).astype(np.uint8)
        n, labels = cv2.connectedComponents(joined, connectivity=4)
        sure = prob >= .8
        counts = np.bincount(labels[sure], minlength=n)
        counts[0] = 0
        if not counts.any():
            return prob
        recover = (recover > 0) & (labels == int(counts.argmax()))
        if np.count_nonzero(recover) < self.min_recovered*prob.size:
            return prob
        out = prob.copy()
        out[recover] = np.maximum(out[recover], np.maximum(license[recover], self.road_min))
        self.last_fraction = float(recover.mean())
        self.useful = True
        return out
