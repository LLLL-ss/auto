"""Compare road candidates using current image evidence, not confidence alone."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


MAX_UNOBSERVED_FRACTION = .25
UNOBSERVED_CONFIDENCE_CAP = .55
MIN_REFINEMENT_CONFIDENCE = .65


def unobserved_fraction(scan):
    valid = scan.weight > 0
    unseen = valid & ~(scan.left_ok | scan.right_ok)
    if not valid.size:
        return 0.
    return np.mean(unseen) / max(np.mean(valid), 1e-9)


def refinement_can_win(scan):
    """Check the trial scan only. Failed scans can only yield hold or fail."""
    return bool(scan.ok and (UNOBSERVED_CONFIDENCE_CAP >= MIN_REFINEMENT_CONFIDENCE
                             or unobserved_fraction(scan) <= MAX_UNOBSERVED_FRACTION))


def clipped_pavement(scan):
    """Strong semantic pavement with both verges outside the near field of view."""
    if (not scan.ok or scan.prob_map is None or not scan.seg_prob >= .95
            or not unobserved_fraction(scan) >= .5):
        return None
    prob = scan.prob_map
    pavement = prob[prob.shape[0] // 2:] >= .8
    if not pavement.size or not np.all(pavement[len(pavement)*2//3:].mean(axis=1) >= .97):
        return None
    return pavement


def clipped_near_rows(scan):
    """Both verges leave the image throughout the closest two thirds of the scan.

    The extractor orders the rows near to far. A positive weight with no
    observed edge requires a full-width run and measured central pavement.
    Missing rows, inferred single edges and box exclusions are not enough.
    """
    n = (2 * len(scan.weight) + 2) // 3
    return bool(scan.ok and n and np.all((scan.weight[:n] > 0)
                                         & ~(scan.left_ok[:n] | scan.right_ok[:n])))


def same_clipped_view(review, t, pavement):
    """Bound redundant work by the last actual trial, never by a skipped frame."""
    if review is None or pavement is None:
        return False
    observed, mask = review
    if not 0. < t - observed <= .6 or pavement.shape != mask.shape:
        return False
    delta = pavement != mask
    # A local interruption (e.g. a narrow transverse gap) can be tiny in area.
    return bool(delta.mean() <= .015 and delta.mean(axis=1).max() <= .15
                and delta.mean(axis=0).max() <= .12)


@dataclass
class ClippedReview:
    """One actual unsuccessful geometry trial, never refreshed by a skip."""
    timestamp: float
    pavement: np.ndarray
    straight: bool
    sample: tuple | None = None
    near: np.ndarray | None = None

    @staticmethod
    def stationary_sample(speed, source, key):
        if 0. <= speed <= .03 and key is not None and np.isfinite(key):
            return source, key
        return None

    @staticmethod
    def near_field(image):
        return image[image.shape[0]*5//8:]

    @classmethod
    def record(cls, t, pavement, straight, sample, image):
        near = cls.near_field(image).copy() if sample is not None else None
        return cls(t, pavement, straight, sample, near)

    def redundant(self, t, pavement, straight, sample, image):
        if not same_clipped_view((self.timestamp, self.pavement), t, pavement):
            return False
        if straight and self.straight:
            return True
        # An unavailable flow pair is not evidence of stillness. Require two
        # independently measured stops and compare the raw near field as well
        # as the full semantic mask. No displacement or yaw is inferred here.
        if (sample is None or self.sample is None or sample[0] != self.sample[0]
                or sample[1] <= self.sample[1] or self.near is None):
            return False
        current = self.near_field(image)
        if current.shape != self.near.shape or min(current.shape[:2]) < 8:
            return False
        delta = cv2.absdiff(current, self.near)
        if max(cv2.mean(delta)) > 5.:
            return False
        # Sliding windows catch small objects straddling tile boundaries.
        return bool(cv2.blur(delta, (8, 8)).max() <= 18)


def needs_refinement(road, threshold=.65):
    if road.status == "ok" and road.confidence >= threshold:
        return False
    parts=road.conf_parts
    # A second network cannot observe verges that are outside the image.
    # Preserve refinement for weak segmentation, bad fits or temporal loss.
    if (road.status=="low" and road.confidence>=.35 and parts.get("inferred_fraction",0.)>=.25
            and parts.get("fit",0.)>=.7 and parts.get("inlier_frac",0.)>=.85
            and parts.get("seg",0.)>=.6 and parts.get("temporal",0.)>=.4):
        return False
    return True


def mask_support(road, prob, img_w, img_h, threshold=0.5):
    if road.center_px is None:
        return 0.0
    h, w = prob.shape
    pts = road.center_px * [w / img_w, h / img_h]
    pts = pts[np.isfinite(pts).all(1)].round().astype(int)
    if not len(pts):
        return 0.0
    valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if valid.mean() < 0.8:
        return 0.0
    pts = pts[valid]
    return float(np.mean(prob[pts[:, 1], pts[:, 0]] >= threshold))


def prefer_refinement(base, candidate, base_prob, candidate_prob, img_w, img_h, threshold=0.5):
    """A held or unsupported curve cannot win by reporting high confidence."""
    if candidate.status not in ("ok", "low"):
        return False
    support = mask_support(candidate, candidate_prob, img_w, img_h, threshold)
    if support < 0.95 or candidate.confidence < MIN_REFINEMENT_CONFIDENCE:
        return False
    if candidate.conf_parts.get("temporal", 1.0) < 0.4:
        return False
    if base.status not in ("ok", "low"):
        return True
    old_support = mask_support(base, base_prob, img_w, img_h, threshold)
    return candidate.confidence * support > base.confidence * old_support + 0.15
