"""Compare road candidates using current image evidence, not confidence alone."""
from __future__ import annotations

import numpy as np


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
    if support < 0.95 or candidate.confidence < 0.65:
        return False
    if candidate.conf_parts.get("temporal", 1.0) < 0.4:
        return False
    if base.status not in ("ok", "low"):
        return True
    old_support = mask_support(base, base_prob, img_w, img_h, threshold)
    return candidate.confidence * support > base.confidence * old_support + 0.15
