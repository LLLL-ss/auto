"""Keep wiper-covered pixels out of current road and object evidence.

Only a measured, time-aligned planar warp may supply a short road prior. That
prior is explicitly inferred and never becomes a currently observed verge.
Images are not inpainted and hidden object distances are not invented.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def resized_mask(mask, shape):
    if mask is None or not np.any(mask):
        return None
    return cv2.resize((np.asarray(mask) > 0).astype(np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def mask_boxes(mask):
    if mask is None or not np.any(mask):
        return []
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(float(x), float(y), float(x+w), float(y+h))
            for contour in contours for x, y, w, h in [cv2.boundingRect(contour)] if w*h > 8]


def box_overlap(mask, box):
    if mask is None:
        return 0.
    h, w = mask.shape
    if not all(math.isfinite(v) for v in box):
        return 0.
    x1, y1 = np.clip(np.floor(box[:2]).astype(int), [0, 0], [w, h])
    x2, y2 = np.clip(np.ceil(box[2:]).astype(int), [0, 0], [w, h])
    return float(np.mean(mask[y1:y2, x1:x2] > 0)) if x2 > x1 and y2 > y1 else 0.


def contact_overlap(mask, box):
    if mask is None:
        return 0.
    x1, y1, x2, y2 = box
    return box_overlap(mask, (x1, max(y1, y2-max(8., .12*(y2-y1))), x2, y2))


class OcclusionSupport:
    def __init__(self, cfg):
        self.options = cfg.get("wiper", {})
        self.max_age = float(self.options.get("road_prior_max_age_s", .20))
        self.reset()

    def reset(self):
        self.probability = self.timestamp = None
        self.inferred_fraction = 0.

    def commit(self, probability, timestamp, active):
        if not active:
            self.probability = probability.copy()
            self.timestamp = timestamp

    def prior(self, shape, mask, transform, timestamp, observation_dt_s):
        self.inferred_fraction = 0.
        hidden = resized_mask(mask, shape)
        out = np.zeros(shape, np.float32)
        if hidden is None or self.probability is None or transform is None:
            return out
        age = timestamp-self.timestamp
        # A homography measured over another time interval cannot transport
        # this cached probability correctly, even if it is only one frame old.
        if (not 0 < age <= self.max_age or not math.isfinite(observation_dt_s)
                or abs(observation_dt_s-age) > .01):
            return out
        original_h, original_w = mask.shape
        scale = np.diag([shape[1]/original_w, shape[0]/original_h, 1.])
        mapped = scale @ np.asarray(transform, float) @ np.linalg.inv(scale)
        warped = cv2.warpPerspective(self.probability, mapped, (shape[1], shape[0]),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[hidden] = warped[hidden]
        self.inferred_fraction = float(np.mean(hidden & (warped > .5)))
        return out

    @staticmethod
    def protect(probability, mask, prior=None):
        hidden = resized_mask(mask, probability.shape)
        if hidden is None:
            return probability
        result = probability.copy()
        result[hidden] = 0. if prior is None else prior[hidden]
        return result

    @staticmethod
    def exclude(probability, mask):
        return OcclusionSupport.protect(probability, mask)


def mark_obstacles(obstacles, mask):
    """Retain current object detections but reject contaminated range and TTC."""
    for ob in obstacles:
        ob.wiper_overlap = box_overlap(mask, ob.box)
        ob.wiper_contact_occluded = contact_overlap(mask, ob.box) > .10
        if ob.wiper_overlap > .10 or ob.wiper_contact_occluded:
            ob.ttc_s = math.inf
            if "雨刷遮挡" not in ob.classification_note:
                ob.classification_note += "；雨刷遮挡，当前尺寸变化不用于TTC"


def filter_blade_detections(data, mask):
    """Reject only boxes dominated by the blade before tracker association.

    Partial overlap and compact boxes are retained, including people or cars
    behind a wiper. Rejection requires both blade coverage and a blade-like
    wide strip; a masked small pedestrian cannot be erased by overlap alone.
    """
    if mask is None or not np.any(mask) or not len(data):
        return data
    keep = [not (box_overlap(mask, row[:4]) >= .80 and row[2]-row[0] >= .30*mask.shape[1]
                 and (row[2]-row[0]) >= 3.*max(1., row[3]-row[1])) for row in data]
    return data[np.asarray(keep, bool)]
