"""Conservative two-frame camera translation for the optional RGB tracker experiment."""
from __future__ import annotations

import cv2
import numpy as np


class BackgroundShift:
    """Move only live track centres before ByteTrack associates this frame's detections.

    Work in reduced image coordinates, exclude detected objects at both ends,
    and require agreeing background points across the view. Never create a box,
    change its scale or score, or extend a lost track's lifetime.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.last_shift = None
        self.applied_frames = 0

    @staticmethod
    def _estimate(previous, current, old_mask, new_mask):
        p = cv2.goodFeaturesToTrack(previous, 160, .015, 6, mask=old_mask)
        if p is None or len(p) < 16:
            return None
        opts = dict(winSize=(19, 19), maxLevel=3)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, p, None, **opts)
        if q is None:
            return None
        back, rev, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None, **opts)
        if back is None:
            return None
        a, b = p[:, 0], q[:, 0]
        h, w = current.shape
        good = (ok.ravel() != 0) & (rev.ravel() != 0) & (np.linalg.norm(back[:, 0]-a, axis=1) < .8)
        good &= (b[:, 0] >= 0) & (b[:, 0] < w-1) & (b[:, 1] >= 0) & (b[:, 1] < h-1)
        a, b = a[good], b[good]
        if len(a) < 16:
            return None
        ix, iy = np.rint(b).astype(int).T
        eligible = new_mask[iy, ix] != 0
        a, b = a[eligible], b[eligible]
        if len(a) < 16:
            return None
        flow = b-a
        inliers = np.linalg.norm(flow-np.median(flow, axis=0), axis=1) < 2.5
        if inliers.sum() < max(12, .6*len(a)) or np.ptp(a[inliers, 0]) < .40*w:
            return None
        shift = np.median(flow[inliers], axis=0)
        return shift if 2 <= np.linalg.norm(shift) <= .10*w else None

    def update(self, image, boxes, tracks, t, occlusion=None):
        self.last_shift = None
        h, w = image.shape[:2]
        # Skip both sides of wiper events rather than extrapolating through them.
        if min(h, w) < 32 or (occlusion is not None and np.any(occlusion)):
            self.previous = None
            return
        sw = min(480, w)
        sh = max(1, round(h*sw/w))
        if sh < 24:
            self.previous = None
            return
        scale = np.array([sw/w, sh/h])
        gray = cv2.cvtColor(cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[sh//10:4*sh//5, :] = 255  # don't estimate motion from bonnet or dash overlay
        for box in boxes:
            a, b = np.floor(box[:2]*scale).astype(int)-4
            c, d = np.ceil(box[2:4]*scale).astype(int)+4
            cv2.rectangle(mask, (a, b), (c, d), 0, -1)
        prev = self.previous
        self.previous = (gray, mask, (h, w), t)
        if not tracks or prev is None or prev[2] != (h, w) or not 0 < t-prev[3] <= .25:
            return
        delta = self._estimate(prev[0], gray, prev[1], mask)
        if delta is None:
            return
        shift = delta/scale
        for track in tracks:
            if track.mean is not None:
                track.mean[:2] += shift
        self.last_shift = tuple(map(float, shift))
        self.applied_frames += 1
