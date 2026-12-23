"""Look for alternating road and paint across a calibrated camera's path."""
import math

import cv2
import numpy as np


class ZebraPreview:
    def __init__(self, camera):
        self.grid = None
        if not camera.calibrated:
            return
        self.shape = camera.height, camera.width
        # Sample the pavement at 10 cm intervals along the road and
        # 32 points per metre across it. Cache the camera projection.
        self.depth = np.arange(2., 13.1, .1)
        x, y = np.meshgrid(self.depth, np.arange(-72, 73)/32., indexing="ij")
        u, v = camera.ground_to_image(x, y)
        valid = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < camera.width-1)
        valid &= (v > 0) & (v < .875*camera.height)
        self.valid = valid.reshape(x.shape).all(axis=1)
        self.rows = v.reshape(x.shape)[:, y.shape[1]//2]
        self.grid = tuple(np.where(valid, a, -1).reshape(x.shape).astype(np.float32) for a in (u, v))
        self.reset()

    def reset(self):
        self.previous = self.seen = None

    def locate(self, image):
        if self.grid is None or image.shape != (*self.shape, 3):
            return None
        strip = cv2.remap(image, *self.grid, cv2.INTER_LINEAR)
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        line = cv2.blur(gray, (3, 3)).astype(np.float32)
        # A full period matches the same stripe, half a period swaps
        # paint and road. Require this on both sides of the optical axis.
        good = np.zeros(len(line), dtype=bool)
        for period in (26, 32, 38):
            half = period//2
            flip = np.abs(line[:, half:]-line[:, :-half])
            same = np.abs(line[:, period:]-line[:, :-period])
            contrast = np.minimum(flip[:, :60].mean(1), flip[:, -60:].mean(1))
            good |= (contrast > 22.) & (contrast > 1.65*same.mean(1))
        # Three short dashes can also match one period and reverse at its
        # midpoint. Reject excessive transitions across the 4.5 m strip.
        mid = (line.max(1) + line.min(1)) * .5
        bright = line > mid[:, None]
        edges = np.count_nonzero(bright[:, 1:] != bright[:, :-1], axis=1)
        good &= self.valid & (line.max(1) >= 155) & (edges <= 14)
        # At distance one image row can project to many ground samples.
        # Require at least three distinct image rows and 0.6 m of support.
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2):
            if hi-lo >= 7 and abs(self.rows[lo]-self.rows[hi-1]) >= 2.:
                return float(self.depth[lo])
        return None

    def update(self, image, t):
        if not math.isfinite(t) or self.grid is None:
            self.reset()
            return False
        if self.previous and not 0. < t-self.previous[0] <= .58:
            self.reset()
        distance = self.locate(image)
        if distance is not None:
            if (self.previous and self.previous[1] is not None
                    and -.8 <= self.previous[1]-distance <= 2.5):
                self.seen = t
        self.previous = t, distance
        # Keep a speed cap briefly as the paint disappears under the hood.
        return self.seen is not None and 0. <= t-self.seen <= .85
