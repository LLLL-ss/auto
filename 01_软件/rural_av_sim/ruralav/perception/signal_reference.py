"""Compare compact signal heads with their last confirmed red exposure."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


def _housing(lamps, boxes, head, spacing):
    """One fresh detector footprint must contain both sockets of this head."""
    x, y = head
    choices = [lamp for lamp in lamps if lamp.relevant and lamp.box in boxes
               and lamp.score >= .20 and lamp.box[0] <= x-.5 and lamp.box[2] >= x+.5
               and lamp.box[1] <= y-.5 and lamp.box[3] >= y+spacing
               and 2 <= lamp.box[2]-lamp.box[0] <= 1.35*spacing
               and spacing+1 <= lamp.box[3]-lamp.box[1] <= 2.5*spacing]
    return choices[0] if len(choices) == 1 else None


def _switched(before, now, columns, following):
    """Require extinction, two unchanged dividers and a new lower light, per head."""
    if now.shape != before.shape or len(now) < 8:
        return None
    after = now.astype(np.int16)
    old = before.astype(np.int16)
    b, g, r = after.transpose(2, 0, 1)
    ob, og, red = old.transpose(2, 0, 1)
    # Check the entire crop for a competing red or amber, including a
    # single pixel in a column next to the original aperture.
    stop = ((r >= 210) & (r-g >= 55) & (g < 190) & (b < 165))
    hot = ((r >= 235) & (g >= 225) & (b >= 85)) | ((r >= 165) & (r-g >= 65) & (b < 40))
    if stop.any() or hot[:-2].any() or (g[:-2] >= 230).any():
        return None
    upper = (1, columns)
    if (red[upper].min() < 235 or (red-og)[upper].min() < 55 or ob[upper].max() > 160
            or r[upper].max() >= 170 or (red-r)[upper].min() < 75 or g[upper].min() >= 110):
        return None
    # The centre socket between the two dividers must remain dark. A
    # constant background without an actual lamp stack is insufficient.
    for face in (old, after):
        blue, green, rr = face.transpose(2, 0, 1)
        rim = (rr >= 155) & (rr > green) & (green >= 115) & (green-blue >= 55)
        if (not rim[[2, -3]].any(axis=1).all() or green[3:-3, columns].min() > 120
                or green[3:-3, columns].max() >= 190 or rr[3:-3, columns].max() >= 225):
            return None
    delta = after-old
    middle = (g[3:-3] >= 190) | (r[3:-3] >= 225)
    if ((middle & (delta[3:-3, :, 1:].max(axis=2) > 35)).any()
            or np.abs(delta[3:-3, columns]).max() > (60 if following else 35)):
        return None
    # Align emission with an extinguished red column. At least one head
    # must still have a strong core when tracking a released pair.
    lower = (slice(-2, None), columns)
    fresh = ((g >= 220) & (g-r >= 15) & (r > 130) & (b > 95) & (b < 220)
             & (g-b >= 30) & (og < 145) & (g-og >= 90) & (b-ob >= 45))
    strong = fresh & (g >= 241) & (g-r >= 23)
    if not fresh[lower].any() or (og[-2:, columns] >= 225).any():
        return None
    peak = np.where(fresh[lower], g[lower]-r[lower], -1)
    row, col = np.unravel_index(peak.argmax(), peak.shape)
    return int(col)+columns.start, int(row)+len(old)-2, bool(strong[lower].any())


@dataclass
class SignalPairReference:
    """Geometry and a narrow strip of pixels, never a stored permission."""
    heads: tuple
    spacing: int
    top: int
    strip: np.ndarray
    frame_shape: tuple

    @classmethod
    def capture(cls, image, faces, lamps, boxes):
        if (len(faces) != 2 or image is None or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8 or not boxes):
            return None
        heads = tuple((x, y) for x, y, _ in faces)
        span = heads[1][0]-heads[0][0]
        spacing = round(.2*span)
        if (not 6 <= spacing <= 8 or abs(heads[0][1]-heads[1][1]) > 1.
                or any(y % 1 != .5 or len(face) != spacing+2 for _, y, face in faces)):
            return None
        for head in heads:
            lamp = _housing(lamps, boxes, head, spacing)
            x, y = map(int, head)
            if x < 2 or x+2 > image.shape[1] or y < 1 or y+spacing >= len(image):
                return None
            if lamp is None or lamp.color != 'red' or lamp.shape != 'round':
                return None
        top = max(0, int(heads[0][1]-span))
        return cls(heads, spacing, top, image[top:int(heads[0][1]+span)].copy(), image.shape)

    def _same_side_strip(self, image, lamp):
        """A remote vertical band already present throughout the red exposure."""
        (left, _), (right, _) = self.heads
        x, y, u, v = map(round, lamp.box)
        h, w = v-y, u-x
        if (lamp.color != 'yellow' or max(x-right, left-u) < 1.75*(right-left)
                or not 3 <= w <= h*.6 or h < self.spacing or lamp.size_px < h+1
                or x < 1 or u >= image.shape[1] or not self.top < y < v < self.top+len(self.strip)):
            return False
        patch = image[y:v, x:u]
        b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
        band = (r >= 180) & (g >= 140) & (r-g >= 8) & (g-b >= 65)
        if (band.sum(axis=0).max() < .7*h or (g >= 240).any()
                or ((r-g >= 60) & (r >= 185) & (g < 165)).any()):
            return False
        # Match one pixel of vibration only. A local new red or yellow
        # source must not be averaged away by the rest of the housing.
        search = self.strip[y-self.top-1:v-self.top+1, x-1:u+1]
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, match, _, (dx, dy) = cv2.minMaxLoc(scores)
        previous = search[dy:dy+h, dx:dx+w]
        change = cv2.absdiff(previous, patch)
        lit = ((r >= 220) & (g >= 205) & (b >= 85)) | ((r >= 185) & (r-g > 66) & (g < 185))
        return match >= .92 and change.mean() <= 15 and not (change[lit, 1:] > 24).any()

    def observe(self, image, positions, lamps, boxes, *, following):
        """Return two current centres for the ordinary vote, or leave all lamps untouched."""
        if (image is None or not positions or len(positions) != 2 or image.shape != self.frame_shape
                or image.dtype != self.strip.dtype
                or any(math.dist(a, b) > 1. for a, b in zip(self.heads, sorted(positions)))):
            return ()
        found, outside, cores = [], [], []
        for px, py in self.heads:
            lamp = _housing(lamps, boxes, (px, py), self.spacing)
            if (lamp is None or lamp.color not in ('yellow', 'green')
                    or lamp.shape not in ('unknown', 'digits', 'arrow_left', 'arrow_right', 'arrow', 'arrow_up')
                    or lamp.color == 'yellow' and lamp.size_px < .75*(lamp.box[3]-lamp.box[1])):
                return ()
            x, y = int(px), int(py)-1
            face = self.strip[y-self.top:y-self.top+self.spacing+2, x-2:x+2]
            now = image[y:y+self.spacing+2, x-2:x+2]
            columns = slice(1 if px == x else 2, 3)
            change = _switched(face, now, columns, following)
            if change is None:
                return ()
            if lamp.shape.startswith('arrow'):
                # Reject directed sources unless only the same paint around
                # a previously round lamp generated the elongated crop.
                a, b, u, v = map(round, lamp.box)
                if (lamp.color != 'yellow' or not 0 <= a < u <= image.shape[1]
                        or not self.top <= b < v <= self.top+len(self.strip)):
                    return ()
                delta = cv2.absdiff(image[b:v, a:u], self.strip[b-self.top:v-self.top, a:u])
                delta[max(0, y-b):y+self.spacing+2-b, max(0, x-2-a):x+2-a] = 0
                if delta.max() > 36:
                    return ()
            col, row, strong = change
            cores.append((x-2+col+.5, y+row+.5, strong))
            found.append(lamp)
        if (found[0] is found[1] or abs(cores[0][1]-cores[1][1]) > 1.
                or sum(strong for x, y, strong in cores) < (1 if following else 2)):
            return ()
        for lamp in lamps:
            if not lamp.relevant or lamp.color == 'off' or any(lamp is l for l in found):
                continue
            if lamp.box not in boxes or not self._same_side_strip(image, lamp):
                return ()
            outside.append(lamp)
        # Commit only after all foreground and background checks pass.
        pair = tuple((x, y) for x, y, _ in cores)
        for lamp in found:
            lamp.color, lamp.shape, lamp.size_pair_px = 'green', 'round', pair
            lamp.size_px = max(1., (pair[1][0]-pair[0][0])*.22/3.)
        for lamp in outside:
            lamp.relevant = False
        return pair
