"""Compare compact signal heads with their last confirmed red exposure."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..types import TrafficLamp


def _housing(lamps, boxes, head, spacing):
    """One fresh detector footprint must contain both sockets of this head."""
    x, y = head
    choices = [lamp for lamp in lamps if lamp.relevant and lamp.box in boxes
               and lamp.score >= .20 and lamp.box[0] <= x-.5 and lamp.box[2] >= x+.5
               and lamp.box[1] <= y-.5 and lamp.box[3] >= y+spacing
               and 2 <= lamp.box[2]-lamp.box[0] <= 1.35*spacing
               and spacing+1 <= lamp.box[3]-lamp.box[1] <= 2.5*spacing]
    return choices[0] if len(choices) == 1 else None


def reobserve_red_pair(image, faces, lamps, boxes):
    """Recheck both upper apertures in place after one housing detection drops.

    Only the caller's immediately preceding confirmed red is eligible. The
    previous pixels identify the sockets, never the colour of this exposure.
    Both faces must still show a red source and two dark, separated sockets.
    """
    if (len(faces) != 2 or image is None or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8):
        return ()
    active = [lamp for lamp in lamps if lamp.relevant and lamp.color != 'off']
    if (len(active) != 1 or active[0].color != 'yellow' or active[0].shape != 'unknown'
            or active[0].box not in boxes or active[0].score < .2):
        return ()
    heads = tuple((x, y) for x, y, _ in faces)
    spacing = len(faces[0][2])-2
    if (spacing != 5 or abs(heads[0][1]-heads[1][1]) > .5
            or abs(.2*(heads[1][0]-heads[0][0])-spacing) > .5):
        return ()
    missing = []
    for cx, cy, old in faces:
        x, y = int(cx), int(cy)
        if (old.shape != (spacing+2, 4, 3) or cx-x not in (0., .5) or cy-y != .5
                or x < 2 or x+2 > image.shape[1] or y < 1 or y+spacing >= len(image)):
            return ()
        lamp = _housing(lamps, boxes, (cx, cy), spacing)
        if lamp is None:
            if any(l.box[0] <= cx <= l.box[2] and l.box[1] <= cy <= l.box[3] for l in lamps):
                return ()
            missing.append((cx, cy))
        elif lamp is not active[0]:
            return ()
        now = image[y-1:y+spacing+1, x-2:x+2]
        # A sampled one-column centre can lie on the left of a two-pixel
        # luminous disc. Use exactly the same two columns in both frames.
        start = 1 if cx == x else 2
        columns = slice(start, start+2)
        steady_rim = cv2.absdiff(old, now)[2].max(axis=1) <= 16
        for face in (old, now):
            b, g, r = face.astype(np.int16).transpose(2, 0, 1)
            red = (r >= 210) & (r-g >= 45) & (g < 205) & (b < 165)
            rim = (r >= 155) & (r > g) & (g >= 115) & (g-b >= 55)
            if (not red[1, columns].all() or r[1, columns].max() < 235 or red[1].sum() != 2
                    or not rim[2:5:2, columns].all() or face[3:6:2, columns].max() >= 175
                    or (g[2:] >= 230).any() or red[3:].any()
                    or (red[2] & ~(steady_rim & rim[2] & (g[2] >= 150)
                                   & (r[2]-g[2] < 65) & (b[2] < 60))).any()
                    or ((g[2:] > r[2:]+10) & (g[2:] >= 160)).any()):
                return ()
    if len(missing) != 1:
        return ()
    cx, cy = missing[0]
    # Zero confidence distinguishes the pixel observation from a detector hit.
    lamps.append(TrafficLamp((cx-1.5, cy-1., cx+1.5, cy+spacing+1.), 0., 'red', 'round', True))
    for lamp in (active[0], lamps[-1]):
        lamp.color, lamp.shape, lamp.size_pair_px = 'red', 'round', heads
        lamp.size_px = (heads[1][0]-heads[0][0])*.22/3.
    return heads


def compact_socket_change(image, faces, positions, lamps, boxes):
    """Measure a complete change of both two-column lamps at fixed image coordinates.

    Chroma subsampling can mix a yellow divider into the lower lens. Use
    the other apertures as controls for the change in each column. A
    detector must still observe a housing, and both faces must be present
    in the image even when only one has a detector box.
    """
    if (len(faces) != 2 or not positions or image is None or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not boxes):
        return False
    heads = [(x, y) for x, y, _ in faces]
    (left, top), (right, other) = heads
    if (heads != sorted(positions) or top != other or top % 1 != .5
            or not 4. <= .2*(right-left) <= 5. or left % 1 != .5 or right % 1 != .5):
        return False
    found = [_housing(lamps, boxes, head, 5) for head in heads]
    observed = [lamp for lamp in found if lamp is not None]
    if (not observed or len(observed) != len(lamps) or len(boxes) != len(observed)
            or any(lamp.color != 'yellow' or lamp.shape != 'unknown' for lamp in observed)):
        return False
    for cx, cy, reference in faces:
        x, y = int(cx), int(cy)
        if (reference.shape != (7, 4, 3) or x < 2 or y < 1
                or x+2 >= image.shape[1] or y+5 >= image.shape[0]):
            return False
        old = reference.astype(np.int16)
        now = image[y-1:y+6, x-2:x+2].astype(np.int16)
        delta = now-old
        # The rim next to a lit socket can change brightness. The middle
        # socket, divider below it and background must remain stationary.
        if (np.abs(delta[:, :2]).max() > 32 or np.abs(delta[3:5]).max() > 32
                or np.abs(delta[0]).max() > 32 or (delta[2, 2:, 1:] > 25).any()):
            return False
        for face in (old, now):
            b, g, r = face[:, 2:].transpose(2, 0, 1)
            paint = (r > g) & (g >= 115) & (g-b >= 55)
            if (not paint[[2, 4]].all() or face[3, 2:].max() >= 175
                    or (g[:5] >= 225).any() or (r[2:5]-g[2:5] >= 65).any()):
                return False
        # Verify extinction in both sampled columns and reject additional
        # stop-colour cores, including immediately outside the saved crop.
        b, g, r = old[1, 2:].T
        if (r.min() < 225 or (r-g).min() < 45 or b.max() >= 165
                or now[1, 2:].max() >= 170 or delta[1, 2:, 2].max() > -70
                or old[5, 2:].max() >= 175):
            return False
        b, g, r = image[y-1:y+6, x-2:x+3].astype(np.int16).transpose(2, 0, 1)
        if (((r >= 210) & (r-g >= 55) & (b < 165)).any()
                or (g[:5] >= 225).any() or (g[5:, [0, 1, 4]] >= 225).any()):
            return False
        # A central green-dominant core and a synchronous response in
        # the second column and on the lower edge are all necessary.
        if (g[5, 3] < 230 or g[5, 3]-r[5, 3] < 8 or g[5, 3]-b[5, 3] < 60
                or b[5, 3] < 95 or delta[5, 3, 1] < 95 or delta[5, 3, 0] < 55
                or delta[5, 3, 1]-delta[5, 3, 2] < 15
                or g[5, 2] < 180 or delta[5, 2, 1] < 35
                or delta[6, 2:, 1].min() < 25 or g[6, 2] < 205):
            return False
    return True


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
