"""Short-lived, RGB-only vehicle outlines for a preview ahead of inference."""
from collections import deque
import math

import cv2

from ..perception.occlusion import box_iou


VEHICLES = frozenset(('car', 'truck', 'bus', 'motorcycle', 'bicycle'))
MAX_AGE = .60


def _locate(source, current, box, *, partial=False):
    """Require fresh image evidence, allowing for size changes during a pass."""
    h, w = source.shape
    if not all(math.isfinite(v) for v in box):
        return None
    x, y, right, bottom = map(round, box)
    bw, bh = right - x, bottom - y
    if min(bw, bh) < 8 or x < 0 or y < 0 or right > w or bottom > h:
        return None
    patch = source[y:bottom, x:right]
    if cv2.meanStdDev(patch)[1][0, 0] < 8.:
        return None
    dx, dy = min(90, 12 + bw // 2), min(32, 6 + bh // 3)
    left, top = max(0, x - dx), max(0, y - dy)
    search = current[top:bottom + dy, left:right + dx]
    # Limit work per object, including vehicles filling most of the camera.
    shrink = min(1., 60. / max(bw, bh))
    if shrink < 1.:
        search = cv2.resize(search, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    best, found = (.64 if partial or min(bw, bh) < 13 else .57), None
    for scale in (1., 1.1, .91, 1.25):
        size = round(bw * shrink * scale), round(bh * shrink * scale)
        if min(size) < 6 or size[0] > search.shape[1] or size[1] > search.shape[0]:
            continue
        template = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
        if cv2.meanStdDev(template)[1][0, 0] < 6.:
            continue
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score > best:
            best = score
            found = (left + round(u / shrink), top + round(v / shrink),
                     min(w-1, left + round((u + size[0]) / shrink)),
                     min(h-1, top + round((v + size[1]) / shrink)))
        if best >= .91:
            break
    if found or partial or bw < 60 or bh < 24:
        return found
    # Passing cars can leave the image faster than a complete template
    # can follow. Require a match on the side still inside the camera.
    left_edge = x < w - right
    if min(x, w - right) > bw * .55:
        return None
    strip = round(.45 * bw)
    anchor = (right-strip, y, right, bottom) if left_edge else (x, y, x+strip, bottom)
    hit = _locate(source, current, anchor, partial=True)
    if hit is None:
        return None
    u, v, r, b = hit
    width = round(bw * (r-u) / strip)
    # Only a clipped template explains losing the full observation here.
    if left_edge and r <= width and r <= right:
        return 0, v, r, b
    if not left_edge and u + width >= w-1 and u >= x:
        return u, v, w-1, b
    return None


def _follow(before, now, seeds):
    if before.shape != now.shape:
        return []
    boxes = []
    for seed in seeds:
        box = _locate(before, now, seed)
        if box and not any(box_iou(box, other) > .55 for other in boxes):
            boxes.append(box)
    return boxes


class PreviewVehicles:
    """Bridge inference latency with short RGB steps, never renewing the detector deadline."""

    def __init__(self):
        self.history = deque(maxlen=10)
        self.origin = None
        self.previous = None
        self.tracks = []

    @property
    def boxes(self):
        return [box for box, _ in self.tracks]

    @property
    def deadline(self):
        return min((until for _, until in self.tracks), default=0.)

    def update(self, observation, clock, frame):
        stamp, source, detections = observation
        if self.history and (clock < self.history[-1][0] or self.history[-1][1].shape != frame.shape[:2]):
            self.history.clear()
            self.tracks.clear()
            self.origin = None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not self.history or clock - self.history[-1][0] >= .055:
            self.history.append((clock, gray))
        fresh = []
        if self.origin != stamp and 0. <= clock - stamp <= MAX_AGE:
            self.origin = stamp
            cars = [row for row in detections if row[0] in VEHICLES]
            seeds = [box for _, _, box in sorted(cars, key=lambda row: row[1], reverse=True)[:10]]
            if seeds:
                before = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
                # Reconstruct only the gap since the new network observation.
                for when, intermediate in self.history:
                    if seeds and stamp + .03 < when < clock - .025:
                        seeds = _follow(before, intermediate, seeds)
                        before = intermediate
                fresh = [(box, stamp + MAX_AGE) for box in _follow(before, gray, seeds)]
        # A new analysis can miss a moving car for a frame. Continue it only
        # with fresh pixel evidence and its own original expiry time.
        for old, until in self.tracks:
            if until < clock or len(fresh) >= 10:
                continue
            box = _locate(self.previous, gray, old)
            if box and not any(box_iou(box, other) > .35 for other, _ in fresh):
                fresh.append((box, until))
        self.tracks = fresh
        self.previous = gray
        return self.boxes


def draw_outlines(image, boxes):
    for box in boxes:
        cv2.rectangle(image, box[:2], box[2:], (25, 40, 55), 2, cv2.LINE_AA)
        cv2.rectangle(image, box[:2], box[2:], (30, 220, 255), 1, cv2.LINE_AA)
