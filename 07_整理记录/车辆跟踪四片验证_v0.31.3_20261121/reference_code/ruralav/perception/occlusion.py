"""Temporal evidence for weak detections and bounded LK recovery between detections."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from ..types import Obstacle


def box_iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:4], b[2:4])
    inter = float(np.prod(np.maximum(hi - lo, 0.)))
    aa = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    ab = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-6)


def pairwise_iou(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0.), axis=2)
    aa = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0.), axis=1)
    ab = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0.), axis=1)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


class WeakConfirmation:
    """Only repeated spatially consistent weak boxes may start a new track.

    Promotion changes the association input only. The caller keeps the original
    model confidence for display, ranging, and export.
    """
    def __init__(self, names, strong=.35, minimum=.18, frames=3):
        self.names, self.strong, self.minimum = names, strong, minimum
        self.frames = max(2, int(frames))
        self.reset()

    def reset(self):
        self.previous = []

    def family(self, cls):
        name = self.names[int(cls)]
        return "vehicle" if name in {"car", "bus", "truck"} else name

    def update(self, detections):
        output = detections.copy()
        previous, current = self.previous, []
        used = set()
        overlaps = pairwise_iou(detections[:, :4], [p[0][:4] for p in previous])
        families = [self.family(p[0][5]) for p in previous]
        # One previous observation can support at most one current candidate.
        for i in np.argsort(-detections[:, 4]):
            row = detections[i]
            if min(row[2:4] - row[:2]) < 8:
                continue
            # Match established evidence first: a changing visible fragment
            # must not steal the history of the already confirmed whole body.
            matches = [(bool(previous[j][3]), sum(previous[j][1]), float(overlaps[i, j]), j)
                       for j in range(len(previous))
                       if j not in used and overlaps[i, j] >= .4 and self.family(row[5]) == families[j]]
            _, _, overlap, match = max(matches, default=(False, 0, 0., -1))
            evidence = []
            established = row[4] >= self.strong
            if overlap >= .4:
                used.add(match)
                evidence = previous[match][1]
                established |= previous[match][3]
            evidence = (evidence + [int(row[4] >= self.minimum)])[-(self.frames + 2):]
            established |= sum(evidence) >= self.frames
            current.append((row.copy(), evidence, 0, established))
            if established and row[4] < self.strong:
                output[i, 4] = self.strong + 1e-4
        # One missing/very weak frame may interrupt an occluded body's output.
        # Evidence still expires within a five-frame window (default).
        current.extend((p[0], (p[1] + [0])[-(self.frames + 2):], p[2] + 1, p[3])
                       for j, p in enumerate(previous) if j not in used and p[2] < 1)
        self.previous = current[:100]
        return output


@dataclass
class _VisibleTrack:
    obstacle: Obstacle
    detected_at: float
    points: np.ndarray | None = None


class ShortOcclusionTracker:
    """Keep a confirmed object only while current-frame optical flow supports it.

    No stationary box, old distance, or TTC is substituted for a missing model
    observation. The deadline is measured from the last detector observation.
    """
    def __init__(self, hold_s=.25, width=640, max_tracks=8, near_hold_s=None):
        self.hold_s, self.width = float(hold_s), int(width)
        # A near or large object is the one that matters most while the model
        # misses it for a few frames; it is followed longer, still only while
        # this frame's optical flow supports it.
        self.near_hold_s = max(self.hold_s, float(near_hold_s if near_hold_s is not None else hold_s))
        self.max_tracks = int(max_tracks)
        self.lk = dict(winSize=(21, 21), maxLevel=2,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02))
        self.reset()

    def reset(self):
        self.previous = self.previous_t = None
        self.previous_occlusion = None
        self.tracks = {}

    @staticmethod
    def _family(name):
        return "vehicle" if name in {"car", "bus", "truck"} else name

    def update(self, image, t, detected, occlusion_mask=None):
        if self.hold_s <= 0:
            return detected
        h, w = image.shape[:2]
        ww = min(self.width, w)
        gray = cv2.cvtColor(cv2.resize(image, (ww, round(h * ww / w))), cv2.COLOR_BGR2GRAY)
        scale = np.array([gray.shape[1] / w, gray.shape[0] / h], dtype=np.float32)
        current_occlusion = None
        if occlusion_mask is not None:
            raw_mask = np.asarray(occlusion_mask)
            if raw_mask.ndim != 2 or raw_mask.shape != image.shape[:2] or not np.isfinite(raw_mask).all():
                raise ValueError("obstacle occlusion_mask must match image height and width with finite values")
            if np.any(raw_mask):
                current_occlusion = (cv2.resize((raw_mask > 0).astype(np.float32), gray.shape[::-1],
                                    interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)*255
        if (self.previous is not None and (self.previous.shape != gray.shape or
                not 0 < t - self.previous_t <= max(self.hold_s, .2))):
            self.reset()
        output = list(detected)
        alive = {ob.track_id for ob in detected}
        next_tracks = {}
        if self.previous is not None:
            near = lambda box: box[3] >= .6*h or box[3]-box[1] >= .15*h
            missing = [(tid, tr) for tid, tr in self.tracks.items()
                       if tid not in alive and 0 < t - tr.detected_at <=
                       (self.near_hold_s if near(tr.obstacle.box) else self.hold_s) + 1e-9]
            missing.sort(key=lambda item: item[1].obstacle.score, reverse=True)
            for tid, tr in missing[:self.max_tracks]:
                ob = tr.obstacle
                if any(self._family(ob.cls) == self._family(now.cls) and box_iou(ob.box, now.box) > .3
                       for now in detected):
                    continue
                recovered = self._follow(tr, gray, scale, w, h,
                                         self.previous_occlusion, current_occlusion)
                if recovered is None:
                    continue
                box, points = recovered
                if any(self._family(ob.cls) == self._family(now.cls) and box_iou(box, now.box) > .3
                       for now in detected):
                    continue
                age = t - tr.detected_at
                held = Obstacle(tid, ob.cls, ob.score, box, detection_source="optical_flow",
                                observation_age_s=age, original_cls=ob.original_cls,
                                classification_source=ob.classification_source,
                                classification_note=ob.classification_note)
                output.append(held)
                next_tracks[tid] = _VisibleTrack(held, tr.detected_at, points)
        for ob in detected:
            if ob.track_id is not None:
                next_tracks[ob.track_id] = _VisibleTrack(ob, t)
        self.tracks = next_tracks
        self.previous, self.previous_t = gray, t
        self.previous_occlusion = current_occlusion
        return output

    @staticmethod
    def _clear_paths(a, b, blocked):
        if not len(a):
            return np.zeros(0, bool)
        shape = np.array(blocked.shape[::-1])
        in_bounds = (np.isfinite(a).all(1) & np.isfinite(b).all(1)
                     & (a >= 0).all(1) & (b >= 0).all(1)
                     & (a < shape).all(1) & (b < shape).all(1))
        clear = in_bounds & (np.linalg.norm(b-a, axis=1) <= max(24., .2*blocked.shape[1]))
        indices = np.flatnonzero(clear)
        if len(indices):
            delta = b[indices]-a[indices]
            steps = max(1, int(np.ceil(np.max(np.abs(delta)))))
            samples = a[indices, None]+np.linspace(0., 1., steps+1)[None, :, None]*delta[:, None]
            x = np.clip(np.rint(samples[:, :, 0]).astype(int), 0, blocked.shape[1]-1)
            y = np.clip(np.rint(samples[:, :, 1]).astype(int), 0, blocked.shape[0]-1)
            clear[indices] = ~np.any(blocked[y, x] > 0, axis=1)
        return clear

    def _follow(self, track, gray, scale, width, height, previous_occlusion=None, current_occlusion=None):
        box = np.asarray(track.obstacle.box, dtype=np.float32)
        bounds = box.reshape(2, 2) * scale
        masks = [mask for mask in (previous_occlusion, current_occlusion) if mask is not None]
        blocked = None
        if masks:
            blocked = masks[0].copy()
            for mask in masks[1:]:
                blocked |= mask
            radius = self.lk["winSize"][0]//2+2
            blocked = cv2.dilate(blocked, np.ones((2*radius+1, 2*radius+1), np.uint8))
        points = track.points
        if points is None:
            a, b = bounds
            # Exclude the bottom strip, where a fence/road often hides a body.
            span = b - a
            lo = np.maximum(0, np.ceil(a + span * [.06, .06])).astype(int)
            hi = np.minimum([gray.shape[1], gray.shape[0]], np.floor(b - span * [.06, .2])).astype(int)
            if np.any(hi - lo < 8):
                return None
            crop = self.previous[lo[1]:hi[1], lo[0]:hi[0]]
            feature_mask = (255-blocked[lo[1]:hi[1], lo[0]:hi[0]] if blocked is not None else None)
            points = cv2.goodFeaturesToTrack(crop, maxCorners=32, qualityLevel=.03, minDistance=4,
                                             blockSize=3, mask=feature_mask)
            if points is None or len(points) < 6:
                return None
            points += lo.astype(np.float32)
        if blocked is not None:
            point_coords = points.reshape(-1, 2)
            good = self._clear_paths(point_coords, point_coords, blocked)
            points = points[good]
            if len(points) < 6:
                return None
        options = {**self.lk, "maxLevel": 1} if blocked is not None else self.lk
        forward, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None, **options)
        if forward is None:
            return None
        backward, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, forward, None, **options)
        if backward is None:
            return None
        a, b = points.reshape(-1, 2), forward.reshape(-1, 2)
        ok = (status.ravel() != 0) & (back_status.ravel() != 0)
        ok &= np.isfinite(b).all(1) & (np.linalg.norm(backward.reshape(-1, 2) - a, axis=1) < 1.)
        if blocked is not None:
            ok &= self._clear_paths(a, b, blocked)
        if ok.sum() < 6 or ok.mean() < .5:
            return None
        delta = b - a
        movement = np.median(delta[ok], axis=0)
        ok &= np.linalg.norm(delta - movement, axis=1) < 2.5
        if ok.sum() < 6 or ok.mean() < .5:
            return None
        # A tiny shared patch is insufficient evidence for the whole object.
        span = bounds[1] - bounds[0]
        if np.any(np.ptp(a[ok], axis=0) < np.maximum(3., span * .12)):
            return None
        movement = np.median(delta[ok], axis=0)
        if np.linalg.norm(movement) > max(24., .6 * float(np.max(span))):
            return None
        moved = box.reshape(2, 2) + movement / scale
        raw_area = float(np.prod(moved[1] - moved[0]))
        moved[:, 0] = np.clip(moved[:, 0], 0, width - 1)
        moved[:, 1] = np.clip(moved[:, 1], 0, height - 1)
        if float(np.prod(moved[1] - moved[0])) < .7 * raw_area:
            return None
        return tuple(float(v) for v in moved.ravel()), b[ok].reshape(-1, 1, 2)
