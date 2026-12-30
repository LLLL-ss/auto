"""Reproject a complete near footprint into independent, wider camera views.

The vertical image span of a flat object grows faster than its width on
approach. A single close view then measures part of its length as height.
Keep the original exposures and independently register the road beside the
object. No stored height, previous decision or synthetic range is reused.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .passing import HazardAssessor, _usable_height_observation, object_size, registered_range
from .pavement_patch import _matches, _predict, _road_flow


@dataclass(frozen=True)
class _View:
    image: np.ndarray
    outline: tuple
    extent: tuple
    stamp: float
    ground: float


def _corners(box):
    x, y, u, v = box
    return np.float64([(x, y), (u, y), (u, v), (x, v)]).reshape(4, 1, 2)


def _bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _profile(now, views, cam, size, pad):
    """Return an empty tuple for insufficient baseline, None for conflicting observations."""
    x, y, r, b = now.outline
    chip = now.image[y-pad:b+pad, x-pad:r+pad]
    if chip.shape[:2] != (b-y+2*pad, r-x+2*pad):
        return None
    widths, heights, rows = [], [], []
    for old, flow in views:
        # A plane viewed on approach stretches in depth by roughly the
        # square of the lateral scale. A translated patch or camera pitch
        # alone supplies no independent view.
        sx, sy = flow[0, 0], flow[1, 1]
        if sx < 1.20 or b-old.outline[3] < 12:
            continue
        if (not 1.2 <= sx <= 1.5 or abs(sy-sx*sx) > .10 or sy-sx < .15
                or max(abs(flow[0, 1]), abs(flow[1, 0])) > .28
                or old.ground-now.ground < .25 or old.outline[3]-old.outline[1] < 8
                or b-y < 1.3*(old.outline[3]-old.outline[1])):
            return None
        outline = _bounds(cv2.perspectiveTransform(_corners(old.outline), flow)[:, 0])
        if not np.max(np.abs(outline-now.outline)) <= 2.:
            return None
        predicted = _predict(old.image, flow, now.outline, pad, (0., 0.))
        if (not _matches(chip, predicted)
                or not cv2.matchTemplate(chip, predicted, cv2.TM_CCOEFF_NORMED)[0, 0] >= .90):
            return None
        # Include ALL corners, both detectors, both exposures and half a
        # sample on each edge. Never crop a taller box to the colour mask.
        back = cv2.perspectiveTransform(_corners(now.extent), np.linalg.inv(flow))
        extent = _bounds(np.vstack((back, _corners(old.extent)))[:, 0]) + [-.5, -.5, .5, .5]
        width, height = object_size(cam, extent, size)
        if not (0. < width < np.inf and 0. < height < np.inf):
            return None
        widths.append(width)
        heights.append(height)
        rows.append(old.outline[3])
    if len(rows) < 2 or max(rows)-min(rows) < 3:
        return ()
    return max(widths), max(heights)


class RoadProfiles:
    """A short sequence of road transforms. At rest keep one fixed moving endpoint."""

    def __init__(self):
        self.moving = {}
        self.stamp = None
        self.geometry = None

    def measure(self, image, obstacles, cam, speed, t, previous_t, bottom):
        prior, self.moving = self.moving, {}
        geometry = (cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.pitch, cam.yaw, cam.height_m)
        if self.stamp != previous_t or geometry != self.geometry:
            prior = {}
        self.stamp, self.geometry = t, geometry
        if (image is None or not cam.calibrated or cam.H is not None or cam.dist is not None
                or not 0. <= speed <= 3. or previous_t is None or not .05 <= t-previous_t <= .35
                or not 0. < bottom <= 1. or image.shape[:2] != (cam.height, cam.width)):
            return {}
        pad = max(4, round(.007*cam.width))
        results = {}
        for ob in obstacles:
            if (not ob.compact_multiview or not registered_range(ob) or not _usable_height_observation(ob)
                    or sum(o.track_id == ob.track_id for o in obstacles) != 1):
                continue
            outline = tuple(map(round, ob.compact_box if ob.compact_box is not None else ob.box))
            extent = HazardAssessor.footprint(ob)
            x, y, r, b = extent
            if (not (pad < x < r < cam.width-pad and pad < y < b < cam.height*bottom-1.)
                    or outline[3]-outline[1] < 8 or any(
                        other is not ob and other.box[0] <= r+pad and other.box[2] >= x-pad
                        and other.box[1] <= b+pad and other.box[3] >= y-pad for other in obstacles)):
                continue
            now = _View(image, outline, extent, t, ob.distance_ground_m)
            history = prior.get(ob.track_id, ())
            views = ()
            if history:
                last = history[-1][0]
                step = _road_flow(image, last.image, outline, last.outline, pad)
                if step is not None:
                    # At rest measure directly from the last moving image
                    # on every call. Never integrate stationary flow.
                    views = tuple((old, step @ transform) for old, transform in history
                                  if last.stamp-old.stamp <= 1.6)
                    profile = _profile(now, views, cam, (cam.width, cam.height), pad)
                    if profile is None:
                        # Do not resurrect an old low profile when a new
                        # footprint fails to register and then disappears.
                        views = ()
                    elif profile:
                        results[id(ob), ob.track_id, ob.classification_source, extent] = profile
            if speed > .03:
                self.moving[ob.track_id] = (*views[-7:], (now, np.eye(3)))
            elif views:
                self.moving[ob.track_id] = history
        return results
