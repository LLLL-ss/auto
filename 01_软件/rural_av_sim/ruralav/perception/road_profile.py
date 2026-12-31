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

from .passing import HazardAssessor, _usable_height_observation, contact_key, object_size, registered_range
from .pavement_patch import (_matches, _overlap, _parts, _paved, _predict, _road_flow,
                             registered_flanks, same_road_component)
from .road_loss import ego_ground_homography
from .occlusion import box_iou


@dataclass(frozen=True)
class _View:
    image: np.ndarray
    outline: tuple
    extent: tuple
    stamp: float
    ground: float


def camera_geometry(cam):
    return (cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy, cam.pitch, cam.yaw, cam.height_m)


def _corners(box):
    x, y, u, v = box
    return np.float64([(x, y), (u, y), (u, v), (x, v)]).reshape(4, 1, 2)


def _bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _project_extent(cam, now, old, flow, size):
    # Include every corner of both exposures and half a pixel on each edge.
    # The foreground mask can never crop a taller detector rectangle.
    back = cv2.perspectiveTransform(_corners(now.extent), np.linalg.inv(flow))
    extent = _bounds(np.vstack((back, _corners(old.extent)))[:, 0]) + [-.5, -.5, .5, .5]
    return object_size(cam, extent, size)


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
        width, height = _project_extent(cam, now, old, flow, size)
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
        geometry = camera_geometry(cam)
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


@dataclass(frozen=True)
class _Contact:
    image: np.ndarray
    outline: tuple
    extent: tuple
    depth: float
    odometer: float
    luminance: bool = False


def _segment(chip):
    """Measure the whole local foreground independently of its hue."""
    gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    on = mask != 0
    if (not on.any() or on.all() or gray[on].mean()-gray[~on].mean() < 60.
            or gray[~on].std() > 16. or _parts(chip)[2]):
        return None
    # Join a one-pixel sampling gap only to test connectivity. Include
    # even isolated edge pixels in the actual measured bounding rectangle.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if cv2.connectedComponents(joined)[0] != 2:
        return None
    return on


def _bright_outline(image, pavement, obstacles, ob, search, pad):
    x, y, r, b = search
    if min(x, y, image.shape[1]-r, image.shape[0]-b) < pad or r <= x or b <= y:
        return None
    mask = _segment(image[y-pad:b+pad, x-pad:r+pad])
    if mask is None:
        return None
    a, v, width, height = cv2.boundingRect(mask.astype(np.uint8))
    if (min(a, v, mask.shape[1]-a-width, mask.shape[0]-v-height) < pad-1
            or not (4 <= height <= 26 and max(10, height) <= width <= 3.5*height)
            or not .35 <= mask.sum()/(width*height) <= .8):
        return None
    left, top = x-pad+a, y-pad+v
    right, bottom = left+width, top+height
    side, margin = max(3*width, 32+pad+1), max(24, 8*pad)
    if _paved(image, pavement, (left-side, top-margin, right+side, bottom+margin), ob, obstacles):
        return left, top, right, bottom
    return None


def _detector_face(image, pavement, obstacles, ob, outlines, pad):
    # Never recover a rejected classification, conflicting colour contour,
    # covered patch or incomplete detection with this second measurement.
    if (ob.cls != 'object' or ob.original_cls not in ('', 'object') or ob.track_id is None
            or ob.detection_source != 'detector' or ob.observation_age_s != 0.
            or ob.wiper_overlap or ob.wiper_contact_occluded or ob.compact_box is not None
            or sum(o.track_id == ob.track_id for o in obstacles) != 1
            or ob.classification_source != 'detector' or not .25 <= ob.score <= 1.
            or not np.isfinite(ob.box).all() or any(box_iou(b, ob.box) > 0. for b in outlines)):
        return None
    x, y, r, b = map(round, ob.box)
    if not (6 <= b-y <= 26 and 14 <= r-x <= 3.5*(b-y)):
        return None
    box = _bright_outline(image, pavement, obstacles, ob, (x, y, r, b), pad)
    if (not box or box_iou(box, ob.box) < .65
            or max(abs(a-b) for a, b in zip(box, ob.box)) > 2.):
        return None
    full = _bounds(np.vstack([_corners(box), _corners(ob.box)])[:, 0])
    return box, tuple(full)


def _asphalt_registration(now, old, warp, pad):
    """Masked ECC on both asphalt flanks. The contact never contributes to the fit."""
    x, y, r, b = now.outline
    side, margin = max(3*(r-x), 32+pad+1), max(24, 8*pad)
    origin = np.eye(3)
    origin[:2, 2] = x-side, y-margin
    patch = now.image[y-margin:b+margin, x-side:r+side]
    here = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    local = np.linalg.inv(origin) @ warp
    aligned = cv2.warpPerspective(old.image, local, here.shape[::-1])
    prior = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    mask = np.full_like(here, 255)
    mask[:, side-pad-2:side+r-x+pad+2] = 0
    try:
        score, affine = cv2.findTransformECC(
            here, prior, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .0001), mask, 3)
    except cv2.error:
        return None
    if not score >= .75 or not np.isfinite(affine).all():
        return None
    residual = cv2.invertAffineTransform(affine)
    if np.max(np.abs(residual[:, :2]-np.eye(2))) > .06:
        return None
    check = cv2.warpAffine(prior, affine, here.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    for cols in (slice(pad, side-pad-2), slice(side+r-x+pad+2, -pad)):
        a, c = (img[pad:-pad, cols] for img in (here, check))
        if (min(a.std(), c.std()) < 3. or min(a.min(), c.min()) == 0
                or not cv2.matchTemplate(a, c, cv2.TM_CCOEFF_NORMED)[0, 0] >= .5):
            return None
    return origin @ np.vstack([residual, [0., 0., 1.]]) @ local


def _luminance_flow(cam, now, old, advance, pad):
    # The observed bearing change is only an initial guess for a turn.
    x, y, r, b = now.outline
    left, _, right, _ = old.outline
    yaw = (np.arctan2(.5*(x+r)-cam.cx, cam.fx)
           - np.arctan2(.5*(left+right)-cam.cx, cam.fx)*old.depth/now.depth)
    if abs(yaw) > .10:
        return None
    warp = ego_ground_homography(cam, 1., advance, yaw)
    if warp is None:
        return None
    expected = _bounds(cv2.perspectiveTransform(_corners(old.outline), warp)[:, 0])
    delta = now.outline-expected
    if not np.max(np.abs(delta)) <= 5.:
        return None
    warp[:2] += np.outer(.5*(delta[:2]+delta[2:]), warp[2])
    flow = _asphalt_registration(now, old, warp, pad)
    if flow is None:
        return None
    outline = _bounds(cv2.perspectiveTransform(_corners(old.outline), flow)[:, 0])
    if not np.max(np.abs(outline-now.outline)) <= 1.8:
        return None
    chip = now.image[y-pad:b+pad, x-pad:r+pad]
    predicted = _predict(old.image, flow, now.outline, pad, (0., 0.))
    a, c = _segment(chip), _segment(predicted)
    if (a is not None and c is not None and _overlap(a, c) >= .8
            and cv2.matchTemplate(chip, predicted, cv2.TM_CCOEFF_NORMED)[0, 0] >= .93):
        return flow
    return None


def _face(image, pavement, obstacles, ob, outlines, pad, *, identity_only=False):
    """One fully visible, isolated component. Never crop a network extent."""
    if (ob.cls != 'object' or ob.original_cls not in ('', 'object') or ob.track_id is None
            or ob.detection_source != 'detector' or ob.observation_age_s != 0.
            or ob.wiper_overlap or ob.wiper_contact_occluded
            or sum(o.track_id == ob.track_id for o in obstacles) != 1
            or not np.isfinite(ob.box).all()):
        return None
    if ob.classification_source == 'contrast' and ob.score == 0.:
        box = tuple(map(round, ob.box))
    elif ob.classification_source == 'detector' and .1 <= ob.score <= 1.:
        matches = [b for b in outlines if box_iou(b, ob.box) > 0.]
        if len(matches) != 1:
            return None
        box, = matches
        if (ob.compact_box is not None and tuple(ob.compact_box) != box
                or box_iou(box, ob.box) < .60 or max(abs(a-b) for a, b in zip(box, ob.box)) > 3.):
            return None
    else:
        return None
    x, y, r, b = box
    width, height = r-x, b-y
    if not (4 <= height <= 26 and 10 <= width <= 3.5*height and width >= height):
        return None
    side, margin = max(3*width, 32+pad+1), max(24, 8*pad)
    if identity_only:
        # Keep both road strips and their search margins around the full
        # face. A passing vehicle can touch the wider LK search rectangle
        # without covering either strip. No height can use this smaller ROI.
        inner = max(32, 2*width) + 2*(pad+1)
        if inner >= side or not any(other is not ob and other.cls == 'car'
                                    and other.detection_source == 'detector' and not other.observation_age_s
                                    and other.box[0] < r+side and other.box[2] > x-side
                                    and other.box[1] < b+margin and other.box[3] > y-margin
                                    for other in obstacles):
            return None
        side = inner
    if not _paved(image, pavement, (x-side, y-margin, r+side, b+margin), ob, obstacles):
        return None
    white, colour, shadow = _parts(image[y-pad:b+pad, x-pad:r+pad])
    if shadow or white.sum() < .22*width*height or colour.sum() < max(4, .05*width*height):
        return None
    n, _, stats, _ = cv2.connectedComponentsWithStats((white | colour).astype(np.uint8))
    if n != 2:
        return None
    u, v, w, h, area = map(int, stats[1])
    bounds = x-pad+u, y-pad+v, x-pad+u+w, y-pad+v+h
    if max(abs(a-b) for a, b in zip(box, bounds)) > 1 or not .35 <= area/(width*height) <= .80:
        return None
    full = _bounds(np.vstack([_corners(k) for k in (box, bounds, ob.box)])[:, 0])
    return box, tuple(full)


def _contact_flow(cam, now, old, pad):
    """Use the contact to initialise LK, and surrounding road texture to measure motion."""
    advance = old.depth-now.depth
    travel = now.odometer-old.odometer
    if not .25 < travel < 2.5 or abs(advance-travel) > .20+.25*travel:
        return None
    if old.luminance != now.luminance:
        return None
    if now.luminance:
        return _luminance_flow(cam, now, old, advance, pad)
    warp = ego_ground_homography(cam, 1., advance, 0.)
    if warp is None:
        return None
    expected = _bounds(cv2.perspectiveTransform(_corners(old.outline), warp)[:, 0])
    if np.max(np.abs(expected-now.outline)) > 5.:
        return None
    aligned = cv2.warpPerspective(old.image, warp, now.image.shape[1::-1])
    residual = _road_flow(now.image, aligned, now.outline, expected, pad, prealigned=True)
    if residual is None:
        # The bonnet may leave too few corners below the footprint. Two
        # shifted pairs of asphalt strips must agree away from the object.
        residual = registered_flanks(now.image, old.image, warp, now.outline, pad)
        if residual is None:
            return None
    if np.max(np.abs(residual[:2, :2]-np.eye(2))) > .06:
        return None
    flow = residual @ warp
    outline = _bounds(cv2.perspectiveTransform(_corners(old.outline), flow)[:, 0])
    if np.max(np.abs(outline-now.outline)) > 1.8:
        return None
    x, y, r, b = now.outline
    chip = now.image[y-pad:b+pad, x-pad:r+pad]
    predicted = _predict(old.image, flow, now.outline, pad, (0., 0.))
    if not _matches(chip, predicted):
        return None
    if cv2.matchTemplate(chip, predicted, cv2.TM_CCOEFF_NORMED)[0, 0] < .90:
        # Sampling a narrow colour boundary at two scales changes raw
        # pixel values. Require both masks plus agreement at a common blur.
        white, colour, _ = _parts(chip)
        a, c, _ = _parts(predicted)
        filtered = [cv2.GaussianBlur(im, (3, 3), .8) for im in (chip, predicted)]
        if (_overlap(white, a) < .65 or _overlap(colour, c) < .60
                or _overlap(white | colour, a | c) < .80
                or not cv2.matchTemplate(*filtered, cv2.TM_CCOEFF_NORMED)[0, 0] >= .93):
            return None
    return flow


def _triangle_extent(cam, now, middle, old, direct, first, second):
    """Require subpixel cycle agreement and enclose every observed corner."""
    composed = second @ first
    if not np.isfinite([first, second, direct, composed]).all():
        return None
    corners = _corners(old.extent)
    error = (cv2.perspectiveTransform(corners, direct)
             - cv2.perspectiveTransform(corners, composed))
    if not np.max(np.abs(error)) <= .75:
        return None
    points = [corners]
    for item, transform in ((now, direct), (now, composed), (middle, first)):
        try:
            inverse = np.linalg.inv(transform)
        except np.linalg.LinAlgError:
            return None
        points.append(cv2.perspectiveTransform(_corners(item.extent), inverse))
    extent = _bounds(np.vstack(points)[:, 0]) + [-.5, -.5, .5, .5]
    return object_size(cam, extent, (cam.width, cam.height))


def _wide_contact(cam, now, old, history, pad):
    """Verify a wider baseline by registering all three pairs independently."""
    middle = [k for k in history if old.odometer+.25 < k.odometer < now.odometer-.25
              and 1.15 <= old.depth/k.depth <= 1.65 and 1.15 <= k.depth/now.depth <= 1.65
              and old.outline[3]+12 <= k.outline[3] <= now.outline[3]-12]
    if not middle:
        return None
    direct = _contact_flow(cam, now, old, pad)
    if direct is None:
        return None
    # Choose the intermediate view by baseline, never by estimated height.
    mid = min(middle, key=lambda k: abs(old.depth/k.depth-k.depth/now.depth))
    first = _contact_flow(cam, mid, old, pad)
    second = _contact_flow(cam, now, mid, pad) if first is not None else None
    if second is None:
        return None
    return _triangle_extent(cam, now, mid, old, direct, first, second)


def _intermediate_contact(cam, now, old, direct, history, pad):
    """Verify a quantised height with a third, spatially separate view.

    A single pixel changes the apparent growth of a six-pixel silhouette
    considerably. Require the full growth on the direct baseline and a
    strictly increasing height and nondecreasing width on both independently registered legs.
    Include the middle frame's full extent in both size estimates.
    """
    x, y, u, v = old.outline
    a, b, c, d = now.outline
    if (old.luminance or now.luminance or not 1.3 <= old.depth/now.depth <= 1.65
            or not d-b >= 1.3*(v-y) or d-v < 24 or c-a <= u-x):
        return None
    middle = [m for m in history if not m.luminance
              and old.odometer+.25 < m.odometer < now.odometer-.25
              and 1.1 <= old.depth/m.depth <= 1.4 and 1.1 <= m.depth/now.depth <= 1.4
              and v+12 <= m.outline[3] <= d-12
              and v-y < m.outline[3]-m.outline[1] < d-b
              and u-x < m.outline[2]-m.outline[0] <= c-a
              and m.extent[2]-m.extent[0] < now.extent[2]-now.extent[0]]
    if not middle:
        return None
    mid = min(middle, key=lambda m: abs(old.depth/m.depth-m.depth/now.depth))
    first = _contact_flow(cam, mid, old, pad)
    second = _contact_flow(cam, now, mid, pad) if first is not None else None
    if second is None:
        return None
    cycle = _triangle_extent(cam, now, mid, old, direct, first, second)
    if cycle is None:
        return None
    return np.maximum(cycle, _project_extent(cam, now, mid, second, (cam.width, cam.height)))


def _contact_size(cam, now, eligible, history, pad):
    # A direct observation within the original scale range is mandatory.
    # An older view can replace the second one only after a closed cycle.
    size = cam.width, cam.height
    observations = []
    wider = [k for k in history if 1.65 < k.depth/now.depth <= 2.
             and k.outline[3]-k.outline[1] >= 6 and k.outline[2]-k.outline[0] >= 14
             and now.outline[3]-now.outline[1] >= 2*(k.outline[3]-k.outline[1])]
    if wider:
        old = min(wider, key=lambda k: k.depth)
        wide = _wide_contact(cam, now, old, history, pad)
        if wide is not None:
            observations.append(wide)
    # Stop searching as soon as two geometrically valid views have been
    # measured. No height threshold participates in view selection.
    anchor = None
    for old in eligible[:6]:
        flow = _contact_flow(cam, now, old, pad)
        if flow is not None:
            observations.append(_project_extent(cam, now, old, flow, size))
            anchor = (old, flow)
        if len(observations) == 2:
            break
    if len(observations) == 1 and anchor is not None and len(eligible) >= 2:
        extra = _intermediate_contact(cam, now, *anchor, history, pad)
        if extra is not None:
            observations.append(extra)
    if len(observations) == 2 and all(min(m) > 0. and np.isfinite(m).all() for m in observations):
        return tuple(map(float, np.max(observations, axis=0)))
    return None


def _spaced_contacts(history, now):
    """Retain the extremes and thin only redundant interior observations."""
    history = tuple(k for k in history if k.depth <= 2.*now.depth) + (now,)
    if len(history) <= 12:
        return history
    i = min(range(1, len(history)-1), key=lambda j: history[j-1].depth-history[j+1].depth)
    return history[:i]+history[i+1:]


class ContactHistory:
    """Keep spatially distinct exposures independent of detector label changes.

    Each result compares the present foreground to two different views.
    Ranging and clearance still vote on each exposure, including at rest.
    Missing or ambiguous observations drop the corresponding history.
    """

    def __init__(self):
        self.tracks = {}
        self.stopped = {}
        self.recheck = {}
        self.late = False
        self.geometry = self.stamp = None
        self.travel = self.speed = 0.

    def unassigned_views(self, cam, ob, views, step):
        """Before publication, retain only isolated pavement observations, never votes."""
        current = self.tracks.get(ob.track_id, ())
        if len(current) != 1 or not current[0].luminance:
            return
        last, = current
        pad = max(4, round(.007*cam.width))
        earlier = []
        for view in reversed(views):
            if view.geometry != self.geometry or not .04 <= step <= 1.05:
                break
            x, y, r, b = last.outline
            search = x-(r-x)//2, y-2*(b-y), r+(r-x)//2, b
            box = _bright_outline(view.image, view.paved, view.occupied, None, search, pad)
            if box is None or not (3 <= b-box[3] <= 2*(b-y) and box[2]-box[0] <= r-x
                                   and box[3]-box[1] <= b-y and box[0] < r and box[2] > x):
                break
            depth = float(cam.image_to_ground([.5*(box[0]+box[2])], [box[3]])[0][0])
            if not last.depth < depth <= 6. or abs(depth-last.depth-step) > .2+.25*step:
                break
            last = _Contact(view.image, box, box, depth, last.odometer-step, True)
            earlier.append(last)
            step = view.step
        if len(earlier) >= 2:
            self.tracks[ob.track_id] = (*reversed(earlier), *current)

    def add_approach(self, cam, ob, views, pair, step):
        """Keep up to two raw proposals for fresh registration to a later observation."""
        saved = self.tracks.get(ob.track_id, ())
        if len(saved) != 1 or len(views) != 2 or saved[0].outline != tuple(ob.box):
            return
        current = saved[0]
        pad = max(4, round(.007*cam.width))
        earlier = []
        for view, prior in zip(reversed(views), reversed(pair)):
            if view.geometry != self.geometry:
                return
            face = _face(view.image, view.paved, [*view.occupied, prior], prior, (), pad)
            if face is None:
                return
            box, extent = face
            depth, _ = cam.image_to_ground([.5*(box[0]+box[2])], [box[3]])
            if (not current.depth < depth[0] <= 6. or current.outline[3]-box[3] < 3
                    or not .04 <= step <= 1.05):
                return
            current = _Contact(view.image, box, extent, float(depth[0]), current.odometer-step)
            earlier.append(current)
            step = view.step
        self.tracks[ob.track_id] = (*reversed(earlier), *saved)

    def observe(self, image, pavement, obstacles, cam, t, motion, speed, outlines):
        prior, self.tracks = self.tracks, {}
        geometry = camera_geometry(cam)
        dt = t-self.stamp if self.stamp is not None else 0.
        fixed, self.stopped = self.stopped, {}
        recheck, self.recheck = self.recheck, {}
        timely = (.05 <= dt <= .35 and motion.valid and abs(motion.observation_dt_s-dt) <= .01
                  and abs(motion.yaw_rate_deg_s) < 6.)
        # A short interval or one expired motion estimate can only preserve
        # a stationary image reference. Never advance a vote or integrate
        # stationary flow. Re-register the original moving views next time.
        checking = (0. <= speed <= .03 and 0. <= self.speed <= .03 and not self.late
                    and (0. < dt < .05 or (.35 < dt <= .40 and not motion.valid)))
        if self.geometry != geometry or not (timely or checking):
            prior = {}
        self.late = dt > .35
        self.geometry, self.stamp = geometry, t
        self.travel = self.travel+.5*(self.speed+speed)*dt if prior and 0. <= speed <= 3. else 0.
        self.speed = speed
        if (pavement is None or not 0. <= speed <= 3. or cam.H is not None or cam.dist is not None
                or image.shape[:2] != (cam.height, cam.width)):
            return
        pad = max(4, round(.007*cam.width))
        for ob in obstacles:
            history = prior.get(ob.track_id, ())
            pending = recheck.get(ob.track_id)
            face = _face(image, pavement, obstacles, ob, outlines, pad)
            luminance = face is None
            if luminance:
                face = _detector_face(image, pavement, obstacles, ob, outlines, pad)
            if face is None:
                # Keep only the original views through one interrupted
                # registration. A second interruption, loss of the face,
                # or any change in identity discards the history.
                if timely and pending is None and len(history) >= 2:
                    visible = _face(image, pavement, obstacles, ob, outlines, pad, identity_only=True)
                    last = fixed.get(ob.track_id, history[-1])
                    if visible and same_road_component(image, last.image, visible[0], last.outline):
                        self.recheck[ob.track_id] = image, visible[0]
                        self.tracks[ob.track_id] = history
                continue
            box, extent = face
            if pending is not None and (not timely or not same_road_component(image, pending[0], box, pending[1])):
                history = ()
            x, y, r, b = box
            depth, _ = cam.image_to_ground([(x+r)*.5], [b])
            if not 1.5 <= depth[0] <= 6.:
                continue
            now = _Contact(image, box, extent, float(depth[0]), self.travel, luminance)
            if history and history[-1].luminance != luminance:
                history = ()
            if not timely:
                anchor = fixed.get(ob.track_id)
                if (history and checking and anchor is not None
                        and max(abs(a-b) for a, b in zip(now.extent, anchor.extent)) <= 1.
                        and same_road_component(image, anchor.image, box, anchor.outline)):
                    self.stopped[ob.track_id] = anchor
                    self.tracks[ob.track_id] = history
                elif speed > .03:
                    self.tracks[ob.track_id] = (now,)
                continue
            if history:
                prev = history[-1].outline
                if abs(x+r-prev[0]-prev[2]) > r-x or not -3 <= b-prev[3] <= 3*(b-y):
                    history = ()
            eligible = [old for old in history if 1.15 <= old.depth/now.depth <= 1.65
                        and b-old.outline[3] >= 12 and b-y >= 1.3*(old.outline[3]-old.outline[1])
                        and old.outline[2]-old.outline[0] < r-x and now.odometer-old.odometer > .25]
            if b-y >= 6 and r-x >= 14 and len(eligible) >= 2:
                # Prefer the widest observed baselines before measuring any
                # heights. Close views conflate more of the object's length
                # with its height. Keep both independent upper bounds.
                eligible.sort(key=lambda old: -old.depth)
                measurement = _contact_size(cam, now, eligible, history, pad)
                if measurement is not None:
                    ob.road_profile_m = measurement
                    ob.compact_ground_match = ob.compact_multiview = True
                    if ob.classification_source == 'detector':
                        ob.compact_box = box
                    ob.road_profile_key = contact_key(ob)
                    if speed <= .03:
                        # A first zero-speed reading can precede the end of
                        # brake pitch. Only a fresh measurement against both
                        # moving views can replace the stationary reference.
                        # Never refresh it from an identity-only comparison.
                        self.stopped[ob.track_id] = now
            if speed > .03 and (not history or (b-history[-1].outline[3] >= 3
                                                and self.travel-history[-1].odometer >= .04)):
                # Keep distant anchors during a long deceleration. Counting
                # frames alone favours nearly identical last-metre views.
                history = _spaced_contacts(history, now)
            if history:
                self.tracks[ob.track_id] = history
