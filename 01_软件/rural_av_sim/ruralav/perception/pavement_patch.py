"""Camera evidence for keeping a small bright footprint in the pavement mask.

These checks never remove detections or establish obstacle clearance. Ranging,
full-box size assessment and the final stop decision stay independent.
"""
from __future__ import annotations

import cv2
import numpy as np

from .occlusion import box_iou
from .passing import object_size


def _observed(ob):
    measured = ((ob.classification_source == 'detector' and 0. < ob.score < .85)
                or (ob.classification_source == 'contrast' and ob.track_id is not None and ob.score == 0.))
    return (measured and ob.cls == 'object' and ob.original_cls in ('', 'object')
            and ob.detection_source == 'detector' and ob.observation_age_s == 0.
            and not ob.wiper_overlap and not ob.wiper_contact_occluded and np.isfinite(ob.box).all())


def _paved(image, pavement, box, ob, obstacles):
    x, y, r, b = box
    height, width = image.shape[:2]
    if min(x, y) < 0 or r > width or b > height:
        return False
    if any(other is not ob and other.box[0] < r and other.box[2] > x
           and other.box[1] < b and other.box[3] > y for other in obstacles):
        return False
    ph, pw = pavement.shape
    roi = pavement[y*ph//height:b*ph//height+1, x*pw//width:r*pw//width+1]
    return roi.size and np.all(roi >= .95)


def _parts(chip):
    low, high = chip.min(axis=2), chip.max(axis=2)
    white = (low >= 170) & (high-low <= 45)
    colour = (high >= 140) & (high-low > 45)
    # A dark colour channel alone is not a shadow on a bright printed face.
    # Keep the dark-edge veto for low luminance and low-value pixels.
    dark = (low < 65) & (~colour | (cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY) < 65))
    shadow = cv2.boxFilter(dark.astype(np.uint8), -1, (3, 3), normalize=False).max() >= 4
    return white, colour, shadow


def _overlap(a, b):
    return np.count_nonzero(a & b)/max(1, np.count_nonzero(a | b))


def complete_contact_width(image, box):
    """Include an attached lateral fringe before tracking, ranging or voting.

    Both masks must measure one compact contact with identical vertical
    extent. A missing row, shadow or disconnected fleck cannot enlarge
    an unresolved contact into a usable measurement.
    """
    x, y, r, b = box
    w, h = r-x, b-y
    pad = max(4, round(.007*image.shape[1]))
    if not (8 <= h <= 24 and max(14, 1.5*h) <= w < 3*h
            and min(x, y, image.shape[1]-r, image.shape[0]-b) >= pad):
        return box
    white, colour, shadow = _parts(image[y-pad:b+pad, x-pad:r+pad])
    if shadow or white.sum() < .22*w*h or colour.sum() < .05*w*h:
        return box
    n, _, stats, _ = cv2.connectedComponentsWithStats((white | colour).astype(np.uint8))
    if n != 2:
        return box
    left, top, width, height, area = map(int, stats[1])
    if (top != pad or height != h or left not in (pad-1, pad)
            or width != w+1 or not .35 <= area/(width*h) <= .8):
        return box
    return x+left-pad, y, x+left-pad+width, b


def _matches(chip, predicted, *, stopped=False):
    white, colour, shadow = _parts(chip)
    old_white, old_colour, old_shadow = _parts(predicted)
    if shadow or old_shadow:
        return False
    if _overlap(white, old_white) < (.8 if stopped else .6):
        return False
    if colour.any() or old_colour.any():
        if (_overlap(colour, old_colour) < (.8 if stopped else .55)
                or _overlap(white | colour, old_white | old_colour) < (.9 if stopped else .75)):
            return False
    score = cv2.matchTemplate(predicted, chip, cv2.TM_CCOEFF_NORMED)[0, 0]
    return score >= (.95 if stopped else .85)


def _strips(box, pad):
    x, y, r, b = box
    width, height = max(32, 2*(r-x)), max(18, 2*(b-y))
    top = y+(b-y-height)//2
    margin = pad+1
    return [(left, top, left+width, top+height) for left in (x-width-margin, r+margin)]


def _register(image, previous, warp, strips, pad, *, stopped=False):
    """Estimate residual camera motion only from the two adjacent road strips."""
    if (previous is None or previous.shape != image.shape or np.shape(warp) != (3, 3)
            or not np.isfinite(warp).all()):
        return None
    mx, my = pad+1, 2*(pad+1)
    offsets = []
    for x, y, r, b in strips:
        if min(x, y) < 0 or r > image.shape[1] or b > image.shape[0]:
            return None
        template = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2GRAY)
        if template.std() < 5.:
            return None
        local = np.array([[1., 0., mx-x], [0., 1., my-y], [0., 0., 1.]]) @ warp
        search = cv2.warpPerspective(previous, local, (r-x+2*mx, b-y+2*my))
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        if not gray.min():
            return None
        scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        dx, dy = mx-u, my-v
        scores[max(0, v-2):v+3, max(0, u-2):u+3] = -1.
        if (peak < (.7 if stopped else .28) or peak-scores.max() < .1
                or abs(dx) >= mx or abs(dy) >= my):
            return None
        offsets.append((dx, dy))
    (lx, ly), (rx, ry) = offsets
    if abs(ly-ry) > 1 or abs(lx-rx) > pad:
        return None
    if stopped and (lx != rx or ly != ry or max(abs(lx), abs(ly)) > pad//2):
        return None
    return (lx+rx)/2, (ly+ry)/2


def _predict(previous, transform, box, pad, offset):
    x, y, r, b = box
    dx, dy = offset
    local = np.array([[1., 0., dx+pad-x], [0., 1., dy+pad-y], [0., 0., 1.]]) @ transform
    return cv2.warpPerspective(previous, local, (r-x+2*pad, b-y+2*pad))


def _road_flow(image, previous, box, anchor, pad, *, prealigned=False):
    """Fit local road motion from independent texture on both sides of a contact.

    Brake pitch and asynchronous speed samples can invalidate the translational
    correction to the ground warp. Never optimise a warp on the object itself.
    """
    x, y, r, b = box
    side, margin = max(3*(r-x), 32+pad+1), max(24, 8*pad)
    # After an explicit plane warp residual flow is local. Keep unrelated
    # structure below the road out of the coarse pyramid levels.
    bottom = b + (min(margin, 5*pad) if prealigned else margin)
    left, top, right = x-side, y-margin, r+side
    if min(left, top) < 0 or right > image.shape[1] or bottom > image.shape[0]:
        return None
    here, prior = [cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
                   for frame in (image, previous)]
    for sx, sy, sr, sb in _strips(box, pad):
        # A single edge beside a blank patch can inflate whole-strip
        # variance. Require texture away from that edge on both halves.
        strip = here[sy-top:sb-top, sx-left:sr-left]
        if strip.std() < 5. or any(part.std() < 3. for part in np.hsplit(strip, 2)):
            return None
    radius = 7
    mask = np.full_like(here, 255)
    mask[:, x-left-radius:r-left+radius] = 0
    points = cv2.goodFeaturesToTrack(here, 120, .01, 4, mask=mask, blockSize=5)
    if points is None or len(points) < 16:
        return None
    opts = dict(winSize=(13, 13), maxLevel=1 if prealigned else 3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03))
    old, ok, error = cv2.calcOpticalFlowPyrLK(here, prior, points, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(prior, here, old, None, **opts)
    stable = ((ok & valid).ravel().astype(bool) & (error.ravel() < 10.)
              & (np.linalg.norm(back-points, axis=2).ravel() < .75))
    dst = points[stable, 0] + np.float32([left, top])
    src = old[stable, 0] + np.float32([left, top])
    a, _, u, _ = anchor
    outside = (((src[:, 0] < a-radius) & (dst[:, 0] < x))
               | ((src[:, 0] > u+radius) & (dst[:, 0] > r)))
    src, dst = src[outside], dst[outside]
    if len(src) < 16:
        return None
    affine, inliers = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=1., confidence=.995)
    if affine is None or not np.isfinite(affine).all():
        return None
    keep = inliers.ravel() != 0
    support = dst[keep]
    if (len(support) < max(16, .65*len(src))
            or min(np.count_nonzero(test) for test in
                   (support[:, 0] < x, support[:, 0] > r, support[:, 1] < y, support[:, 1] > b)) < 4):
        return None
    residual = cv2.transform(src[keep, None], affine)[:, 0] - support
    if (np.median(np.linalg.norm(residual, axis=1)) > .5
            or not (.97 <= affine[0, 0] <= 1.25 and .96 <= affine[1, 1] <= 1.5)
            or max(abs(affine[0, 1]), abs(affine[1, 0])) > .12):
        return None
    return np.vstack((affine, [0., 0., 1.]))


def _projected_face(image, previous, box, prior, pad, flow, *, expected=None):
    """Check independent pavement flow against the *observed* full colour masks.

    A pixel of sampling error can dominate the rectangle IoU on a four-row
    face. For association only, also test the actual foreground pixels.
    Ranging still uses compact_ground_match and its full-size requirements.
    """
    if flow is None:
        return False
    x, y, r, b = box
    projected = cv2.perspectiveTransform(np.float64(prior).reshape(2, 1, 2), flow).ravel()
    error = np.max(np.abs(projected-box))
    if not np.isfinite(error):
        return False
    advancing = expected is not None
    if advancing:
        if np.max(np.abs(projected-expected.ravel())) > 3. or projected[3]-prior[3] < 4.:
            return False
    elif error > 1.5:
        return False
    overlap = box_iou(projected, box)
    short = (b-y < 6 or prior[3]-prior[1] < 6)
    quantized = overlap < (.75 if advancing else .70)
    if quantized and not (short and error <= 1.25 and overlap >= .60):
        return False
    chip = image[y-pad:b+pad, x-pad:r+pad]
    predicted = _predict(previous, flow, box, pad, (0., 0.))
    if cv2.matchTemplate(predicted, chip, cv2.TM_CCOEFF_NORMED)[0, 0] < (.9 if advancing or quantized else .89):
        return False
    if advancing and not quantized:
        return _matches(chip, predicted)
    white, colour, shadow = _parts(chip)
    old_white, old_colour, old_shadow = _parts(predicted)
    if shadow or old_shadow:
        return False
    return (_overlap(white, old_white) >= (.70 if quantized else .55)
            and _overlap(colour, old_colour) >= (.55 if quantized else .5)
            and _overlap(white | colour, old_white | old_colour) >= (.8 if quantized else .7))


def registered_flanks(image, previous, warp, box, pad):
    """Fit local residual motion using two pairs of textured road strips."""
    y = box[1]
    strips = [(a, y-(d-t)//2, u, y+(d-t)//2) for a, t, u, d in _strips(box, pad)]
    above = [(a, t-3*pad, u, d-3*pad) for a, t, u, d in strips]
    offsets = [_register(image, previous, warp, pair, pad) for pair in (strips, above)]
    if None in offsets or np.max(np.ptp(offsets, axis=0)) > 1.:
        return None
    residual = np.eye(3)
    residual[:2, 2] = np.mean(offsets, axis=0)
    return residual


def edge_component(image, previous, box, prior):
    """Near the bonnet, match a published face on observed road above its foot."""
    if previous is None or previous.shape != image.shape:
        return False
    x, y, r, b = box
    a, t, u, v = prior
    w, h = u-a, v-t
    pad = max(4, round(.007*image.shape[1]))
    if min(x, y, a, t, image.shape[1]-max(u, r), image.shape[0]-max(v, b)) < pad:
        return False
    if not (w >= 14 and 6 <= h <= 26 and w-1 <= r-x <= 1.25*w+1
            and h-1 <= b-y <= 1.5*h+1 and -1 <= b-v <= h and abs(x+r-a-u) <= w):
        return False
    # Lateral magnification estimates the relative depth. A planar patch
    # grows at its square in the direction of travel. Measure the residual
    # on the flanks alone before testing the complete two-colour face.
    sx = (r-x)/w
    sy = sx*sx
    warp = np.float64([[sx, 0., (x+r-sx*(a+u))/2],
                       [0., sy, (y+b-sy*(t+v))/2], [0., 0., 1.]])
    residual = registered_flanks(image, previous, warp, box, pad)
    if residual is None:
        return False
    flow = residual @ warp
    return _projected_face(image, previous, box, prior, pad, flow)


def _refine_short_footprint(image, previous, box, prior, pad, flow):
    """Refine registration from the road alone when growth rounds to the same row count.

    The first warp predicts the road before looking at the contact. Fit
    the residual on independent road texture, without searching the face
    for a better match. Neither fit measures obstacle height or clearance.
    """
    x, y, r, b = box
    a, t, u, v = prior
    if (flow is None or not (4 <= v-t == b-y <= 5 and 10 <= u-a < r-x
                            and pad < b-v <= 2*(v-t) and 1.02 < flow[0, 0] <= 1.25
                            and flow[0, 0]+.04 < flow[1, 1] <= 1.5)):
        return None
    corners = np.float64([[a, t], [u, t], [a, v], [u, v]]).reshape(-1, 1, 2)
    predicted = cv2.perspectiveTransform(corners, flow)
    anchor = predicted[[0, 3]].ravel()
    if not np.max(np.abs(anchor-box)) <= 1.5:
        return None
    aligned = cv2.warpPerspective(previous, flow, image.shape[1::-1])
    residual = _road_flow(image, aligned, box, anchor, pad, prealigned=True)
    if residual is None or not np.max(np.abs(residual[:2, :2]-np.eye(2))) < .03:
        return None
    corrected = residual @ flow
    if (not 1.02 < corrected[0, 0] <= 1.25 or not corrected[0, 0]+.04 < corrected[1, 1] <= 1.5
            or max(abs(corrected[0, 1]), abs(corrected[1, 0])) > .12
            or not np.max(np.abs(cv2.perspectiveTransform(corners, corrected)-predicted)) <= .5):
        return None
    return corrected


def same_road_component(image, previous, box, prior):
    """Associate a published footprint, never a height or pavement vote.

    Quantisation can freeze either dimension or change it by one pixel.
    Predict the entire outline from independent road correspondences, then
    compare its current pixels including both colours. Never search on the
    object or use the prediction in place of the measured contour.
    """
    if previous is None or previous.shape != image.shape:
        return False
    x, y, r, b = box
    a, t, u, v = prior
    w, h = u-a, v-t
    if not (w >= 10 and 4 <= h <= 24 and w-1 <= r-x <= 1.25*w+1
            and h-1 <= b-y <= 1.5*h+1 and b-v >= -2):
        return False
    pad = max(4, round(.007*image.shape[1]))
    # A fixed number of object heights is a poor motion bound on a flat
    # face. Outside the usual search window require a measured plane fit.
    if b-v > 3*h or abs(x+r-a-u) > w:
        return _expanding_component(image, previous, box, prior, pad)
    if b-v <= 2*h:
        flow = _road_flow(image, previous, box, prior, pad)
        refined = _refine_short_footprint(image, previous, box, prior, pad, flow)
        if refined is not None:
            flow = refined
        if _projected_face(image, previous, box, prior, pad, flow):
            return True
    if b-v <= pad or r-x <= w or b-y <= h:
        return False
    # Initialise isotropic zoom using the wider (less quantised) axis.
    # If that produces no road fit, combine the two independent scale
    # estimates on a plane. A valid fit with a disagreeing face is final.
    lateral = (r-x)/w
    for scale in (lateral, .5*(lateral + np.sqrt((b-y)/h))):
        shift = np.float64([[scale, 0, (x+r-scale*(a+u))/2],
                            [0, scale, (y+b-scale*(t+v))/2], [0, 0, 1]])
        aligned = cv2.warpPerspective(previous, shift, image.shape[1::-1])
        origin = cv2.perspectiveTransform(np.float64(prior).reshape(2, 1, 2), shift).ravel()
        fitted = _road_flow(image, aligned, box, origin, pad)
        if fitted is not None:
            return (1.02 < fitted[0, 0]*scale <= 1.25 and fitted[0, 0]+.04 < fitted[1, 1] <= 1.5/scale
                    and _projected_face(image, previous, box, prior, pad, fitted @ shift))
    return _expanding_component(image, previous, box, prior, pad)


def _expanding_component(image, previous, box, prior, pad):
    # Forward travel expands a road patch more along the viewing direction
    # than across it. A similarity warp can leave too much residual flow
    # for LK on short, rapidly approaching contacts. The image midline is
    # only an initialisation for registration, never a metric horizon.
    x, y, r, b = box
    a, t, u, v = prior
    w, h = u-a, v-t
    mid = image.shape[0] / 2.
    if (v <= mid + pad or b-v <= pad or r-x <= w or b-y <= h
            or abs(x+r-a-u) > r-x or b-v > 3*(b-y)):
        return False
    zoom = (b-mid)/(v-mid)
    if not (1.02 < zoom <= 1.25 and abs(w*zoom-(r-x)) <= 1.
            and abs(h*zoom**2-(b-y)) <= 1.5):
        return False
    seed = np.float64([[zoom, 0., (x+r-zoom*(a+u))/2],
                       [0., zoom**2, (y+b-zoom**2*(t+v))/2], [0., 0., 1.]])
    aligned = cv2.warpPerspective(previous, seed, image.shape[1::-1])
    origin = cv2.perspectiveTransform(np.float64(prior).reshape(2, 1, 2), seed).ravel()
    residual = _road_flow(image, aligned, box, origin, pad, prealigned=True)
    if residual is None:
        return False
    flow = residual @ seed
    return (1.02 < flow[0, 0] <= 1.25 and flow[0, 0]+.04 < flow[1, 1] <= 1.5
            and _projected_face(image, previous, box, prior, pad, flow))


def growth_observation(image, pavement, ob, obstacles):
    """A complete small face and its observed surround, for motion tracking only."""
    if (pavement is None or ob.classification_source != 'contrast' or not _observed(ob)):
        return None
    x, y, u, v = box = tuple(map(round, ob.box))
    w, h = u-x, v-y
    # Only short, non-ranging observations can have a one-row fringe.
    # Current ranging always needs its own strict measurement.
    fringe = int(h < 6)
    if not (4 <= h <= 12 and max(10, 1.5*h) <= w <= 3*(h+fringe)):
        return None
    pad = max(4, round(.007*image.shape[1]))
    side, margin = max(3*w, 32+pad+1), max(24, 8*pad)
    if not _paved(image, pavement, (x-side, y-margin, u+side, v+margin), ob, obstacles):
        return None
    chip = image[y-pad:v+pad, x-pad:u+pad]
    white, colour, shadow = _parts(chip)
    if shadow or white.sum() < .22*w*h or colour.sum() < max(4, .05*w*h):
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats((white | colour).astype(np.uint8))
    if len(stats) != 2:
        return None
    a, b, width, height, area = stats[1]
    if (not pad <= a <= pad+1 or not pad-fringe <= b <= pad+1
            or not pad+w-1 <= a+width <= pad+w or not pad+h-1 <= b+height <= pad+h+fringe
            or not .35 <= area/(w*h) <= .8):
        return None
    return box


def advancing_outline(image, previous, box, prior, transform):
    """Verify a distinct camera baseline with expansion and measured road parallax."""
    x, y, u, v = box
    a, t, r, b = prior
    if (u-x < r-a or v-y < b-t or v-b < 4
            or np.shape(transform) != (3, 3) or not np.isfinite(transform).all()):
        return False
    pad = max(4, round(.007*image.shape[1]))
    corners = np.float64(prior).reshape(2, 1, 2)
    expected = cv2.perspectiveTransform(corners, transform).reshape(2, 2)
    if expected[1, 1]-b < 4. or not np.isfinite(expected).all():
        return False
    # A short interval can leave the width unchanged. Resolve the
    # displacement on independent pavement and check net growth in the
    # caller. A stationary or duplicated exposure has no such baseline.
    flow = _road_flow(image, previous, box, prior, pad)
    if _projected_face(image, previous, box, prior, pad, flow, expected=expected):
        return True
    # A large displacement can exceed the optical flow search window.
    # Use odometry only to initialise the independent road registration.
    aligned = cv2.warpPerspective(previous, transform, image.shape[1::-1])
    residual = _road_flow(image, aligned, box, expected.ravel(), pad)
    return residual is not None and _projected_face(
        image, previous, box, prior, pad, residual @ transform, expected=expected)


def _printed_patch(image, pavement, ob, obstacles, camera, low_height_m, box, pad, chip, mask, references):
    """Require a single complete low face on two independently observed baselines."""
    x, y, r, b = box
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n != 2:
        return False
    u, v, w, h, area = map(int, stats[1])
    if (min(u, v, chip.shape[1]-u-w, chip.shape[0]-v-h) < 1
            or not .3 <= area/((r-x)*(b-y)) <= .8):
        return False
    left, top = x-pad+u, y-pad+v
    # Actual extreme pixel centres of the component. This extra check can
    # only veto pavement support. Clearance still uses the whole detector box.
    _, height = object_size(camera, (left, top, left+w-1, top+h-1), image.shape[1::-1])
    if not np.isfinite(low_height_m) or not 0. < height <= low_height_m:
        return False
    strips = _strips(box, pad)
    if not all(_paved(image, pavement, rect, ob, obstacles) for rect in strips):
        return False
    centre = np.float64([[(x+r)/2, (y+b)/2]])
    last_expected = last_observed = 0.
    for previous, transform in references:
        offset = _register(image, previous, transform, strips, pad)
        if offset is None:
            return False
        try:
            inverse = np.linalg.inv(transform)
        except np.linalg.LinAlgError:
            return False
        # The measured forward projection and the road-corrected motion must
        # both increase. Reusing one frame or shifting a static scene fails.
        points = np.stack([centre, centre-offset])
        source = cv2.perspectiveTransform(points, inverse)
        expected, observed = centre[0, 1]-source[:, 0, 1]
        if not (expected > last_expected+2 and observed > last_observed+2
                and expected*.5 < observed < expected*1.5):
            return False
        last_expected, last_observed = expected, observed
        prior_white, prior_colour, _ = _parts(previous[y-pad:b+pad, x-pad:r+pad])
        if np.count_nonzero((prior_white | prior_colour) & mask) >= .1*mask.sum():
            return False
        if not _matches(chip, _predict(previous, transform, box, pad, offset)):
            return False
    return True


def full_colour_width(image, ob):
    """Cover the complete connected face when the two segmentations differ at a column.

    This is a second measurement of a known contour, never a new proposal.
    Do not adjust either vertical edge, fill a gap between blobs or invent a
    missing row. The caller still needs a fresh independent road fit.
    """
    if ob.classification_source != 'contrast' or not _observed(ob):
        return ob.box
    x, y, r, b = box = tuple(map(round, ob.box))
    pad = max(4, round(.007*image.shape[1]))
    if (box != tuple(ob.box) or not 6 <= b-y <= 24 or not 14 <= r-x <= 3*(b-y)
            or min(x, y, image.shape[1]-r, image.shape[0]-b) < pad):
        return ob.box
    white, colour, shadow = _parts(image[y-pad:b+pad, x-pad:r+pad])
    if shadow or not white.any() or not colour.any():
        return ob.box
    n, _, stats, _ = cv2.connectedComponentsWithStats((white | colour).astype(np.uint8))
    if n != 2:
        return ob.box
    left, top, width, height, _ = map(int, stats[1])
    right = left+width
    if (top < pad or top+height > pad+b-y or abs(left-pad) > 1
            or abs(right-pad-(r-x)) > 1):
        return ob.box
    return min(x, x+left-pad), y, max(r, x+right-pad), b


def compact_ground_match(image, previous, pavement, ob, obstacles, transform, *, anchor_box=None,
                         reference_only=False, multiple_views=False, require_advance=False, detector_box=None,
                         require_flow=False):
    """Validate a *measured* outline against motion of two separate road strips.

    The component has no neural confidence. This only qualifies its foot for
    independent ranging. The road mask, detector score and box stay unchanged.
    """
    if (ob.classification_source != 'contrast' or not _observed(ob) or pavement is None
            or previous is None or previous.shape != image.shape or transform is None):
        return False
    box = tuple(map(round, ob.box))
    x, y, u, v = box
    w, h = u-x, v-y
    # A single short outline can only anchor future observations. Ranging
    # below eight rows needs two independently registered advances.
    resolved = multiple_views and anchor_box is not None and 6 <= h < 8
    continuing = multiple_views and anchor_box is not None and reference_only and 4 <= h <= 7
    if not ((8 <= h <= 24 or (reference_only and h == 7) or resolved or continuing)
            and max(10 if continuing else 14, 1.5*h) <= w <= 3*h):
        return False
    pad = max(4, round(.007*image.shape[1]))
    strips = _strips(box, pad)
    if not all(_paved(image, pavement, rect, ob, obstacles)
               for rect in [(x-pad, y-pad, u+pad, v+pad), *strips]):
        return False
    chip = image[y-pad:v+pad, x-pad:u+pad]
    white, colour, shadow = _parts(chip)
    if shadow or white.sum() < .22*w*h or colour.sum() < .05*w*h:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats((white | colour).astype(np.uint8))
    if len(stats) != 2:
        return False
    a, b, width, height, area = stats[1]
    # Thresholds for extracting a contrast outline and separating paint
    # colours can disagree by a pixel. Only retain an existing reference
    # in that case. Never use the smaller contour as a height measurement.
    fringe = int(reference_only and anchor_box is not None)
    # A different colour threshold can add a column. Only a current,
    # independently measured neural footprint already covering that
    # column can support it. Both vertical limits stay unchanged.
    horizontal = fringe
    if (anchor_box is not None and detector_box is not None and multiple_views
            and detector_box[0] <= x+a-pad and x+a-pad+width <= detector_box[2]):
        horizontal = 1
    if (not pad-horizontal <= a <= pad+1 or not pad-fringe <= b <= pad+1
            or not pad+w-1 <= a+width <= pad+w+horizontal
            or not pad+h-1 <= b+height <= pad+h+fringe
            or not .35 <= area/(w*h) <= .8):
        return False
    # Integer strip shifts cannot resolve one row of pitch on a six-row
    # contact. The multi-view route requires a fresh subpixel fit instead.
    if anchor_box is None:
        if require_advance or multiple_views or require_flow:
            return False
        offset = _register(image, previous, transform, strips, pad)
        return (offset is not None and max(map(abs, offset)) <= 2.
                and _matches(chip, _predict(previous, transform, box, pad, offset)))
    # Brake pitch can move both road strips vertically together. Match
    # the SAME moving exposure on every stationary frame, with no search
    # over the object itself. No unbounded horizontal or vertical drift.
    corners = np.float64(anchor_box).reshape(2, 1, 2)
    if np.shape(transform) != (3, 3) or not np.isfinite(transform).all():
        return False
    expected = cv2.perspectiveTransform(corners, transform).reshape(2, 2)
    # Both the moving reference and a pre-publication pair need the
    # wider support region above and below the measured box.
    side, margin = max(3*w, 32+pad+1), max(24, 8*pad)
    if not _paved(image, pavement, (x-side, y-margin, u+side, v+margin), ob, obstacles):
        return False
    flow = _road_flow(image, previous, box, anchor_box, pad)
    if flow is None and abs(transform[2, 2]) > 1e-8 and np.max(np.abs(expected-corners[:, 0])) > 2*pad:
        # For a longer baseline the raw displacement can exceed the
        # flow window. Pre-align half the predicted travel, then let
        # the *same* two road strips measure the residual on both axes.
        halfway = .5*(np.eye(3)+transform/transform[2, 2])
        prior = cv2.warpPerspective(previous, halfway, image.shape[1::-1])
        origin = cv2.perspectiveTransform(corners, halfway).ravel()
        correction = _road_flow(image, prior, box, origin, pad)
        if correction is not None:
            flow = correction @ halfway
    if flow is None:
        if multiple_views or require_advance or require_flow:
            return False
        offset = _register(image, previous, transform, strips, pad)
        if offset is None or abs(offset[0]) > pad//2 or abs(offset[1]) > 2*pad:
            return False
        flow = np.array([[1., 0., offset[0]], [0., 1., offset[1]], [0., 0., 1.]]) @ transform
    projected = cv2.perspectiveTransform(corners, flow).reshape(2, 2)
    # A delayed speed sample can describe travel already completed.
    # Bound the projection by the segment from zero to reported travel,
    # not an unconstrained offset around the fast end of that segment.
    start = corners.reshape(2, 2)
    travel = expected-start
    if require_advance and (travel[1, 1] < 2. or projected[1, 1]-start[1, 1] < 2.
                            or np.max(np.abs(expected-projected)) > 3.):
        return False
    fraction = np.clip(np.sum((projected-start)*travel)/max(1e-6, np.sum(travel**2)), 0., 1.)
    dx, dy = np.max(np.abs(projected-start-fraction*travel), axis=0)
    if dx > pad//2 or dy > 2*pad:
        return False
    predicted = _predict(previous, flow, box, pad, (0., 0.))
    overlap = box_iou(projected.ravel(), box)
    if overlap < .75:
        # A resolving silhouette can grow by one row at each end, while
        # every edge still agrees with the measured road flow. Retain the
        # association only. Ranging must independently match a later view.
        if not (reference_only and multiple_views and detector_box is None
                and not require_advance and .70 <= overlap and 6 <= h <= 9
                and 6 <= anchor_box[3]-anchor_box[1] <= 9
                and np.max(np.abs(projected.ravel()-box)) <= 1.):
            return False
        old_white, old_colour, old_shadow = _parts(predicted)
        return bool(not old_shadow and _overlap(white, old_white) >= .80
                    and _overlap(colour, old_colour) >= .70
                    and _overlap(white | colour, old_white | old_colour) >= .85
                    and cv2.matchTemplate(predicted, chip, cv2.TM_CCOEFF_NORMED)[0, 0] >= .95)
    if not _matches(chip, predicted):
        return False
    # A seven-row reference alone cannot grant ranging. Full measurements
    # still need the original texture criterion on every exposure.
    if reference_only and h == 7 and overlap >= .8:
        return True
    return cv2.matchTemplate(predicted, chip, cv2.TM_CCOEFF_NORMED)[0, 0] >= .9


def same_stopped_patch(image, anchor, box, ob):
    """Gate re-inspection against a fixed moving reference. No new evidence at rest."""
    if (not _observed(ob) or ob.track_id is None or anchor is None or anchor.shape != image.shape
            or not np.isfinite(box).all()):
        return False
    current = tuple(map(round, ob.box))
    x, y, r, b = current
    pad = max(4, round(.007*image.shape[1]))
    if (r-x < 12 or b-y < 5 or min(x, y) < pad
            or r+pad > image.shape[1] or b+pad > image.shape[0]):
        return False
    offset = _register(image, anchor, np.eye(3), _strips(current, pad), pad, stopped=True)
    # Brake pitch shifts both the asphalt and the target. Compare against
    # the original box in current coordinates without ever updating it.
    if offset is None or box_iou(np.asarray(box)+offset*2, ob.box) < .8:
        return False
    chip = image[y-pad:b+pad, x-pad:r+pad]
    return _matches(chip, _predict(anchor, np.eye(3), current, pad, offset), stopped=True)


def pavement_patch(image, previous, pavement, ob, camera, transform, *, older=(), obstacles=(),
                   low_height_m=.12):
    """Check a small, bright, isolated footprint against measured ground motion."""
    if (not _observed(ob) or not camera.calibrated or pavement is None
            or previous is None or image.shape != previous.shape
            or np.shape(transform) != (3, 3) or not np.isfinite(transform).all()):
        return False
    box = tuple(map(round, ob.box))
    x, y, r, b = box
    w, h = r-x, b-y
    pad = max(4, round(.007*image.shape[1]))
    if (w < 12 or h < 5 or w < 1.35*h
            or not _paved(image, pavement, (x-pad, y-pad, r+pad, b+pad), ob, obstacles)):
        return False
    forward, lateral = camera.image_to_ground([x, r], [b, b])
    if (not np.isfinite([forward, lateral]).all() or min(forward) < 1.9
            or max(forward) > 5. or abs(lateral[1]-lateral[0]) > .36):
        return False
    chip = image[y-pad:b+pad, x-pad:r+pad]
    white, colour, shadow = _parts(chip)
    if shadow or not .22 <= white.sum()/(w*h) <= .74:
        return False
    points = cv2.findNonZero(white.astype(np.uint8))
    (cx, cy), shape, _ = cv2.minAreaRect(points)
    short, long = sorted(shape)
    if (not .75*w <= long <= 1.18*w or not .15*long <= short <= .44*long
            or abs(cx-pad-w/2) > .15*w or abs(cy-pad-h/2) > .25*h):
        return False
    if colour.any():
        if not older or ob.track_id is None or colour.sum() < max(4, .05*w*h):
            return False
        return _printed_patch(image, pavement, ob, obstacles, camera, low_height_m, box, pad,
                              chip, white | colour, ((previous, transform), older[0]))
    # An achromatic face already has an independent two-frame check and
    # must align directly, without searching over pitch or target position.
    expected, old_colour, old_shadow = _parts(_predict(previous, transform, box, pad, (0., 0.)))
    if old_shadow or old_colour.any() or _overlap(expected, white) < .5:
        return False
    prior_white, _, _ = _parts(previous[y-pad:b+pad, x-pad:r+pad])
    return np.count_nonzero(prior_white & white) < .1*white.sum()
