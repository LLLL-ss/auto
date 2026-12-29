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


def compact_ground_match(image, previous, pavement, ob, obstacles, transform, *, anchor_box=None,
                         reference_only=False):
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
    # A foreshortened contour can be tracked before it is tall enough
    # to range. Only the motion-reference path accepts that extra row.
    if not ((8 <= h <= 24 or (reference_only and h == 7)) and max(14, 1.5*h) <= w <= 3*h):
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
    if (not pad-fringe <= a <= pad+1 or not pad-fringe <= b <= pad+1
            or not pad+w-1 <= a+width <= pad+w+fringe
            or not pad+h-1 <= b+height <= pad+h+fringe
            or not .35 <= area/(w*h) <= .8):
        return False
    offset = _register(image, previous, transform, strips, pad)
    if offset is None:
        return False
    predicted = _predict(previous, transform, box, pad, offset)
    if anchor_box is None:
        return max(map(abs, offset)) <= 2. and _matches(chip, predicted)
    # Brake pitch can move both road strips vertically together. Match
    # the SAME moving exposure on every stationary frame, with no search
    # over the object itself. No unbounded horizontal or vertical drift.
    if abs(offset[0]) > pad//2 or abs(offset[1]) > 2*pad:
        return False
    corners = np.float64(anchor_box).reshape(2, 1, 2)
    projected = cv2.perspectiveTransform(corners, transform).reshape(2, 2) + offset
    overlap = box_iou(projected.ravel(), box)
    if overlap < .75 or not _matches(chip, predicted):
        return False
    # A seven-row image is ineligible for ranging. Require stricter
    # geometric overlap to retain it during braking. Full measurements
    # must still meet the original texture criterion on every exposure.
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
