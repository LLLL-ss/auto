"""Separate signal lenses from housing paint, signs and background texture."""
from __future__ import annotations

import cv2
import numpy as np


def _channels(image, box):
    x, y, right, bottom = map(round, box)
    if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        return None
    return cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))


def pale_overhead_reflector(image, lamp):
    """Distinguish a pale luminaire and its sloping support from a horizontal signal."""
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .5):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (h >= 9 and 1.8*h <= w <= 3*h and v < .25*len(image)
            and 0. < lamp.size_px <= .7*h and y >= 2 and x >= 2 and u+2 <= image.shape[1]):
        return False
    _, sat, val = _channels(image, (x-2, y-2, u+2, v+2))
    # Inspect the whole colour classifier crop including its margin.
    # Keep a single vivid point, clipped highlight or independent light.
    colour = (sat >= 85) & (val >= 65)
    if val.max() >= 245 or (colour & ((sat >= 95) | (val >= 85))).any():
        return False
    face = val[2:-2, 2:-2]
    if lamp.score >= .35 or colour.any():
        # A stronger detection or dim chromatic noise requires a second
        # structural feature. Look for the sunlit top of a curved hood,
        # separated from the lower reflector by a band of dark housing.
        rim = face[:h//3] >= 175
        if (colour.sum() > 2 or rim.sum() < .5*w or not np.any(np.all(face[h//3:h//2] < 175, axis=1))
                or (face[0] < 70).mean() > .1
                or (face[h//2] < 70).mean() < .55 or (face[-2:] >= 175).any()):
            return False
    if (face < 70).mean() < .4:
        return False
    rows, cols = np.nonzero(face[h//3:] >= 175)
    if not (.05*w*h <= len(cols) <= .18*w*h and np.ptp(cols) < .4*w
            and np.ptp(rows) >= .25*h and (face[h//3:] >= 225).sum() <= 2):
        return False
    # The reflector sits opposite the arm. Require a thin, continuous
    # dark line descending into brighter sky outside the detector box.
    offset = cols.mean()-(w-1)/2
    if not .09*w <= abs(offset) <= .32*w:
        return False
    start = u if offset < 0. else x-h
    support = _channels(image, (start, y, start+h, v+h//2))
    if support is None:
        return False
    arm = support[2] if offset < 0. else support[2][:, ::-1]
    line = arm.argmin(axis=0)
    if (arm.min(axis=0).max() >= 80 or (arm < 90).sum(axis=0).max() > .25*h
            or not .4*h <= line[0] <= .8*h or line[-1]-line[0] < .2*h):
        return False
    points = np.column_stack((np.arange(h), line)).astype(np.float32)
    dx, dy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0., .01, .01).ravel()
    return bool(dx > 0. and .15 <= dy/dx <= .65
                and np.max(np.abs(line-y0-(np.arange(h)-x0)*dy/dx)) <= 1.)


def red_trim_above_box(image, lamp, pad):
    """A dim horizontal band outside a dark box can fill the padded HSV vote."""
    if (lamp.shape != 'unknown' or lamp.color != 'red' or not 0. < lamp.score < .3
            or pad < 2):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (6 <= w <= 16 and 2*w <= h <= 4*w and lamp.size_px >= w+2*pad
            and pad <= x < u <= image.shape[1]-pad and pad <= y < v <= len(image)-pad):
        return False
    patch = image[y-pad:v+pad, x-pad:u+pad].astype(np.int16)
    b, g, r = cv2.split(patch)
    # Require the stripe to continue beyond both edges. A point source
    # above the box, a second warm row inside it or a bright lens vetoes.
    trim = (r >= 105) & (r < 155) & (r-g >= 35) & (r-b >= 45)
    inside = patch[pad:-pad, pad:-pad]
    return bool(trim[pad-1].all() and patch[:pad].max() < 155
                and np.median(inside) < 60 and inside.max() < 150
                and patch[pad:].max() < 180 and (r-g)[pad:].max() < 30
                and (r-b)[pad:].max() < 50)


def _adjoining_print(image, box, hsv, *, seam=False):
    """Check two continuous, differently coloured surfaces separated by a narrow seam."""
    x, y, right, bottom = box
    w = right-x
    hue, sat, val = hsv
    if (not _mixed_print(*hsv) or _has_lens(*hsv) or _dim_aperture(*hsv)
            or val[1:-1, 1:-1].min() < (100 if seam else 115) or np.median(val) < 170):
        return False
    ink = (hue >= 4) & (hue <= 24) & (sat >= 45) & (val >= 110)
    body = ink[1:-1, 1:-1]
    if (body.mean() < (.85 if seam else .82) or body.mean(axis=1).min() < .5
            or (not seam and not (sat[:, (0, -1)] >= 165).any())):
        return False
    for left in (x-w-1, right+1):
        if seam:
            # Independently observe the vertical gap. It must separate two
            # coloured surfaces, never a dark slot within one housing.
            column = x-1 if left < x else right
            stripe = _channels(image, (column, y, column+1, bottom))
            if (stripe is None or np.median(stripe[1]) >= 45 or np.median(stripe[2]) < 100
                    or np.median(stripe[2])+15 > np.median(val) or (stripe[1] < 60).mean() < .7):
                continue
        other = _channels(image, (left, y, left+w, bottom))
        if other is None or not _diffuse_amber_panel(*other) or _has_lens(*other) or _dim_aperture(*other):
            continue
        h, s, v = other
        if (v.max() < 230 and s.max() < 170 and v[1:-1, 1:-1].min() >= 120
                and np.median(v) >= 175 and ((h >= 10) & (h <= 30) & (s >= 45) &
                                               (v >= 110))[1:-1, 1:-1].mean() >= .85):
            return True
    return False


def split_print(image, lamp, pad):
    """Require a broad unlit foreground and an independent panel across a neutral seam."""
    if (lamp.color != 'red' or lamp.shape not in ('arrow_left', 'arrow_right', 'unknown')
            or not lamp.relevant or not 0. < lamp.score < .3 or pad < 1):
        return False
    x, y, r, b = box = tuple(map(round, lamp.box))
    if not (6 <= r-x <= 9 and 2.5*(r-x) <= b-y <= 4*(r-x) and lamp.size_px >= b-y+pad):
        return False
    crop = _channels(image, (x-pad, y-pad, r+pad, b+pad))
    if crop is None:
        return False
    h, s, v = crop
    face = tuple(a[pad:-pad, pad:-pad] for a in crop)
    if (v.max() >= 240 or face[2].max() >= 230 or s.max() >= 190
            or ((s >= 95) & (v >= 95) & ((h < 4) | (h > 30) | ((s >= 145) & (v >= 210)))).any()
            or (face[2] < 100).mean() > .05):
        return False
    return _adjoining_print(image, box, face, seam=True)


def _aperture_risk(hue, sat, value, *, padded=False):
    """Reject even a single emissive or out-of-palette sample in the padded observation."""
    return (value.max() >= 240 or ((sat >= 210) & (value >= 85)).any()
            or ((sat >= 95) & (value >= 90) & ((hue < 4) | (hue > 36))).any()
            or ((sat >= 150) & (value >= 225)).any()
            or _dim_aperture(hue, sat, value) or (not padded and _has_lens(hue, sat, value)))


def _graphic_face(hue, sat, value):
    """Inspect the whole detector box before borrowing any neighbouring colour."""
    h, w = value.shape
    if _aperture_risk(hue, sat, value):
        return False
    ink = (hue >= 4) & (hue <= 35) & (sat >= 40) & (value >= 90)
    core = np.s_[1:-1, 1:-1]
    if w >= 6:
        # A diffuse two-colour face with ink at each lamp position.
        return (_mixed_print(hue, sat, value) and np.median(value) >= 170
                and value[core].min() >= 90 and ink[core].mean() >= .85
                and ink[core].any(axis=1).all())
    # A dim two-tone strip with a cool header, next to a brighter strip.
    cap = (hue >= 95) & (hue <= 165) & (sat >= 30)
    body = ink[h//3:-2, 1:-1]
    return (value.max() < 210 and value[core].max() < 175 and cap[:3].sum(axis=1).max() >= 2
            and body.any(axis=1).all() and body.mean() >= .6 and np.median(value) < 140)


def _divided_surface(hue, sat, value, w):
    """Require a continuous neutral divider and independent warm artwork beyond it."""
    h = len(value)
    for gap in (1, 2):
        if np.median(sat[:, :gap]) >= 55 or np.median(value[:, :gap]) < 100:
            continue
        part = np.s_[:, gap:gap+w-1]
        hh, ss, vv = hue[part], sat[part], value[part]
        # A dark stroke in continuous warm ink can be saturated. Exclude
        # only downward excursions from the auxiliary brightness test.
        low = (vv < 105) & (hh >= 10) & (hh <= 30)
        if _aperture_risk(hh, np.where(low, 0, ss), vv) or vv.max() >= 235:
            continue
        ink = (hh >= 7) & (hh <= 35) & (ss >= 50) & (vv >= 120)
        if (np.median(vv) >= 165 and (ink.sum(axis=0) >= .8*h).sum() >= max(2, w//2)
                and ink[1:-1].any(axis=1).all() and ink.mean() >= .65):
            return True
    return False


def _registered_artwork(previous, current, w):
    """Resolve a dim strip beside a brighter panel using both raw exposures.

    Detector rounding may include an extra row at the top or a second
    neutral column. Test the entire envelope for apertures before measuring
    the vertical extent of the two bright ink columns.
    """
    if not 4 <= w <= 5:
        return False
    h = current[0].shape[0]
    if not 11 <= h <= 16:
        return False
    for hue, sat, value in (previous, current):
        if value.max() >= 230 or ((value >= 215) & (sat < 65)).any() or ((sat >= 210) & (value >= 85)).any():
            return False
    for gap in (1, 2):
        common = None
        # Keep one full observation of the neighbouring panel in both
        # frames. The extra divider column must be neutral in both.
        for hue, sat, value in (previous, current):
            if (np.median(sat[:, :gap]) >= 55
                    or np.median(value[:, :gap], axis=0).min() < 100):
                break
            hs, ss, vs = (a[:, gap:gap+4] for a in (hue, sat, value))
            if _dim_aperture(hs, ss, vs) or _has_lens(hs, ss, vs) or not _small_print(hs, ss, vs):
                break
            ink = (hs >= 7) & (hs <= 35) & (ss >= 50) & (vs >= 120)
            stroke = ink.sum(axis=0) >= .8*h
            common = stroke if common is None else common & stroke
            if (np.median(vs) < 165 or not (common[1:] & common[:-1]).any()
                    or not ink[1:-1].any(axis=1).all() or ink.mean() < .55):
                break
        else:
            # A dark edge can be displaced into the red hue range by
            # chroma subsampling. It must be in shadow on both exposures.
            for hue, sat, value in (previous, current):
                other = (sat >= 95) & (value >= 85) & ((hue < 4) | (hue > 36))
                if other.any() and (not ((hue[other] >= 160) | (hue[other] <= 3)).all() or (sat[other] >= 120).any()
                        or any((a[2][other] >= 105).any() for a in (previous, current))):
                    return False
            return True
    return False


def stable_graphic(previous, image, lamp, pad):
    """Check the same divided surface in two raw exposures, without using prior labels."""
    if (previous is None or image is None or previous.shape != image.shape
            or lamp.color not in ('yellow', 'red') or lamp.shape not in ('unknown', 'arrow', 'arrow_left', 'arrow_right')
            or not 0. < lamp.score < .5 or not lamp.relevant or pad < 1):
        return False
    x, y, r, b = map(round, lamp.box)
    w, h = r-x, b-y
    fallback = lamp.size_px == 0. and lamp.color == 'yellow' and lamp.shape == 'unknown' and w >= 6
    if not (4 <= w <= 12 and max(11, 2*w) <= h <= 3.5*w and (lamp.size_px >= h-1 or fallback)
            and min(x, y, image.shape[1]-r, len(image)-b) >= pad):
        return False
    key = np.s_[y-pad:b+pad, x-pad:r+pad]
    now, before = image[key], previous[key]
    if not cv2.matchTemplate(now, before, cv2.TM_CCOEFF_NORMED)[0, 0] >= .82:
        return False
    # A new compact colour source can be too small to change correlation.
    # Compare chroma separately from common exposure changes.
    delta = now.astype(np.int16)-before
    if np.ptp(delta, axis=2).max() > 55:
        return False
    # Check both raw crops, including every pixel in the classification
    # margin. Use only the current frame to attribute neighbouring ink.
    for crop in (now, before):
        hsv = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
        if _aperture_risk(*hsv, padded=True) or not _graphic_face(*(a[pad:-pad, pad:-pad] for a in hsv)):
            return False
    for sign, edge in ((1, r), (-1, x)):
        lo, hi = sorted((edge, edge+sign*(w+1)))
        side = _channels(image, (lo, y, hi, b))
        if side is not None and _divided_surface(*(a[:, ::sign] for a in side), w):
            return True
        if side is not None and w <= 5 and lamp.color == 'yellow' and lamp.shape == 'unknown':
            lo, hi = sorted((edge, edge+sign*6))
            side = _channels(image, (lo, y, hi, b))
            prev = _channels(previous, (lo, y, hi, b))
            if side is None or prev is None:
                continue
            if _registered_artwork(tuple(a[:, ::sign] for a in prev), tuple(a[:, ::sign] for a in side), w):
                return True
    return False


def red_vertical_print(image, lamp, pad, lamps=()):
    """Check a full-height colour vote for a diffuse vertical print."""
    if (lamp.shape not in ('arrow_left', 'arrow_right', 'arrow', 'arrow_up', 'unknown') or lamp.color != 'red'
            or not 0. < lamp.score < .4 or pad < 1):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if not (5 <= w <= 9 and 1.8*w <= h <= 4*w and lamp.size_px >= h
            and pad <= x < right <= image.shape[1]-pad and pad <= y < bottom <= len(image)-pad):
        return False
    hue, sat, val = _channels(image, (x-pad, y-pad, right+pad, bottom+pad))
    # A classifier contour spanning the whole padded image can point
    # upwards as the seam crosses a row. Check both faces, including
    # their margins, and retain even a single distinct red aperture.
    if (lamp.relevant and lamp.shape.startswith('arrow') and lamp.score < .26 and w >= 6
            and h >= 2.5*w and lamp.size_px >= h+2*pad and val.max() < 235 and sat.max() < 220
            and not ((sat >= 95) & (val >= 100) & ((hue < 4) | (hue > 30)
                     | ((sat >= 165) & (val >= 210)))).any()
            and _adjoining_print(image, (x, y, right, bottom),
                                 tuple(a[pad:-pad, pad:-pad] for a in (hue, sat, val)))):
        return True
    if lamp.shape == 'arrow_up':
        return False
    if h < 2.5*w:
        # A broad orange print can close into an arrow across the entire
        # padded crop. Require a light backing throughout the unpadded
        # face and no independent red, coloured or luminous aperture.
        if (lamp.shape not in ('arrow_left', 'arrow_right', 'arrow') or not lamp.relevant
                or w < 7 or lamp.size_px < h+pad
                or abs(x+right-image.shape[1]) <= .30*image.shape[1]):
            return False
        face = np.s_[pad:-pad, pad:-pad]
        vivid = (sat >= 190) & (val >= 110)
        if (val[face].max() >= 230 or val.max() >= 250 or val[face][:, 1:-1].min() < 110
                or np.median(val[face]) < 160 or sat[face][:, 2:-2].max() >= 190
                or (vivid.any() and cv2.connectedComponentsWithStats(
                    vivid.astype(np.uint8))[2][1:, cv2.CC_STAT_AREA].max() >= 3)
                or ((sat >= 95) & (val >= 95)
                    & ((hue < 5) | (hue > 36) | (val >= 205) | (sat >= 220))).any()):
            return False
        ink = (hue[face] >= 5) & (hue[face] <= 18) & (sat[face] >= 45) & (val[face] >= 120)
        return bool(ink.mean() >= .75 and ink.mean(axis=1).min() >= .4
                    and ink[:, 1:-1].any(axis=1).all())
    # A whole-panel arrow vote can include both horizontal seams. Only
    # trim them for the continuity test. Check the entire classifier crop
    # for a real aperture, and require a second independently boxed print.
    if (lamp.shape in ('arrow_left', 'arrow_right', 'arrow') and lamp.relevant
            and lamp.size_px >= h and val.max() < 235 and sat.max() < 170
            and not ((sat >= 90) & (val >= 95)
                     & ((hue < 5) | (hue > 32) | (val >= 215))).any()):
        inner = np.s_[pad+1:-pad-1, pad:-pad]
        body = hue[inner], sat[inner], val[inner]
        ink = (body[0] >= 5) & (body[0] <= 20) & (body[1] >= 45) & (body[2] >= 120)
        if (body[2][:, 1:-1].min() >= 115 and np.median(body[2]) >= 175
                and ink[:, 1:-1].mean() >= .8 and ink[:, 1:-1].any(axis=1).all()
                and _mixed_print(*body) and not _has_lens(*body)
                and _matching_amber_panel(image, lamp, lamps, min_gap=1)):
            return True
    face = np.s_[pad:pad+h-1, pad:pad+w]
    backing = val[face][:, 1:-1]
    # A turn-shaped vote spanning a whole printed face can include a
    # dark seam. Require another independently detected print beside it.
    if (lamp.shape in ("arrow_left", "arrow_right", "arrow") and lamp.score < .3
            and lamp.size_px >= h+pad and val.max() < 235 and backing.min() >= 130
            and np.median(backing) >= 175 and sat[face][:, 2:-2].max() < 175
            and not ((val >= 85) & (sat >= 100)
                     & ((hue < 6) | (hue > 32) | (sat >= 210) | (val >= 215))).any()
            and _mixed_print(hue[face], sat[face], val[face])):
        pigment = (hue[face] >= 6) & (hue[face] <= 20) & (sat[face] >= 45) & (val[face] >= 130)
        if (pigment[:, 1:-1].mean() >= .75 and pigment[:, 1:-1].any(axis=1).all()
                and _matching_amber_panel(image, lamp, lamps)):
            return True
    # A printed panel can have a narrow seam at the top as well as at
    # the bottom. Require two inks, both on a light backing, and orange
    # pigment at every height. Preserve even one bright, saturated or
    # differently coloured lens in the classifier's margin.
    if (lamp.size_px >= h+pad and val.max() < 235 and sat.max() < 210
            and sat[face][:, 2:-2].max() < 175
            and not ((sat >= 125) & ((hue < 7) | (hue > 19))).any()
            and not ((sat >= 105) & (val >= 215)).any()
            and backing.min() >= 100 and backing[1:].min() >= 130
            and np.median(backing) >= 175 and _mixed_print(hue[face], sat[face], val[face])):
        orange = ((hue[face] >= 7) & (hue[face] <= 18) & (sat[face] >= 45) & (val[face] >= 130))
        if orange.mean() >= .7 and orange[:, 1:-1].any(axis=1).all():
            return True
    # Preserve point sources in the classifier margin as well as the box.
    if (lamp.shape == 'unknown' or lamp.score >= .3
            or val.max() >= 235 or ((sat >= 175) & (val >= 85)).any()
            or ((sat >= 120) & (val >= 205)).any()):
        return False
    # A thin seam can bound a panel. All interior rows must have a light
    # backing and the pigment must extend across all three lens positions.
    ink = ((hue[face] <= 12) | (hue[face] >= 160)) & (sat[face] >= 45) & (val[face] >= 130)
    return bool(backing.min() >= 140 and np.median(backing) >= 170 and ink.mean() >= .55
                and ink.any(axis=1).all() and ink[:, 1:-1].any(axis=1).mean() >= .9)


def repeating_facade(image, box, score):
    """Identify regularly spaced, dim, single-row trim crossing the detector ROI."""
    x, y, u, v = map(round, box)
    w, h = u-x, v-y
    if not (score < .65 and 10 <= w <= 24 and 2*w <= h <= 4*w and h >= 26
            and 2 <= y < v <= len(image)-2 and 2 <= x < u <= image.shape[1]-2):
        return False
    patch = image[y-2:v+2, x-2:u+2].astype(np.int16)
    b, g, r = cv2.split(patch)
    warm = (r >= 100) & (r-g >= 30) & (r-b >= 24)
    if (np.median(patch[2:-2, 2:-2]) > 85 or (r-g).max() >= 85
            or ((r >= 185) & (g >= 135) & (g-b >= 55)).any()):
        return False
    # Reject bright sources, including in the classifier padding. A pale
    # print entering from below must extend across and beyond the edge.
    bright = warm & (r >= 175)
    if (b[bright] < 100).any() or (r[bright] >= 245).any():
        return False
    # A pale sign can overlap the bottom one or two rows. Require the
    # print to continue outside the crop. Never discount an isolated glow.
    edge = bright[-4:, 2:-2]
    print_below = int((edge[1] & edge[2]).sum()) >= max(3, w//4)
    if bright[2:-4, 2:-2].any() or (edge[:2].any() and not print_below):
        return False
    if edge[0].any() and (edge[0] & ~edge[1]).any():
        return False
    padding_print = int((edge[2] & edge[3]).sum()) >= max(3, w//4)
    if score >= .45 and not (print_below or padding_print):
        return False
    hot = (warm & (r >= 125) & (r < 175))[2:-2, 2:-2]
    if (hot[1:] & hot[:-1]).any():
        return False
    rows = np.flatnonzero(hot.sum(axis=1) >= 2)
    # Where a pale print enters the crop, also consider dimmer stripes
    # if at least two repeat. Ignore narrow seams at the side edges.
    faint = (warm & (r < 175))[2:-5, 2:-2]
    core = faint[:, 2:-2]
    faint_rows = np.flatnonzero(faint.sum(axis=1) >= 2)
    check_faint = ((print_below or padding_print) and len(faint_rows) >= 2
                   and not (core[1:] & core[:-1]).any())
    if not len(rows) and not check_faint:
        return False
    # Match the same pattern independently in the surrounding facade.
    # The box alone, even with several red streaks, is insufficient.
    left, right = max(0, x-2*w), min(image.shape[1], u+2*w)
    top = max(0, y-w)
    b, g, r = cv2.split(image[top:v+w, left:right].astype(np.int16))
    bands = (r >= 100) & (r < 175) & (r-g >= 30) & (r-b >= 24)
    peaks = np.flatnonzero(bands[:, x-left:u-left].sum(axis=1) >= 2)
    bands[:, x-left:u-left] = False
    sides = np.flatnonzero(bands.sum(axis=1) >= 3)
    if len(sides) < 3 or len(peaks) < 3:
        return False
    # Fit at least three stripes across the patch and its surroundings.
    # Perspective and partially occluded bands can shift the peaks.
    for period in range(max(5, w//2), w+3):
        for first in peaks:
            target = first+np.arange(3)*period
            if (np.min(np.abs(target[:, None]-peaks), axis=1).max() > 1
                    or np.min(np.abs(target[:, None]-sides), axis=1).max() > 3):
                continue
            if len(rows) and np.min(np.abs(rows[:, None]+y-top-target), axis=1).max() > 1:
                continue
            if len(rows) >= 2 or (len(rows) and bright.any() and hot.sum(axis=1).max() >= 3):
                return True
            if check_faint:
                matches = np.min(np.abs(target[:, None]-faint_rows-y+top), axis=1)
                if (matches <= 1).sum() >= 2:
                    return True
    return False


def _unlit_red_print(hue, sat, value, pad):
    face = np.s_[pad:-pad, pad:-pad]
    margin = np.ones_like(value, bool)
    margin[face] = False
    red = ((hue <= 12) | (hue >= 160)) & (sat >= 60) & (value >= 100)
    other = (sat >= 95) & (value >= 120) & ~red
    if (value.max() >= 215 or value[face].max() >= 190 or other.any()
            or ((sat >= 230) & (value >= 80)).any()
            or ((sat >= 200) & (value >= 100)).any() or ((sat >= 120) & (value >= 165)).any()
            or ((sat >= 120) & (value >= 100))[margin].any() or (red & (value >= 120))[margin].any()):
        return False
    value, red = value[face], red[face]
    h, w = value.shape
    center = value[h//4:h-h//4, w//4:w-w//4]
    edges = value[:, (0, -1)]
    return (red.mean() >= .7 and red.mean(axis=1).min() >= .4 and red.mean(axis=0).min() >= .4
            and edges.min() >= 130 and np.median(center)+30 <= np.median(edges)
            and center.max() < np.median(edges) and center.min() < 90)


def red_facade_end(image, lamp, pad, detections):
    """Check a full-box red vote against two prints on either side of a long red fascia."""
    if (lamp.color != 'red' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .25 or pad < 1):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (5 <= w <= 10 and w <= h <= 1.4*w and lamp.size_px == h):
        return False
    patch = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if patch is None or not _unlit_red_print(*patch, pad):
        return False
    return _facade_assembly(image, lamp.box, pad, detections)


def weak_facade_neighbour(image, box, pad, detections):
    """Corroborate an independently classified unlit, subthreshold neighbour."""
    x, y, u, v = map(round, box)
    w, h = u-x, v-y
    if not (4 <= w <= 6 and w <= h <= 2*w and pad >= 1):
        return False
    patch = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if patch is None:
        return False
    hue, sat, val = patch
    ink = ((hue <= 10) | (hue >= 160)) & (sat >= 85) & (val >= 90)
    face = np.s_[pad:-pad, pad:-pad]
    # Check the padded area too. A small new light overrides the graphics.
    if (val.max() >= 230 or val[face].max() >= 185 or ink[face].mean() < .6
            or ((sat >= 220) & (val >= 85)).any() or ((sat >= 135) & (val >= 175)).any()
            or ((sat >= 115) & (val >= 100) & ~ink).any()):
        return False
    return _facade_assembly(image, box, pad, detections, uncertainty=1)


def _facade_assembly(image, box, pad, detections, *, uncertainty=0):
    """Require the entire fascia and both unlit ends in this exposure."""
    x, y, u, v = map(round, box)
    w, h = u-x, v-y
    # Allow a one-pixel detector rounding error only on an unlit neighbour.
    scale = w+uncertainty
    left, right = max(0, x-24*scale), min(image.shape[1], u+24*scale)
    top, bottom = y-h, v+2*h
    hsv = _channels(image, (left, top, right, bottom))
    if hsv is None:
        return False
    hue, sat, value = hsv
    pigment = ((hue <= 7) | (hue >= 160)) & (sat >= 100) & (value >= 85)
    # Join short gaps between letters horizontally. Keep the two ends
    # independent and compare the unmodified pixels inside each face.
    closed = cv2.morphologyEx(pigment.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    ends, bands = [], []
    for k, (a, b, width, height, area) in enumerate(stats[1:], 1):
        if area < .5*w*h or a == 0 or a+width >= right-left or b == 0 or b+height >= bottom-top:
            continue
        ink = pigment & (labels == k)
        if (width >= 7*w and 1.5*h <= height <= 3*h and width >= 4*height
                and b <= h and b+height >= 2*h and ink.sum() >= .50*width*height
                and value[ink].max() < 220):
            bands.append((a, a+width))
        if (abs(width-w) <= 1+uncertainty and abs(height-h) <= 1+uncertainty and abs(b-h) <= 2
                and ink.sum() >= .5*w*h and value[ink].max() < 190
                and not ((sat[ink] >= 205) & (value[ink] >= 100)).any()):
            ends.append((a, b, a+width, b+height, np.median(value[ink])))
    if len(ends) != 2 or len(bands) != 1:
        return False
    first, last = sorted(ends)
    a, b = bands[0]
    # Use the original image, including holes in the colour mask. A
    # disconnected illuminated point cannot corroborate the dark print.
    for x0, y0, x1, y1, _ in ends:
        region = np.s_[y0:y1, x0:x1]
        if (value[region].max() >= 200 or ((sat >= 230) & (value >= 80))[region].any()
                or ((sat >= 100) & (value >= 95) & (hue > 15) & (hue < 160))[region].any()):
            return False
    strip = np.s_[h//2:3*h, first[0]:last[2]]
    if (value[strip].max() >= 235 or ((sat >= 240) & (value >= 85))[strip].any()
            or ((sat >= 110) & (value >= 95) & (hue > 35) & (hue < 160))[strip].any()):
        return False
    # A detector hit on the other end, on the strip, or overlapping
    # this vote makes it ambiguous even below the normal score cutoff.
    if any(ob.box[0] < left+last[2]+pad and ob.box[2] > left+first[0]-pad
           and ob.box[1] < v+h and ob.box[3] > y-h for ob in detections
           if tuple(ob.box) != tuple(box)):
        return False
    expected = (x-left, h, u-left, 2*h)
    return (any(all(abs(p-q) <= uncertainty for p, q in zip(end[:4], expected)) for end in ends)
            and 0 < a-first[2] <= 4*scale and 0 < last[0]-b <= 4*scale
            and abs(first[-1]-last[-1]) <= 20)


def _printed_extension(image, template, edge, other, pad):
    """The uncropped graphic must extend through two different bands of ink."""
    h, w = template.shape[:2]
    a, y, b, v = other
    if not (pad <= a < b <= image.shape[1]-pad and 2*w <= b-a <= 4*w):
        return False
    # Register the entire face, not just the coloured pixels. Paired signals
    # can match too. Check the continuation outside the match independently.
    strip = image[y:v, a-pad:b+pad]
    _, score, _, (col, _) = cv2.minMaxLoc(cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED))
    if not .91 <= score or col > 2*pad or col+2*w > strip.shape[1]:
        return False
    hue, sat, value = cv2.split(cv2.cvtColor(strip[:, col:col+2*w], cv2.COLOR_BGR2HSV))
    red = ((hue <= 12) | (hue >= 160)) & (sat >= 50) & (value >= 90)
    yellow = (hue >= 14) & (hue <= 34) & (sat >= 60) & (value >= 115)
    # The narrow red edge enters a broad solid rectangle, crossing under
    # the second colour, with an unbroken dark baseline under both prints.
    # Keep an entire template-width of solid ink. The far edge may mix
    # with the background where the second band ends.
    block = red[:, w-pad:2*w-pad]
    return (value.max() < 235 and value[-1].max() < 65
            and not ((sat >= 230) & (value >= 90)).any()
            and not ((hue >= 40) & (hue <= 100) & (sat >= 60) & (value >= 90)).any()
            and red[:, :w][edge].mean() >= .75
            and (block.all(axis=1) & edge.any(axis=1)).sum() >= h//3
            and yellow[:h//3, w+w//2:].mean() >= .7)


def repeated_margin_print(image, lamp, pad, detections):
    """A weak horizontal vote from the padded seam of a repeated colour print."""
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (lamp.color == 'yellow' and lamp.shape == 'unknown' and 0. < lamp.score < .3
            and 9 <= h <= 20 and h <= w <= 1.6*h and pad >= 2):
        return False
    patch = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if patch is None:
        return False
    hue, sat, value = patch
    face = np.s_[pad:-pad, pad:-pad]
    # Even one coloured point in the face vetoes the review, except for
    # a connected red edge whose continuation must be verified below.
    red = ((hue <= 6) | (hue >= 170)) & (sat >= 55) & (value >= 80)
    other = (hue <= 12) | (hue >= 160) | ((hue >= 40) & (hue <= 100))
    if (value.max() >= 220 or ((sat >= 170) & (value >= 75)).any()
            or (other & (sat >= 55) & (value >= 90) & ~red).any()
            or ((sat >= 85) & (value >= 80) & ~red).any()
            or ((sat >= 55) & (value >= 100) & ~red)[face].any()
            or not ((14 <= hue[0]) & (hue[0] <= 34) & (sat[0] >= 45) & (value[0] >= 120)).all()
            or np.ptp(value[0]) > 35 or (sat[0] >= 60).mean() < .65
            or value[face][-1].max() >= 65 or value[face].std() < 45):
        return False
    rows, cols = np.nonzero(red)
    if (len(rows) < h//2 or np.ptp(cols) != 1 or np.ptp(rows) < h//3
            or rows.min() < pad or rows.max() >= h+pad or cv2.connectedComponents(red.astype(np.uint8))[0] != 2):
        return False
    mirror = cols.min() == pad
    if not mirror and cols.max() != w+pad-1:
        return False
    extensions = []
    for ob in detections:
        if tuple(ob.box) == lamp.box:
            continue
        a, b, c, d = map(round, ob.box)
        if max(x-c, a-u) < w:
            return False
        if 0. < ob.score < .2 and abs(b-y) <= pad and abs(d-v) <= pad:
            if mirror:
                a, c = image.shape[1]-c, image.shape[1]-a
            extensions.append((a, y, c, v))
    if len(extensions) != 1:
        return False
    template, edge = image[y:v, x:u], red[face]
    if mirror:
        image, template, edge = image[:, ::-1], template[:, ::-1], edge[:, ::-1]
    return _printed_extension(image, template, edge, extensions[0], pad)


def repeated_red_trim(image, box, score):
    """Dark repeated horizontal trim, with a brighter print entering at the bottom."""
    x, y, right, bottom = map(round, box)
    width, height = right-x, bottom-y
    if not (score < .3 and width >= 10 and 2*width <= height <= 4*width
            and height >= 30 and 0 <= x < right <= image.shape[1]
            and 0 <= y < bottom < image.shape[0]):
        return False
    image_roi = image[y:bottom+1, x:right]
    blue, green, red = cv2.split(image_roi.astype(np.int16))
    # Every interior stripe must be dim and just one pixel tall. Never
    # suppress a point source, a saturated lens or a bright upper aperture.
    central = image_roi[:-2, width//4:width-width//4]
    warm = (red-green >= 30) & (red-blue >= 24) & (red >= 100)
    if (central.max() >= 210 or np.median(central) > 88
            or (red[:-2][warm[:-2]] >= 155).any() or (red-green).max() >= 85):
        return False
    rows = np.flatnonzero(warm[:-2].sum(axis=1) >= 2)
    if (len(rows) < 3 or np.diff(rows).min() < 3 or np.ptp(rows) < height/2
            or (warm[:-3] & warm[1:-2]).any()):
        return False
    # The only bright colour has to extend beyond the last detector row.
    edge = warm[-2:] & (red[-2:] >= 195) & (blue[-2:] >= 100)
    return bool(edge[0].sum() >= width/5 and (edge[0] & edge[1]).any())


def paired_red_stack_pixel(r, g, b):
    """Return an additional red (row, column) only from two current lamp stacks."""
    # A distant horizontal top lens can shrink to a single pixel on its
    # companion head. Keep both colour and structural checks on this frame.
    top = (r >= 235) & (r-g >= 60) & (g < 190) & (b < 135)
    weak = top & (r < 242)
    if not weak.any() or top.sum() > 180:
        return None
    casing = ((r >= 225) & (g >= 190) & (g < 225) & (b < 115)
              & (r-g >= 10) & (r-g < 55))
    dark = (r < 105) & (g < 105) & (b < 105)
    # Cap, first divider, second divider, and both dark lower slots.
    complete = (top[1:-5] & casing[:-6] & casing[2:-4] & dark[3:-3]
                & casing[4:-2] & dark[5:-1])
    strong = complete & (r[1:-5] >= 245)
    pairs = strong[:, :-1] & strong[:, 1:]
    matches = []
    for i, col in np.argwhere(complete & weak[1:-5]):
        row = i+1
        if col < 1 or col+1 >= r.shape[1] or top[row, (col-1, col+1)].any():
            continue
        if not casing[row+5, col-1:col+2].any():
            continue
        for x in np.flatnonzero(pairs[i]):
            if not (1 <= x < r.shape[1]-2 and 20 <= abs(x+.5-col) <= 27):
                continue
            if top[row, (x-1, x+2)].any() or not casing[row+5, x:x+2].any():
                continue
            # Neither flank may contain a competing light in a lower slot.
            sides = np.s_[row+2:row+5:2, (x-1, x+2, col-1, col+1)]
            if (g[sides] >= 225).any() or ((r[sides] >= 235) & ~casing[sides]).any():
                continue
            matches.append((int(row), int(col)))
    return matches[0] if len(matches) == 1 else None


def _amber_border(hue, sat, val):
    """A thin reflective rim against darker paint at the edge of a tall crop."""
    # A clipped housing has a bright column and an adjacent darker one.
    # A bright spot elsewhere, or an extra coloured column, can be a lens.
    warm = (hue >= 18) & (hue <= 31)
    glint = warm & (sat >= 145) & (sat <= 210) & (val >= 225) & (val <= 250)
    paint = warm & (sat >= 165) & (val >= 130) & (val <= 180)
    active = (sat >= 145) & (val >= 100)
    if (val > 250).any() or ((sat < 45) & (val >= 240)).any():
        return False
    for edge, inner in ((0, 1), (-1, -2)):
        rows = np.flatnonzero(glint[:, inner])
        if (len(rows) < max(6, len(val)*.4) or rows[-1]-rows[0]+1 > len(rows)+1
                or np.ptp(val[rows, inner]) > 20):
            continue
        paired = paint[:, edge] & glint[:, inner]
        if (paired.sum() >= len(rows)-2 and np.ptp(val[paired, edge]) <= 25
                and active.sum() == len(rows)+paired.sum()):
            return True
    return False


def side_housing_strip(image, lamp, pair):
    """Check an implausible side diameter against the unpadded camera pixels."""
    if (image is None or lamp.shape not in ('unknown', 'digits') or lamp.color not in ('red', 'yellow')
            or not 0. < lamp.score < .35 or len(pair) != 2):
        return False
    x, y, right, bottom = map(round, lamp.box)
    h, w = bottom-y, right-x
    (left, a), (other, b) = sorted(pair)
    span = other-left
    if not (18 <= span <= 36 and abs(a-b) <= 2 and (right < left-span or x > other+span)
            and abs(y-min(a, b)) <= h/2 and lamp.size_px >= max(.8*h, 1.8*w)):
        return False
    if lamp.shape == 'digits':
        if not (lamp.color == 'yellow' and 5 <= w <= 9 and 1.7*w <= h <= 18
                and lamp.size_px >= h and lamp.score < .30):
            return False
        hsv = _channels(image, lamp.box)
        return hsv is not None and _amber_border(*hsv)
    if not (4 <= w <= 6 and max(7, 1.5*w) <= h <= 12):
        return False
    hsv = _channels(image, lamp.box)
    if hsv is None:
        return False
    hue, sat, val = hsv
    warm = (hue >= 14) & (hue <= 34)
    glint = warm & (sat >= 70) & (sat <= 180) & (val >= 202)
    paint = warm & (sat >= 210) & (val >= 110)
    # A compact red, amber or white aperture beside the two stripes
    # must still veto the exclusion. The outer rows can include sky.
    active = (sat >= 65) & (val >= 105)
    middle = slice(h//3, h-h//3)
    if ((active & ~(glint | paint)).any() or
            ((sat[middle, 1:-1] < 60) & (val[middle, 1:-1] >= 215)).any()):
        return False
    for adjacent in (glint[:, :-1] & paint[:, 1:], paint[:, :-1] & glint[:, 1:]):
        for col in range(1, w-2):
            rows = np.flatnonzero(adjacent[:, col])
            if (len(rows) < max(4, h/2) or rows[-1]-rows[0]+1 != len(rows)
                    or not adjacent[middle, col].all()):
                continue
            if active[:, :col].any() or active[:, col+2:].any():
                continue
            # A uniformly coloured vertical edge has no local intensity peak.
            if np.ptp(val[rows, col:col+2], axis=0).max() <= 30:
                return True
    return False


def diffuse_side_print(image, lamp):
    """A distant print can fill an entire side detection with non-luminous ink."""
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (7 <= w <= 10 and 2*w <= h <= 3*w and 2 <= x and u+2 <= image.shape[1]
            and 2 <= y and v+2 <= len(image) and .15 < lamp.score < .55):
        return False
    side = abs(x+u-image.shape[1])/image.shape[1]
    if side <= .3 or lamp.color not in ("red", "yellow"):
        return False
    hue, sat, val = _channels(image, (x-2, y-2, u+2, v+2))
    if lamp.color == "yellow":
        # A tall cool graphic with wide warm bands at both ends can
        # resemble an arrow. Even one coloured point in the middle
        # third of the graphic must retain its normal signal vote.
        if (lamp.score >= .25 or lamp.shape != "arrow_up" or h < 2.5*w
                or lamp.size_px < .65*h or val.max() >= 240
                or ((sat >= 140) & (val >= 140)).any()):
            return False
        third, margin = h//3, w//3
        middle = np.s_[2+third:2+h-third, 2+margin:2+w-margin]
        cool = (hue[middle] >= 90) & (hue[middle] <= 140) & (sat[middle] >= 10)
        warm = ((hue[2:-2, 3:-3] <= 26) & (sat[2:-2, 3:-3] >= 70)
                & (val[2:-2, 3:-3] >= 150))
        return bool(cool.mean() >= .85 and sat[middle].max() < 60
                    and val[middle].min() > 120 and val[middle].max() < 180
                    and warm[:third].mean() > .30 and warm[-third:].mean() > .55)
    if (side <= .5 or lamp.size_px < h
            or val.max() >= 245 or ((sat >= 125) & (val >= 210)).any()
            or ((sat >= 200) & (val >= 90)).any()
            or (((hue < 6) | (hue > 165)) & (sat >= 130) & (val >= 100)).any()):
        return False
    crop = np.s_[2:-2, 2:-2]
    if not _mixed_print(hue[crop], sat[crop], val[crop]):
        return False
    inside = np.s_[3:-3, 3:-3]
    pigment = (hue[inside] < 24) & (sat[inside] > 45)
    return bool(val[inside].min() >= 130 and val[inside].max() < 210
                and pigment.mean() >= .90 and pigment.any(axis=1).all()
                and ((hue[inside] < 12) & (sat[inside] > 80)).mean() >= .35
                and (pigment & (hue[inside] >= 12)).mean() >= .20)


def duplicate_lower_box(image, lamp, core):
    """An oversized box enclosing a lower lens and its painted surround."""
    if (lamp.color != 'yellow' or lamp.shape != 'unknown'
            or not 0. < lamp.score < .25 or not lamp.relevant):
        return False
    left, top, right, bottom = map(round, lamp.box)
    w, h = right-left, bottom-top
    cx, cy = core
    x, y = int(cx), int(cy)
    if not (5 <= w <= 8 and 2*w <= h <= 3*w and lamp.size_px >= h
            and 0 < left < right < image.shape[1] and 0 < top < bottom < len(image)
            and cx == x and cy == y+.5 and abs(x-(left+right)/2) <= .5
            and y-top >= 6 and bottom-y >= 5 and abs(cy-(top+bottom)/2) <= 1.5):
        return False
    b, g, r = cv2.split(image[top:bottom, left:right].astype(np.int16))
    row, col = y-top, x-left
    green = (g >= 241) & (g-r >= 23) & (r > 130) & (b > 95) & (b < 221)
    if green.sum() != 2 or not green[row, col-1:col+1].all():
        return False
    paint = (r >= 228) & (g >= 190) & (g < 229) & (r > g+10) & (g-b >= 65)
    # No separate warm, white, or dim saturated spot outside the casing.
    area = np.zeros_like(paint)
    area[row-6:row+2, col-2:col+2] = True
    if (((r >= 135) & (r-g >= 55) & (g < 175)).any()
            or ((r >= 230) & ~green & ~(area & paint)).any()
            or ((g >= 230) & ~green).any() or (paint & ~area).any()):
        return False
    # The active columns must show two dim slots between the
    # continuous side stripe, the divider and the base of the lamp.
    if not (paint[row-1, col-1:col+1].all() and paint[row+1, col-1:col+1].all()):
        return False
    for direction in (-1, 1):
        inner = col-1 if direction == -1 else col
        outer = inner+direction
        slot = np.s_[row-4:row-1, inner]
        dark = np.maximum.reduce([r[slot], g[slot], b[slot]])
        if (paint[row-5:row+2, outer].all() and dark.max() < 125 and dark[1] < 75
                and not paint[row-5:row-1, inner].any()
                and paint[row-4:row-1, inner-direction].all()):
            return True
    return False


def side_paint_without_red(image, lamp, pair):
    """Check a faint colour vote against an uninterrupted yellow casing."""
    if (lamp.color != 'red' or lamp.shape != 'unknown' or lamp.size_px > 1.
            or not 0. < lamp.score < .50 or len(pair) != 2):
        return False
    (left, a), (right, b) = sorted(pair)
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (20 <= right-left <= 40 and abs(a-b) <= 2
            and max(x-right, left-u) > 1.9*(right-left)
            and 4 <= w <= 6 and 8 <= h <= 14 and 1.7*w <= h <= 3*w
            and 2 <= x and u+2 <= image.shape[1] and 2 <= y and v+2 <= len(image)):
        return False
    # The classifier sees a padded crop. Even a single distinct red
    # pixel in the padding must keep its veto.
    patch = image[y-2:v+2, x-2:u+2]
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    red = ((hue < 12) | (hue >= 165)) & (sat >= 60) & (value >= 85)
    # Pale edge reflections have little chroma. They must not explain
    # any pixel inside the lens columns or any saturated red outside.
    if (red[2:-2, 3:-3].any() or (red & ((sat >= 80) | (value >= 230))).any()
            or red.sum() > 1):
        return False
    if ((value >= 245) & (sat < 80))[2:-2, 2:-2].any():
        return False
    paint = (hue >= 18) & (hue <= 31) & (sat >= 185) & (value >= 205)
    face = paint[2:-2, 2:-2]
    col = int(face.sum(axis=0).argmax())
    rows = np.flatnonzero(face[:, col])
    if (not 0 < col < w-1 or len(rows) < .80*h or np.ptp(rows)+1 != len(rows)
            or np.ptp(value[rows+2, col+2]) > 38
            or np.ptp(hue[rows+2, col+2]) > 7):
        return False
    # No second luminous region may sit alongside the strip.
    hot = (value[2:-2, 2:-2] >= 245) & (sat[2:-2, 2:-2] >= 100)
    hot[:, col] = False
    # A reflection may touch the painted edge directly. Do not remove
    # an isolated or differently coloured aperture.
    adjacent = np.zeros_like(hot)
    adjacent[:, [col-1, col+1]] = face[:, col, None]
    reflection = adjacent & (np.abs(hue[2:-2, 2:-2].astype(np.int16)
                                   - hue[2:-2, col+2:col+3]) <= 2)
    return bool(hot.sum() <= 1 and not (hot & ~reflection).any())


def diffuse_amber_edge(image, lamp):
    """A colour vote with no measurable aperture. Keep the stop vote."""
    if lamp.color != 'yellow' or lamp.shape != 'unknown' or not 0. < lamp.score < .55:
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    horizontal = 2*h <= w <= 2.5*h and h >= 10 and 0 < lamp.size_px <= h/4
    vertical = lamp.score < .3 and 6 <= w <= 10 and 1.5*w <= h <= 2*w and lamp.size_px >= h
    narrow = lamp.score < .3 and 5 <= w <= 8 and 2*w < h <= 3*w and lamp.size_px >= h-1
    if not (vertical or horizontal or narrow) or not (2 <= x < u <= image.shape[1]-2 and 2 <= y < v <= len(image)-2):
        return False
    hue, sat, val = _channels(image, lamp.box)
    if narrow:
        # A dim vertical streak under a cool header can fill a detector
        # box without defining a disc. Keep the raw yellow, including
        # every repeated vote. Only its apparent diameter is unresolved.
        mid = slice(h//3, h-h//3)
        if (image[y-2:v+2, x-2:u+2].max() >= 200 or val.max() >= 175
                or val[mid, (0, -1)].max() >= 105 or (sat[val >= 100] >= 205).any()
                or ((val >= 110) & (sat >= 100) & ((hue < 8) | (hue > 36))).any()
                or not ((hue[:2, 1:-1] >= 95) & (hue[:2, 1:-1] <= 150)
                        & (val[:2, 1:-1] < 125)).all()):
            return False
        warm = (hue >= 10) & (hue <= 35) & (sat >= 45) & (val >= 100)
        stripe = warm[mid.start:mid.stop+1, 1:-1].all(axis=0)
        return bool((stripe[1:] & stripe[:-1]).any()
                    and (sat[mid, 1:-1] < 100).any(axis=1).all()
                    and not _dim_aperture(hue, sat, val))
    if (val < 70).mean() < .5:
        return False
    if horizontal:
        # Sunlight on the reflector forms a single neutral scanline above
        # a broad pale patch. Keep isolated, saturated and clipped sources.
        if val.max() >= 250 or ((sat >= 75) & (val >= 75)).any():
            return False
        white = val[1:-1] >= 210
        rows, cols = np.nonzero(white)
        if (len(rows) < max(5, w//7) or np.ptp(rows) or np.ptp(cols)+1 != len(cols)
                or not h//4 <= rows[0]+1 < h//2 or sat[1:-1][white].max() >= 45):
            return False
        below = val[rows[0]+2:rows[0]+5, cols]
        return bool((below >= 150).mean() >= .8 and (below < 210).all()
                    and (val[rows[0], cols] < 145).all())
    # A warm edge recedes away from the dark centre as it crosses the
    # housing. Require continuous support on the same side, no independent
    # middle spot and a dark strip on the opposite side.
    mid = slice(h//3, h-h//3)
    warm = (hue >= 12) & (hue <= 35) & (sat >= 50) & (val >= 110)
    if (val[mid].max() >= 205 or val[mid, w//2].max() >= 75
            or ((val >= 80) & (sat >= 180)).any() or (val[:-1] >= 210).any()
            or ((val >= 110) & (sat >= 95) & ~warm).any()):
        return False
    # Exclude only pale, dim bleed at the opposite border from the edge fit.
    for col in (0, -1):
        warm[:, col] &= (sat[:, col] >= 60) | (val[:, col] >= 150)
    for band, values in ((warm, val), (warm[:, ::-1], val[:, ::-1])):
        strip = band[:mid.stop]
        edge = np.argmax(strip, axis=1)
        if (strip[:, -1].all() and edge[0] == w//2 and edge[-1] == w-1
                and (strip.sum(axis=1) == w-edge).all()
                and np.isin(np.diff(edge), (0, 1)).all()
                and (values[mid, 1:w//2+1] < 75).all()
                and (values[mid, 1:-1] < 75).mean() >= .75):
            return True
    return False


def unresolved_amber_border(image, lamp, pad):
    """A full-height border with no central lens cannot establish a round shape."""
    if (lamp.color != 'yellow' or lamp.shape != 'round' or not 0. < lamp.score < .25
            or pad < 1):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if not (8 <= w <= 12 and 1.5*w <= h <= 2*w and lamp.size_px >= h+2*pad
            and 0 <= x < right <= image.shape[1] and 0 <= y and bottom+w//2 <= len(image)):
        return False
    hue, sat, value = _channels(image, (x, y, right, bottom+w//2))
    middle = np.s_[h//3:h-h//3, w//4:w-w//4]
    # Require a pale centre, no local aperture and a bright stripe down
    # one side that continues on the same column well beyond the box.
    if (value.max() >= 245 or sat.max() >= 190 or value.min() < 65
            or ((sat >= 100) & (value >= 120) & ((hue < 8) | (hue > 35))).any()
            or value[middle].max() >= 210 or np.median(sat[middle]) >= 80
            or ((sat[middle] >= 135) & (value[middle] >= 130)).any()
            or _has_lens(hue[:h], sat[:h], value[:h])):
        return False
    ink = (hue >= 12) & (hue <= 32) & (sat >= 60) & (value >= 185)
    return bool(ink[:, (0, -1)].all(axis=0).any() and ink[h:].mean() >= .60
                and value[h:].min() >= 155)


def separated_yellow_rims(image, lamp):
    """Two isolated paint strokes separated by an unlit central slot."""
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (lamp.color == "yellow" and lamp.shape == "unknown"
            and 0. < lamp.score < .25 and 3 <= w <= 6 and 6 <= h <= 10
            and 1.5*w <= h <= 2.5*w and .75*h <= lamp.size_px <= h+2
            and 0 < x < u < image.shape[1] and 0 < y < v < len(image)):
        return False
    b, g, r = cv2.split(image[y-1:v+1, x-1:u+1].astype(np.int16))
    if ((r >= 160) & (r-g >= 50) & (g < 175)).any() or (g >= 235).any():
        return False
    paint = (r > 210) & (g >= 180) & (r > g) & (g-b >= 65)
    rows = np.flatnonzero(paint.any(axis=1))
    if (len(rows) != 4 or not np.array_equal(np.diff(rows), [1, 2, 1])
            or rows[0] < 1 or rows[-1] > h):
        return False
    middle = rows[1]+1
    stripe = paint[rows].all(axis=0)
    if (stripe.sum() != 1 or not stripe[2:-2].any()
            or (paint[rows].sum(axis=1) > 2).any()):
        return False
    # A distinct red, amber, white or green source between the two
    # strokes must retain the ordinary start veto.
    return bool(r[middle].max() < 220 and g[middle].max() < 200
                and (r[middle]-g[middle]).max() < 45
                and (g[middle]-b[middle]).max() < 45
                and (r[middle, 2:-2] < 110).any())


def side_casing(image, lamp):
    """A tall, oblique strip on a distant flank, outside the forward pair."""
    x, y, u, v = map(round, lamp.box)
    h, w = v-y, u-x
    if not (lamp.color == "yellow" and 6 <= w and 2*w <= h
            and (h < lamp.size_px or (lamp.size_px == 0 and lamp.shape == 'unknown'))):
        return False
    hsv = _channels(image, lamp.box)
    if hsv is None:
        return False
    hue, sat, value = hsv
    if ((sat >= 150) & (value > 145) & ((hue < 12) | (hue > 165))).any():
        return False
    paint = (sat >= 180) & (value >= 190) & (hue >= 15) & (hue <= 32)
    # The paint runs past all three apertures on the same edge. There
    # must be a dark slot next to it in both the middle and bottom bands.
    if x < image.shape[1]/2:
        paint, value = paint[:, ::-1], value[:, ::-1]
    spine = paint[:, w//2:].any(axis=1)
    slots = value[:, :w//2+1] < 90
    if lamp.size_px == 0 and (spine.mean() < .7 or paint.sum(axis=0).max() < .7*h
                              or (value[:, -3:] < 90).sum(axis=0).max() < .65*h):
        return False
    return bool(spine.mean() >= .5 and paint[:, w//2:].sum(axis=0).max() >= .45*h
                and slots[h//3:2*h//3].any() and slots[2*h//3:].any())


def unlit_side_candidate(image, lamp, pair):
    """Reject a weak background box only beside a verified two-head switch."""
    if (lamp.color != 'yellow' or not lamp.relevant or not 0. < lamp.score < .30
            or lamp.shape not in ('arrow_left', 'arrow_right', 'unknown')):
        return False
    (left, a), (right, b) = sorted(pair)
    span = right-left
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    separation = max(left-u, x-right)
    if (not 20 <= span <= 42 or separation < .35*span or w < 9
            or not 1.5*w <= h <= 3*w or h < .7*span):
        return False
    hsv = _channels(image, lamp.box)
    if hsv is None or _has_lens(*hsv) or _dim_aperture(*hsv):
        return False
    hue, sat, value = hsv
    # A single saturated point, even if too small for contour analysis,
    # must survive the check. Only analyse the unpadded detector footprint.
    if ((sat >= 145) & (value >= 120)).any() or value.max() >= 245:
        return False
    if lamp.shape == 'unknown':
        # Large, flat signs high above and well outside the paired heads.
        return bool(lamp.size_px == 0 and separation > 3*span and v < min(a, b)-.25*span
                    and h >= .9*span and (value >= 150).mean() > .75
                    and not ((sat >= 110) & (value >= 110) & ((hue < 6) | (hue > 40))).any())
    # A dark opening beside the lights with no lit directional aperture.
    return bool(y < min(a, b) <= v and lamp.size_px >= .5*h and value.max() < 225
                and (value < 90).mean() >= .55 and not ((sat >= 120) & (value >= 125)).any())


def side_amber_reflection(image, lamp, pair):
    """Only inspect a secondary yellow candidate after both front lenses are resolved."""
    if (image is None or lamp.color != 'yellow' or lamp.shape not in ('unknown', 'digits', 'arrow')
            or not 0. < lamp.score < .35 or len(pair) != 2):
        return False
    (left, a), (other, b) = sorted(pair)
    span = other-left
    x, y, right, bottom = map(round, lamp.box)
    h, w = bottom-y, right-x
    if not (18 <= span <= 42 and abs(a-b) <= 3 and (right < left-span or x > other+span)
            and 6 <= w <= 9 and 2*w <= h <= 20 and lamp.size_px >= h
            and y <= (a+b)/2 <= bottom+2):
        return False
    hsv = _channels(image, lamp.box)
    if hsv is None:
        return False
    hue, sat, val = hsv
    # A slim painted edge and its paler reflection share a vertical extent.
    # A separate saturated point, however dim, may be an unresolved lens.
    paint = (hue >= 23) & (hue <= 29) & (sat >= 185) & (val >= 200)
    glint = (hue >= 18) & (hue <= 25) & (sat >= 90) & (sat < 150) & (val >= 225)
    # Require a pale interior without a dark aperture. Only the outer
    # border can include black background with unstable chromaticity.
    face = np.s_[1:-1, 1:-1]
    if (val[face].min() < 145 or ((sat >= 150) & (val >= 40) & ~paint).any()
            or ((sat[face] >= 80) & (val[face] < 160)).any()
            or ((sat[face] >= 100) & ((hue[face] <= 5) | (hue[face] >= 35))).any()):
        return False
    for edge, inner in ((1, 2), (w-2, w-3)):
        rows = np.flatnonzero(paint[:, edge])
        if (len(rows) < max(6, .4*h) or len(rows) != paint.sum()
                or glint[rows, inner].sum() < len(rows)-2
                or np.ptp(hue[rows, edge]) > 3):
            continue
        # Allow one interruption only if an occluding band crosses the
        # entire crop. A break confined to the stripe is ambiguous.
        gaps = np.flatnonzero(~paint[rows[0]:rows[-1]+1, edge]) + rows[0]
        if len(gaps) > 1 or (len(gaps) and val[gaps].max() >= 180):
            continue
        bright = (val >= 225) & ~paint
        bright[rows, inner] &= ~glint[rows, inner]
        # At the tip the reflection can fade into pale paint. It must
        # be dimmer and less saturated than the preceding striped rows.
        end = rows[-1]
        if (end >= h-2 and val[end, edge] < 220 and 35 <= sat[end, inner] < 60
                and val[end, inner] < val[rows[:-1], edge].min()):
            bright[end, inner] = False
        if not bright[face].any() and not (bright & (val >= 245)).any():
            return True
    return False


def _distinct_amber_lens(image, box):
    hsv = _channels(image, box)
    return hsv is not None and _has_lens(*hsv)


def _small_amber_print(image, box):
    hsv = _channels(image, box)
    return hsv is not None and _small_print(*hsv)


def _yellow_housing(image, box):
    hsv = _channels(image, box)
    return hsv is not None and _housing(*hsv)


def _cropped_amber_print(hue, sat, value, w, h, pad):
    """A short crop of a longer graphic needs paint across both ends."""
    face = np.s_[w:w+h, pad:-pad]
    if (value[w-pad:].max() >= 215 or _has_lens(hue[face], sat[face], value[face])
            or ((sat >= 100) & (value >= 120) & ((hue < 5) | (hue > 36)))[w-pad:].any()):
        return False
    # Do not erase a small saturated aperture inside the graphic. A sparse
    # vertical stroke crossing most of the centre third can be pigment.
    vivid = (sat[face] >= 210) & (value[face] >= 120)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(vivid.astype(np.uint8))
    for label in np.unique(labels[h//3:h-h//3, w//4:w-w//4]):
        if label:
            _, _, width, height, area = stats[label]
            if height < max(h//3, 2*width) or area >= .5*width*height:
                return False
    ink = (hue >= 10) & (hue <= 35) & (sat >= 90) & (value >= 160)
    body = ink[face][:-1]
    # A continuation beyond the box and a matching broad band at the
    # base distinguish a cropped print from an isolated yellow aperture.
    band = max(3, w//4)
    above = ink[:w, pad:-pad].mean(axis=1) >= .80
    if (np.convolve(above, np.ones(band, int), 'valid').max() < band
            or body[-band:].mean() < .8 or body.mean() < .6):
        return False
    stripe = body.all(axis=0)
    stripe[:w//5] = stripe[w-w//5:] = False
    if np.convolve(stripe, np.ones(band, int), 'valid').max() < band:
        return False
    # The stripe traverses every lamp position without a local highlight.
    # Require contrasting graphics on both sides, not a uniform casing.
    v = value[face][:-1]
    return bool(np.ptp(v[:, stripe]) <= 36 and v.max() <= np.median(v[:, stripe])+20
                and (v[:, :w//3] < 85).sum() >= w//2 and (v[:, w-w//3:] < 85).sum() >= w//2)


def _full_height_graphic(hue, sat, val):
    """A dark cropped border can bias the usual lens background estimate."""
    h, w = hue.shape
    if (not _diffuse_amber_panel(hue, sat, val) or _dim_aperture(hue, sat, val)
            or val.max() >= 240):
        return False
    # Compare the face to both ends of the same face, excluding the two
    # border columns. The middle must not contain a separate colour or peak.
    hue, sat, val = (a[:, 1:-1] for a in (hue, sat, val))
    ink = (hue >= 10) & (hue <= 35) & (sat >= 60) & (val >= 105)
    if (ink.mean() < 2/3 or (ink.sum(axis=0) >= .75*h).sum() < (w-2)//2
            or (val < 90).sum() < w or ((val >= 205) & (sat < 65)).any()
            or ((sat >= 100) & (val >= 120) & ((hue < 5) | (hue > 36) | (sat >= 230))).any()):
        return False
    third = h//3
    middle = val[third:-third]
    ends = [val[:third], val[-third:]]
    peaks = [np.percentile(end, 95) for end in ends]
    # A dark graphic on one side can bisect a bright band. Compare
    # peaks on the coloured face, never to shadows outside the crop.
    levels = [np.median(end) for end in ends]
    if (min(levels) < 135 or min(peaks) < 180 or middle.max() >= 225
            or middle.max() > max(peaks)+15 or middle.max() > min(peaks)+30):
        return False
    if np.median(middle) <= max(levels)+22:
        return True
    # A crop of a painted face may include a dark seam at both ends.
    # Compare like-coloured pixels only if the pigment is continuous
    # across all thirds and each has an independent dark interruption.
    sections = (slice(None, third), slice(third, -third), slice(-third, None))
    continuous = ink.mean(axis=0) >= .85
    if (not (continuous[:-1] & continuous[1:]).any()
            or (sat[third:-third] >= 220).any()
            or ((sat[third:-third] >= 210) & (middle >= 200)).any()
            or any(ink[s].mean() < .75 or (val[s] < 100).sum() < w//2 for s in sections)):
        return False
    levels = [np.median(val[s][ink[s]]) for s in sections]
    return bool(max(levels)-min(levels) <= 16 and min(levels) >= 165)


class PrintReference:
    """Recheck an oversized arrow against a fresh, independently unlit face.

    The detector can include a dark hem on one exposure. The background
    estimate then drops even though the middle of the print did not light
    up. Never move the reference to a frame classified using the reference.
    """
    def __init__(self, box, chip, stamp, verified):
        self.box = box
        self.chip = chip.copy()
        self.stamp = stamp
        self.verified = verified

    @staticmethod
    def _crop(image, lamp, pad):
        if (image is None or not lamp.relevant or not 0. < lamp.score < .55 or pad < 1
                or not np.isfinite(lamp.box).all()):
            return None
        return PrintReference.face_crop(image, lamp.box, pad)

    @staticmethod
    def face_crop(image, bounds, pad):
        x, y, r, b = box = tuple(map(round, bounds))
        w, h = r-x, b-y
        if not (8 <= w <= 24 and 1.75*w <= h <= 3*w and abs(x+r-image.shape[1]) > .12*image.shape[1]
                and min(x, y, image.shape[1]-r, len(image)-b) >= pad):
            return None
        chip = image[y-pad:b+pad, x-pad:r+pad]
        hue, sat, value = cv2.split(cv2.cvtColor(chip, cv2.COLOR_BGR2HSV))
        if (value.max() >= 235 or ((value >= 215) & (sat < 65)).any()
                or ((sat >= 95) & (value >= 155) & ((hue < 5) | (hue > 36))).any()
                or ((sat >= 225) & (value >= 155)).any()):
            return None
        face = tuple(a[pad:-pad, pad:-pad] for a in (hue, sat, value))
        if not _diffuse_amber_panel(*face) or _dim_aperture(*face):
            return None
        mid = np.s_[h//3:h-h//3, 1:-1]
        h0, s0, v0 = face
        if (v0[mid].max() >= 225 or ((s0[mid] >= 220) & (v0[mid] >= 120)).any()
                or ((s0[mid] >= 100) & (v0[mid] >= 130) & ((h0[mid] < 5) | (h0[mid] > 36))).any()):
            return None
        return box, chip, face

    def _same_face(self, box, chip):
        x, y, r, b = box
        a, top, c, end = self.box
        if (a, top, c) != (x, y, r) or not end <= b <= end+1:
            return False
        current = chip[:len(self.chip)]
        return bool(current.shape == self.chip.shape and np.max(cv2.absdiff(current, self.chip)) <= 20
                    and cv2.matchTemplate(current, self.chip, cv2.TM_CCOEFF_NORMED)[0, 0] >= .99)

    @classmethod
    def refresh_unlit(cls, image, lamp, t, pad, prior):
        """Keep the strongest independent view. A weak match never resets its clock."""
        if lamp.color != 'off' or not np.isfinite(t):
            return None
        crop = cls._crop(image, lamp, pad)
        if crop is None:
            return None
        box, chip, face = crop
        graphic = _full_height_graphic(*face)
        if (prior is not None and prior.verified and 0. < t-prior.stamp <= .75
                and prior._same_face(box, chip)):
            if not lamp.surface_verified:
                return prior
            # Both the current classifier and the original template agree.
            # Keep the fixed pixels if the graphic test is inconclusive.
            if not graphic:
                return cls(prior.box, prior.chip, t, True)
        return cls(box, chip, t, lamp.surface_verified) if graphic else None

    def matches(self, image, lamp, t, pad, neighbour):
        if (lamp.color != 'yellow' or lamp.shape != 'arrow' or not 0. < t-self.stamp <= .75
                or lamp.size_px < round(lamp.box[3])-round(lamp.box[1])+2*pad):
            return False
        crop = self._crop(image, lamp, pad)
        if crop is None:
            return False
        box, chip, face = crop
        if max(abs(a-b) for a, b in zip(box, self.box)) > 1:
            return False
        x, y, r, b = box
        if neighbour is not None:
            a, top, c, end = neighbour
            if (not 0. <= max(x-c, a-r) <= (r-x)/2 or abs(top-y) > pad or abs(end-b) > pad
                    or possible_lens(image, neighbour, pad)):
                return False
        if self.verified and lamp.score < .4 and neighbour is None:
            # Compare the full padded crop, including a possible extra row.
            # Reject even a small new highlight. Do not shift to improve fit.
            return self._same_face(box, chip)
        # In motion require two complete independent surface measurements,
        # a second unlit detection and stable colour in all three slots.
        if (box != self.box or neighbour is None or t-self.stamp > .35
                or not _full_height_graphic(*face)):
            return False
        before, now = (a[pad:-pad, pad:-pad] for a in (self.chip, chip))
        if not cv2.matchTemplate(now, before, cv2.TM_CCOEFF_NORMED)[0, 0] >= .85:
            return False
        thirds = [np.array_split(a[:, 2:-2], 3) for a in (before, now)]
        for old, new in zip(*thirds):
            if np.max(np.abs(new.mean(axis=(0, 1))-old.mean(axis=(0, 1)))) > 15.:
                return False
        return True


class FixedPrint:
    """Check detector rounding against a stationary, independently observed print.

    A dark extra hem can lower the lens background estimate. Keep the first
    footprint fixed. Only real detections confirm it, never an empty frame.
    Recheck the pixels between detections, without propagating any phase.
    """
    def __init__(self, image, box, t, pad):
        self.box, self.stamp, self.count = box, t, 1
        x, y, u, v = box
        self.sample = image[y-pad-1:v+pad+1, x-pad-1:u+pad+1].copy()

    @staticmethod
    def _graphic(image, box, pad):
        crop = PrintReference.face_crop(image, box, pad)
        return (crop is not None and _full_height_graphic(*crop[2])
                and not _has_lens(*crop[2]) and not _dim_aperture(*crop[2]))

    @classmethod
    def observe(cls, image, detections, t, pad, previous):
        if image is None or pad < 1 or not np.isfinite(t) or len(detections) > 2:
            return None
        weak = sorted(detections, key=lambda ob: -ob.score)
        if any(not .1 <= ob.score < .2 or not np.isfinite(ob.box).all() for ob in weak):
            return None
        if len(weak) == 2 and possible_lens(image, weak[1].box, pad):
            return None
        box = tuple(map(round, weak[0].box)) if weak else None
        if previous is not None and 0. < t-previous.stamp <= 2.:
            if box is None or max(abs(a-b) for a, b in zip(previous.box, box)) <= 1:
                if not previous._stable(image, pad):
                    return None
                if box == previous.box and cls._graphic(image, box, pad):
                    # Only an independent new detection and full measurement
                    # at exactly the same coordinates may refresh the clock.
                    current = cls(image, box, t, pad)
                    current.count = previous.count + 1
                    return current
                return previous
        if box is not None:
            x, y, u, v = box
            if (min(x, y, image.shape[1]-u, len(image)-v) > pad
                    and cls._graphic(image, box, pad)):
                return cls(image, box, t, pad)
        return None

    def _stable(self, image, pad):
        x, y, u, v = self.box
        if min(x, y, image.shape[1]-u, len(image)-v) <= pad:
            return False
        sample = image[y-pad-1:v+pad+1, x-pad-1:u+pad+1]
        if (sample.shape != self.sample.shape
                or not cv2.matchTemplate(sample, self.sample, cv2.TM_CCOEFF_NORMED)[0, 0] >= .85):
            return False
        hue, sat, value = cv2.split(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV))
        return bool(value.max() < 235 and not ((value >= 215) & (sat < 65)).any()
                    and not ((value >= 145) & (sat >= 95)
                             & ((hue < 5) | (hue > 36) | (sat >= 220))).any())

    def matches(self, image, lamp, t, pad):
        if (self.count < 2 or not 0. < t-self.stamp <= 2. or not lamp.relevant
                or lamp.color != 'yellow' or lamp.shape != 'arrow' or not .2 <= lamp.score < .3):
            return False
        x, y, u, v = box = tuple(map(round, lamp.box))
        # Only a one-pixel outward rounding is eligible. Never search for
        # a smaller crop to fit the graphic or discard a shifted light.
        a, top, r, bottom = self.box
        growth = (a-x, top-y, u-r, v-bottom)
        if (max(growth) != 1 or min(growth) < 0 or sum(growth) > 2
                or lamp.size_px < v-y+2*pad or not self._stable(image, pad)
                or not self._graphic(image, self.box, pad)):
            return False
        hue, sat, value = _channels(image, box)
        if _dim_aperture(hue, sat, value) or not _diffuse_amber_panel(hue, sat, value):
            return False
        # Keep a new bright or chromatic point anywhere in the padded
        # classifier footprint. Compare with the same local neighbourhood
        # of the original exposure, including the newly enclosed margins.
        dr, dc = 1-top+y, 1-a+x
        rect = np.s_[dr:dr+v-y+2*pad, dc:dc+u-x+2*pad]
        current = image[y-pad:v+pad, x-pad:u+pad]
        ceiling = cv2.dilate(self.sample, np.ones((3, 3), np.uint8))[rect]
        h, s, val = cv2.split(cv2.cvtColor(current, cv2.COLOR_BGR2HSV))
        change = cv2.subtract(current, ceiling).max(axis=2)
        if (change[pad:-pad, pad:-pad].max() > 15 or ((change > 15) & (val >= 140) & (s >= 95)).any()):
            return False
        # Dark saturated trim is allowed only if it was already present
        # at this exact pixel. Reject new dim red/green/amber cores.
        old_h, old_s, old_v = cv2.split(cv2.cvtColor(self.sample[rect], cv2.COLOR_BGR2HSV))
        vivid = (val >= 120) & (s >= 215)
        if vivid[pad:-pad, pad:-pad][:, 2:-2].any():
            return False
        delta = np.abs(h.astype(int)-old_h)
        return not (vivid & ((old_s < 220) | (old_v < 90) | (np.minimum(delta, 180-delta) > 8))).any()


class GraphicTrack:
    """Two directly classified surfaces can corroborate one ambiguous exposure.

    Follow only a rigid detector crop. Never feed a decision made with
    historical evidence back into the sequence as an independent sample.
    """
    def __init__(self, box, face, count):
        self.box, self.face, self.count = box, face.copy(), count

    @classmethod
    def observe(cls, image, lamp, pad, previous, direct):
        if (lamp.color != 'yellow' or lamp.shape not in ('arrow', 'arrow_left', 'arrow_right')
                or not lamp.relevant or not 0. < lamp.score < .5 or pad < 1):
            return None, False
        x, y, u, v = box = tuple(map(round, lamp.box))
        w, h = u-x, v-y
        if not (8 <= w <= 12 and max(18, 1.75*w) <= h <= 3*w and lamp.size_px >= h+pad
                and min(x, y, image.shape[1]-u, len(image)-v) >= pad):
            return None, False
        face = image[y:v, x:u]
        padded = _channels(image, (x-pad, y-pad, u+pad, v+pad))
        hue, sat, value = padded
        if (value.max() >= 235 or ((value >= 210) & (sat < 65)).any()
                or ((sat >= 95) & (value >= 140) & ((hue < 5) | (hue > 36))).any()
                or ((sat >= 225) & (value >= 155)).any()):
            return None, False
        matched = (previous is not None and previous.face.shape == face.shape
                   and max(abs(a-b) for a, b in zip(previous.box, box)) <= 1
                   and cv2.matchTemplate(previous.face, face, cv2.TM_CCOEFF_NORMED)[0, 0] >= .82)
        if direct:
            return cls(box, face, 2 if matched else 1), False
        if (not matched or previous.count < 2 or lamp.shape != 'arrow' or lamp.score >= .35
                or lamp.size_px < h+2*pad or not _continuous_amber_ink(*padded, pad, paired=True)):
            return None, False
        # Require a vertical stroke on the rim. A single saturated point
        # anywhere in the crop, including the margin, is not a seam.
        rows, cols = np.nonzero((sat >= 225) & (value >= 120))
        if (len(rows) < 2 or cols[0] not in (pad, w+pad-1) or not (cols == cols[0]).all()
                or rows[0] < pad or rows[-1] >= pad+h or not (np.diff(rows) == 1).all()
                or not ((hue[rows, cols] >= 10) & (hue[rows, cols] <= 32)).all()):
            return None, False
        # A change of colour or a new luminous aperture overrides the
        # continuous strokes. Measure both channels over the entire face.
        change = face.astype(np.int16)-previous.face
        bright = face[..., 2] >= 165
        if (not bright.any() or change[bright, 1:].max() > 30
                or (change[..., 2]-change[..., 1])[bright].max() > 30):
            return None, False
        return None, True


class AmberPanel:
    """Re-inspect a single oversized amber contour against a fixed crop.

    The first observation is still a stop vote. Do not follow a moving
    template, count a missing box as evidence or estimate any lamp phase.
    """
    def __init__(self, image, box, stamp, pad):
        self.stamp, self.box = stamp, tuple(map(round, box))
        x, y, u, v = self.box
        self.template = image[y:v, x:u].copy()
        self.original = image[y-pad:v+pad, x-pad:u+pad].copy()
        self.graphic_seen = False

    @classmethod
    def capture(cls, image, lamp, stamp, pad):
        if (image is None or pad < 1 or lamp.color != 'yellow' or lamp.shape != 'arrow' or not lamp.relevant
                or not 0. < lamp.score < .35 or not np.isfinite(stamp)):
            return None
        x, y, u, v = map(round, lamp.box)
        if not (8 <= u-x <= 32 and 1.75*(u-x) <= v-y <= 3*(u-x) and lamp.size_px >= v-y+pad
                and min(x, y, image.shape[1]-u, len(image)-v) >= 2*pad):
            return None
        face = _channels(image, lamp.box)
        if (face[2].max() >= 235 or not _diffuse_amber_panel(*face)
                or np.std(face[2]) < 25.):
            return None
        return cls(image, lamp.box, stamp, pad)

    def _fixed_graphic(self, image, detected, lamp, pad):
        # Re-measure the whole detector crop and the original padded area.
        # Rounding the lower hem by one row must not hide a new light.
        x, y, u, v = self.box
        a, top, r, b = map(round, detected.box)
        if (a, top, r) != (x, y, u) or abs(v-b) > 1:
            return False
        current = image[y-pad:v+pad, x-pad:u+pad]
        if (current.shape != self.original.shape or cv2.absdiff(current, self.original).max() > 20
                or not cv2.matchTemplate(current, self.original, cv2.TM_CCOEFF_NORMED)[0, 0] >= .99):
            return False
        crop = PrintReference.face_crop(image, detected.box, pad)
        if crop is None:
            return False
        hue, sat, value = crop[2]
        if ((sat >= 230) & (value >= 120))[:, 1:-1].any():
            return False
        if _full_height_graphic(hue, sat, value):
            self.graphic_seen = True
            return True
        return bool(self.graphic_seen and lamp is not None and lamp.color == 'off' and lamp.surface_verified)

    def check(self, image, lamps, detections, pad):
        """Return None to abandon the review, False to restart its streak."""
        x, y, u, v = self.box
        if (image is None or pad < 1 or min(x, y, image.shape[1]-u, len(image)-v) < 2*pad
                or len(lamps) > 1 or len(detections) != 1):
            return None
        # Even below the colour-vote threshold there must be a current
        # detection of the same panel. Never coast on the template alone.
        detected = detections[0]
        if (not .10 <= detected.score < .35 or not np.isfinite(detected.box).all()
                or any(abs(a-b) > pad for a, b in zip(self.box, detected.box))):
            return None
        if lamps:
            lamp = lamps[0]
            countdown = (lamp.color == 'yellow' and lamp.shape == 'digits'
                         and lamp.size_px >= lamp.box[3]-lamp.box[1])
            if (not lamp.relevant or lamp.score >= .35 or not (lamp.color == 'off' or countdown)
                    or any(abs(a-b) > pad for a, b in zip(self.box, lamp.box))):
                return None
        match = cv2.matchTemplate(image[y-pad:v+pad, x-pad:u+pad], self.template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (i, j) = cv2.minMaxLoc(match)
        if not peak >= .75 or max(abs(i-pad), abs(j-pad)) >= pad:
            return None
        hsv = _channels(image, (x+i-2*pad, y+j-2*pad, u+i, v+j))
        hue, sat, value = hsv
        if (value.max() >= 235 or ((value >= 215) & (sat < 65)).any()
                or ((value >= 180) & (sat >= 100) & ((hue < 5) | (hue > 36))).any()):
            return None
        if (peak < .92
                or ((value >= 155) & (sat >= 100) & ((hue < 5) | (hue > 36))).any()):
            return False
        if ((value >= 120) & (sat >= 230)).any():
            return self._fixed_graphic(image, detected, lamps[0] if lamps else None, pad)
        return bool(_full_height_graphic(*(a[pad:-pad, pad:-pad] for a in hsv)))


class PairedPrintReview(AmberPanel):
    """A new ambiguous colour beside a previously identified printed face.

    Keep the original stop vote. Subsequent confirmation needs independent
    detections AND a fresh measurement of both fixed faces on each frame.
    Neither a tracker prediction nor a missing detection can seed a review.
    """
    @classmethod
    def capture_pair(cls, image, lamps, previous, stamp, pad):
        if (image is None or pad < 1 or len(lamps) != 2 or len(previous) != 1
                or not np.isfinite(stamp) or not previous[0].surface_verified
                or previous[0].color != 'off' or not previous[0].relevant):
            return None
        lamp, anchor = sorted(lamps, key=lambda item: item.color != 'yellow')
        if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
                or not anchor.surface_verified or anchor.color != 'off' or not anchor.relevant
                or not all(.1 <= item.score < .35 and np.isfinite(item.box).all()
                           for item in (lamp, anchor, previous[0]))
                or any(abs(a-b) > pad for a, b in zip(previous[0].box, anchor.box))):
            return None
        x, y, u, v = map(round, lamp.box)
        a, b, c, d = map(round, anchor.box)
        width, height = u-x, v-y
        if not (4 <= width <= 16 and 2*width <= height <= 3*width
                and .65*height <= lamp.size_px <= height and width <= c-a <= 2*width
                and height <= d-b <= 1.3*height and abs(y-b) <= pad
                and pad <= max(x-c, a-u) <= width
                and min(x, a, y, b, image.shape[1]-max(c, u), len(image)-max(d, v)) >= pad):
            return None
        if (not cls._anchor_clear(image, anchor.box, pad)
                or not _full_height_graphic(*_channels(image, anchor.box))
                or not cls._unlit(image, lamp.box, pad)):
            return None
        panel = cls(image, lamp.box, stamp, pad)
        panel.anchor = (a, b, c, d)
        panel.pattern = image[b:d, a:c].copy()
        panel.misses = 0
        panel.ceiling = cv2.dilate(panel.original, np.ones((3, 3), np.uint8))
        return panel

    @staticmethod
    def _anchor_clear(image, box, pad):
        # Correlation over a whole graphic can hide a new single-pixel
        # highlight. Check the margin too, without discarding the dark hem.
        x, y, u, v = map(round, box)
        crop = _channels(image, (x-pad, y-pad, u+pad, v+pad))
        if crop is None:
            return False
        h, s, z = crop
        other = ((h < 6) | (h > 36)) & (s >= 95) & (z >= 100)
        if (z.max() >= 235 or ((z >= 210) & (s < 65)).any()
                or (other & ((z >= 155) | ((h > 36) & (h < 155)))).any()
                or other[pad:-pad, pad+1:-pad-1].any()
                or ((s >= 225) & (z >= 110) & ~other).any()):
            return False
        face = tuple(a[pad:-pad, pad:-pad] for a in crop)
        return _diffuse_amber_panel(*face) and not _has_lens(*face) and not _dim_aperture(*face)

    @staticmethod
    def _unlit(image, box, pad):
        if possible_lens(image, box, pad) or not _matching_capped_print(image, [box], min_value=100):
            return False
        x, y, u, v = map(round, box)
        h, s, z = _channels(image, (x-pad, y-pad, u+pad, v+pad))
        return bool(z.max() < 195 and not ((s >= 205) & (z >= 105)).any()
                    and not ((s >= 110) & (z >= 110) & ((h < 5) | (h > 36))).any())

    def check(self, image, lamps, detections, pad):
        # Require a fresh weak box immediately after the vote. Permit only
        # brief gaps between detections while both fixed patterns persist.
        if image is None or lamps or len(detections) > 1 or pad < 1:
            return None
        if detections:
            item = detections[0]
            if (not .1 <= item.score < .2 or not np.isfinite(item.box).all()
                    or any(abs(a-b) > pad for a, b in zip(self.box, item.box))
                    or not self._unlit(image, item.box, pad)):
                return None
            self.misses = 0
        elif not self.graphic_seen or self.misses >= 2:
            return None
        else:
            self.misses += 1
        x, y, u, v = self.box
        a, b, c, d = self.anchor
        if (min(image.shape[1]-max(u, c), len(image)-max(v, d)) < pad
                or not self._unlit(image, self.box, pad)):
            return None
        current = image[y-pad:v+pad, x-pad:u+pad]
        if current.shape != self.original.shape:
            return None
        _, sat, value = cv2.split(cv2.cvtColor(current, cv2.COLOR_BGR2HSV))
        change = cv2.subtract(current, self.ceiling).max(axis=2)
        if ((change > 15) & (sat >= 95) & (value >= 110)).any():
            return None
        for crop, template in ((image[y:v, x:u], self.template), (image[b:d, a:c], self.pattern)):
            if not cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0] >= .7:
                return None
        if not self._anchor_clear(image, self.anchor, pad):
            return None
        self.graphic_seen = True
        return True


def _pale_print(hue, sat, value):
    """Check a broad HSV fallback vote against the light backing in all three slots.

    The fallback includes orange and muted red in its yellow bin. Preserve
    bright, saturated or contrasting points even on a mostly pale surface.
    """
    h, w = value.shape
    if w < 8 or h < 1.75*w or _has_lens(hue, sat, value):
        return False
    third = h//3
    middle = np.s_[third:-third, 1:-1]
    warm = (hue <= 38) & (sat >= 60) & (value >= 100)
    pale = (sat < 60) & (value >= 145)
    if (((sat >= 200) & (value >= 85)).any() or value.max() >= 245
            or value[middle].max() >= 225 or ((sat >= 120) & (value >= 200)).any()
            or ((hue > 38) & (sat >= 100) & (value >= 100))[middle].any()):
        return False
    for rows in (slice(None, third), slice(third, -third), slice(-third, None)):
        part = np.s_[rows, 1:-1]
        if (pale[part].mean() < .35 or warm[part].mean() < .20
                or (pale[part] | warm[part]).mean() < .8):
            return False
    return value[middle].max() <= min(value[:third].max(), value[-third:].max())


def _ink_neighbours(hue, sat, value, component):
    ring = (cv2.dilate(component.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0) & ~component
    matching = ((np.abs(hue[ring].astype(np.int16) - np.median(hue[component])) <= 5)
                & (sat[ring] >= 60) & (value[ring] >= 120))
    return ring, matching


def _solid_amber_core(sat, value):
    # A compact disc may lose all its samples at the higher saturation
    # threshold used for checking individual strokes.
    warm = ((sat >= 200) & (value >= 120)).astype(np.uint8)
    return cv2.erode(warm, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), borderValue=0) != 0


def _printed_strokes(hue, sat, value, *, paired):
    """Check every saturated mark in the middle against its own immediate surroundings."""
    h, w = value.shape
    vivid = (sat >= 210) & (value >= 100)
    if (((sat >= 115) & (value >= 100) & ((hue < 7) | (hue > 36))).any()
            or ((sat >= 220) & (value >= 210)).any()
            or (vivid & ((value < 145) | (hue < 12) | (hue > 34))).any()):
        return False
    core = _solid_amber_core(sat, value)
    if core.any() and (paired or (core & ~vivid).any()):
        return False
    middle = np.s_[h//3:h-h//3]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(vivid.astype(np.uint8))
    for label in np.unique(labels[middle]):
        if not label:
            continue
        # On a small paired print only disconnected samples can be ink.
        # On the larger face a thin diagonal stroke may survive. A solid
        # patch, a round edge or a separate point remains a potential light.
        _, _, width, height, area = stats[label]
        if paired:
            if area != 1:
                return False
        elif min(width, height) < 2 or 2*area > width*height or max(width, height) > w/4:
            return False
        mark = labels == label
        ring, matching = _ink_neighbours(hue, sat, value, mark)
        if (matching.mean() < .60 or np.median(sat[ring]) < 160
                or sat[mark].max() > int(sat[ring].max())+25
                or value[mark].max() > value[ring].max()
                or not -35 <= np.median(value[mark])-np.median(value[ring]) <= 10):
            return False
    return True


def _bright_amber_print(hue, sat, value, pad):
    """Resolve a colour-only vote on a bright, patterned face, including its margins."""
    face = np.s_[pad:-pad, pad:-pad]
    margin = np.ones_like(value, bool)
    margin[face] = False
    if (value.max() > 250 or ((sat >= 230) & (value >= 100)).any()
            or ((sat >= 200) & (value >= 220)).any() or ((value >= 210) & (sat < 50)).any()
            or ((sat >= 90) & (value >= 110) & ((hue < 8) | (hue > 36))).any()
            or (value[margin] >= 225).any() or ((sat >= 145) & (value >= 110))[margin].any()):
        return False
    hue, sat, value = hue[face], sat[face], value[face]
    h, w = value.shape
    if (_has_lens(hue, sat, value) or not _housing(hue, sat, value)
            or not _diffuse_amber_panel(hue, sat, value)
            or ((value >= 210) & (sat < 65))[h//3:h-h//3].any()):
        return False
    # Require one connected backing, repeated broad highlights, and
    # independent dark graphics at every height. A single centre peak
    # or a separate bright component anywhere on the print vetoes it.
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (value >= 65)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    body = labels == 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])
    bright = (value >= 220) & (sat >= 60)
    _, _, strokes, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    if (body.mean() < .8 or not body.any(axis=1).all() or ((value >= 210) & ~body).any()
            or len(strokes) < 3 or (strokes[1:, cv2.CC_STAT_WIDTH] < 2*w/3).any()):
        return False
    levels = []
    for rows in (slice(0, h//3), slice(h//3, h-h//3), slice(h-h//3, None)):
        if body[rows].mean() < .7 or (value[rows, 1:-1] < 100).sum() < w//2:
            return False
        levels.append(np.median(value[rows][body[rows]]))
    return (min(levels) >= 165 and max(levels)-min(levels) <= 20
            and _printed_strokes(hue, sat, value, paired=False))


def check_amber_aperture(image, lamp, pad, *, isolated=False):
    """Validate a single uncommitted amber before using its shape or diameter.

    Both a colour-only fallback and a contour covering the entire housing
    lack an independent lens measurement. Only positive surface evidence
    rules out amber. An inconclusive silhouette retains its immediate vote.
    """
    if (lamp.color != 'yellow' or not lamp.relevant or not 0. < lamp.score < .55
            or lamp.shape not in ('arrow', 'unknown')):
        return
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if w < 5 or h < 1.75*w or not (pad <= x < u <= image.shape[1]-pad and pad <= y < v <= len(image)-pad):
        return
    if lamp.size_px == 0. and lamp.shape == 'unknown':
        if lamp.score < .35 and _pale_print(*_channels(image, lamp.box)):
            lamp.color = 'off'
        elif (isolated and pad > 0 and w >= 12 and h >= 2*w
              and abs(x+u-image.shape[1]) > .24*image.shape[1]
              and _bright_amber_print(*_channels(image, (x-pad, y-pad, u+pad, v+pad)), pad)):
            lamp.color = 'off'
        return
    if lamp.shape != 'arrow' or lamp.size_px < h+pad:
        return
    # An arrow longer than the entire vertical housing is not a diameter.
    # Check the margin too, as the shape classifier uses a padded crop.
    hue, sat, value = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if (value.max() >= 240 or ((value >= 215) & (sat < 65)).any()
            or ((value >= 120) & (sat >= 230)).any()
            or ((value >= 155) & (sat >= 100) & ((hue < 5) | (hue > 36))).any()):
        return
    face = np.s_[pad:-pad, pad:-pad]
    if _full_height_graphic(hue[face], sat[face], value[face]):
        lamp.color = 'off'
    lamp.size_px = 0.


def _striped_graphic(hue, sat, value, pad, *, paired=False, checked_strokes=False):
    """An exposed amber face with a pale stripe interrupting the upper half."""
    face = np.s_[pad:-pad, pad+1:-pad-1]
    different = (sat >= 95) & ((hue < 5) | (hue > 36) | (sat >= 230))
    if paired:
        # A single oversaturated speck in the top stripe or a dim seam
        # right at the bottom can fall inside a jittering box. Never
        # discount the middle aperture or an independent bright point.
        if value.max() >= 225 or _dim_aperture(hue[face], sat[face], value[face]):
            return False
        top = np.s_[pad:pad+2, pad+1:-pad-1]
        fleck = (hue[top] >= 12) & (hue[top] <= 30) & (value[top] < 200) & (sat[top] >= 230)
        if fleck.sum() == 1:
            different[top] &= ~fleck
        different[-pad-1] &= value[-pad-1] >= 130
    # Ignore a dark seam outside the face, but keep even a single bright
    # coloured sample in the padding or a dim one on the face itself.
    if (value.max() >= 235 or (different & (value >= 165)).any()
            or (different & (value >= 120))[face].any()
            or ((value >= 215) & (sat < 65)).any()
            or ((value >= 210) & (sat < 65))[pad:-pad, pad:-pad].any()):
        return False
    hue, sat, value = hue[face], sat[face], value[face]
    h, w = hue.shape
    pale = (sat < 100) & (value >= 105) & (value <= 175)
    ink = (hue >= 9) & (hue <= 34) & (sat >= 100) & (value >= 120)
    if (pale[h//5:h//2].mean(axis=1).max() < .5 or ink.mean() < .68
            or ink.mean(axis=0).max() < .8 or (value < 105).sum() < w):
        return False
    # The printed stripe separates two broad patches. An actual lens
    # can be dim, clipped or more saturated than the paint around it.
    middle = np.s_[h//3:h-h//3]
    vivid = sat[middle] >= 210
    if (vivid.sum() > 4 or (vivid & (value[middle] >= 205)).any()
            or (not checked_strokes and (vivid & (value[middle] < 170)).sum() > 1)
            or (value[middle] >= 215).sum() >= 3):
        return False
    ends = (value[1:h//3], value[h-h//3:-1]) if paired else (value[:h//3], value[h-h//3:])
    peaks = [int(end.max()) for end in ends]
    return bool(min(np.median(end) for end in ends) >= 150
                and min(ink[:h//3].mean(), ink[h-h//3:].mean()) >= .5
                and value[middle].max() <= min(max(peaks)+8, min(peaks)+25)
                and np.median(value[middle]) <= max(np.median(end) for end in ends)+23)


def _dim_capped_vote(image, lamp, face, pad):
    """Check a full-height colour on the dimmer of two directly detected prints."""
    x, y, u, v = map(round, lamp.box)
    if (lamp.shape != 'unknown' or lamp.size_px < v-y+2*pad
            or not _matching_capped_print(image, [lamp.box], min_value=100)):
        return False
    # The contour can extend through both ends of the padded crop. Check
    # the entire extent for a second source, including one dim point.
    side = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if side is None:
        return False
    _, sat, value = side
    strong = (sat >= 110) & (value >= 100)
    strong[pad:-pad, pad:-pad] = False
    if strong.any() or value.max() >= 200 or ((sat >= 195) & (value >= 100)).any():
        return False
    # An off box alone does not corroborate the print. Require the pale
    # band between broad patches of pigment and no middle lens on that face.
    hue, sat, value = face
    margin = np.ones_like(value, bool)
    margin[pad:-pad, pad:-pad] = False
    warm = (hue >= 6) & (hue <= 36)
    if (value[margin].max() >= 195 or ((sat >= 155) & (value >= 110))[margin].any()
            or ((value >= 210) & (sat < 70)).any()
            or (warm & (sat >= 225) & (value >= 95)).any()
            or (warm & (sat >= 200) & (value >= 210)).any()
            or _solid_amber_core(sat, value).any()):
        return False
    trim = (sat >= 110) & (value >= 80) & ((hue < 6) | (hue > 36))
    other = trim & (value >= 100)
    if (other & ((value >= 165) | ((hue > 36) & (hue < 150)))).any():
        return False
    # A dark seam may cross the top edge or run down the outside of the
    # print. An independent coloured sample inside cannot be part of it.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(trim.astype(np.uint8))
    labels[~other] = 0
    for label in np.unique(labels):
        if label:
            left, top, width, height, _ = stats[label]
            outer = (top <= pad and top+height <= len(value)//2
                     and (left >= value.shape[1]-pad-2 or left+width <= pad+2))
            if height < 3 or not (outer or (top == 0 and top+height <= pad+1)):
                return False
    hue, sat, value = (a[pad:-pad, pad:-pad] for a in face)
    h = len(value)
    pale = (sat < 100) & (value >= 105) & (value <= 175)
    return (pale[h//5:h//2, 1:-1].mean(axis=1).max() >= .5
            and value.max() < 230 and value[h//3:h-h//3].max() < 215
            and _diffuse_amber_panel(hue, sat, value)
            and not _has_lens(hue, sat, value) and not _dim_aperture(hue, sat, value))


def striped_pair(image, lamps, pad, *, isolated=False, neighbour=None, current_pair=False):
    """Check both printed faces even when the dimmer one gets a separate vote."""
    if not 1 <= len(lamps) <= 2 or pad < 1 or any(l.color not in ('yellow', 'off') for l in lamps):
        return False
    main, *others = sorted(lamps, key=lambda l: l.box[0]-l.box[2])
    x, y, u, v = map(round, main.box)
    w, h = u-x, v-y
    if not (8 <= w <= 12 and 1.75*w <= h <= 3*w and 0. < main.score < .55
            and abs(x+u-image.shape[1]) > .12*image.shape[1]
            and ((main.color == 'yellow' and main.size_px >= h+pad
                  and main.shape in ('arrow', 'arrow_left', 'arrow_right'))
                 or (main.color == 'off' and others and main.shape == 'unknown'))):
        return False
    # For a missing box, check the pixels on either side. A measured
    # second vote must agree in position and pass its own lens checks.
    if others:
        other, = others
        a, b, c, d = map(round, other.box)
        if not (.5*w <= c-a <= .9*w and 0 <= max(x-c, a-u) <= .5*w
                and abs(b-y) <= 1 and .75*h <= d-b <= h and 0. < other.score < .3
                and other.shape in ('unknown', 'arrow', 'arrow_left', 'arrow_right')
                and (other.color == 'off' or other.size_px >= .75*(d-b))):
            return False
        boxes = [other.box]
    else:
        gap = round(w/3)
        boxes = [(x-w, y, x-gap, v-gap), (u+gap, y, u+w, v-gap)]
    face = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if face is None:
        return False
    if (current_pair and others and main.color == 'off' and other.color == 'yellow'
            and other.shape == 'unknown' and other.size_px >= d-b+2*pad):
        return _dim_capped_vote(image, other, face, pad)
    if (neighbour is None and (_striped_graphic(*face, pad, paired=True)
            or (main.color == 'yellow' and h >= 18 and _continuous_amber_ink(*face, pad, paired=True)))
            and _matching_capped_print(image, boxes)):
        return True
    # The inferred second face can lose an outside column and a bottom
    # row to rounding. Inspect the complete larger envelope, never crop
    # out a neighbouring light. Check every saturation spike independently
    # before treating separated dark points as ink on a weak silhouette.
    if not isolated or others or main.score >= .35:
        return False
    _, sat, value = face
    border = (value >= 120) & (sat >= 120)
    border[pad:-pad] |= ((sat >= 145) & (value >= 100))[pad:-pad]
    border[pad:-pad, pad:-pad] = False
    if (border.any() or value.max() >= 220 or ((sat >= 230) & (value >= 120)).any()
            or not _printed_strokes(*(a[pad:-pad, pad:-pad] for a in face), paired=True)
            or not _striped_graphic(*face, pad, paired=True, checked_strokes=True)):
        return False
    expanded = ((x-w-1, y, x-gap, v-gap+1), (u+gap, y, u+w+1, v-gap+1))
    return _matching_capped_print(image, expanded, neighbour=neighbour, min_value=100)


def _matching_capped_print(image, boxes, *, neighbour=None, min_value=120):
    for box in boxes:
        # Use the predicted face for pattern alignment. A weak detection
        # must agree within rounding and adds its entire margin to the veto.
        bounds = box
        if neighbour is not None:
            measured = tuple(map(round, neighbour))
            if any(abs(a-b) > 1 for a, b in zip(box, measured)):
                continue
            bounds = tuple(op(a, b) for op, a, b in zip((min, min, max, max), box, measured))
        side = _channels(image, bounds)
        if side is None:
            continue
        hue, sat, value = side
        cap = (hue[:3] >= 95) & (hue[:3] <= 165) & (sat[:3] >= 35) & (value[:3] >= 60)
        other_colour = (sat >= 95) & (value >= min_value) & ((hue < 5) | (hue > 36))
        other_colour[:3] &= ~cap
        if (value.max() >= 170 or ((sat >= 205) & (value >= 100)).any()
                or other_colour.any()):
            continue
        if neighbour is not None:
            x, y, u, v = box
            a, b = bounds[:2]
            hue, sat, value = (channel[y-b:v-b, x-a:u-a] for channel in side)
        ink = (hue >= 7) & (hue <= 35) & (sat >= 40) & (value >= 65)
        body = ink[len(ink)//3:-2, 1:-1]
        if (cap.mean(axis=1).max() >= .65 and body.mean() >= .7
                and body.all(axis=0).sum() >= 2 and (value[:, 1:-1] < 90).any()):
            return True
    return False


def possible_lens(image, box, pad):
    """A weak detection is still a veto if any socket may be illuminated."""
    x, y, u, v = map(round, box)
    hsv = _channels(image, box)
    outside = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if hsv is None or outside is None or u-x < 3 or v-y < 6:
        return True
    hue, sat, value = outside
    coloured = (sat >= 95) & ((hue < 7) | (hue > 36))
    if (value.max() >= 225 or (coloured & (value >= 165)).any()
            or ((sat >= 215) & (value >= 165)).any() or _has_lens(*hsv) or _dim_aperture(*hsv)):
        return True
    # Preserve a tiny bright central source even if the housing dominates
    # its colour. A warm area reaching outside the detector can be trim.
    hot = (value >= 185) & (sat >= 65)
    _, _, components, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8))
    return any(left >= pad and top >= pad and left+width <= u-x+pad and top+height <= v-y+pad
               for left, top, width, height, _ in components[1:])


def adjacent_prints(image, lamp, pad, detections):
    """Attribute an oversized colour contour to the box that owns its bright pixels.

    The padded HSV crop can include another detection. Require two distinct
    faces, a muted continuous stroke under a cool top, and a second unlit
    full-height strip. Neither a missing neighbour nor a dark lamp suffices.
    """
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .35 or pad < 1):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (4 <= w <= 8 and 2*w <= h <= 3.5*w and lamp.size_px >= .85*h):
        return False
    neighbours = [ob for ob in detections if tuple(ob.box) != lamp.box
                  and -1 <= max(ob.box[0]-u, x-ob.box[2]) <= pad
                  and abs(ob.box[1]-y) <= pad and abs(ob.box[3]-v) <= pad]
    if len(neighbours) != 1 or not 0. < neighbours[0].score < .55:
        return False
    neighbour = neighbours[0]
    a, b, c, d = map(round, neighbour.box)
    if not (3 <= c-a <= 1.5*w and .75*h <= d-b <= 1.25*h):
        return False
    patch = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    other = _channels(image, neighbour.box)
    if patch is None or other is None or _has_lens(*other) or _dim_aperture(*other):
        return False
    hue, sat, value = other
    bright = (hue >= 7) & (hue <= 35) & (sat >= 80) & (value >= 110)
    if (value.max() >= 225 or ((sat >= 210) & (value >= 110)).any()
            or ((sat >= 95) & (value >= 145) & ~bright).any()
            or (bright.sum(0) >= .75*(d-b)).sum() < 2
            or not is_amber_surface(image, neighbour.box, fallback=False, score=neighbour.score)):
        return False
    hue, sat, value = patch
    # Every bright warm margin pixel must actually belong to the other
    # observed face. Reject any competing colour in the complete crop.
    rows, cols = np.ogrid[y-pad:v+pad, x-pad:u+pad]
    owned = (rows >= b) & (rows < d) & (cols >= a) & (cols < c)
    warm = (hue >= 7) & (hue <= 35) & (sat >= 65)
    if (value.max() >= 225 or ((sat >= 160) & (value >= 100) & ~owned).any()
            or ((sat >= 95) & (value >= 145) & ~warm).any()
            or ((value >= 175) & warm & ~owned).any() or (owned & warm & (value >= 175)).sum() < h//2):
        return False
    hue, sat, value = (channel[pad:-pad, pad:-pad] for channel in patch)
    cap = (hue[:3] >= 95) & (hue[:3] <= 165) & (sat[:3] >= 30) & (value[:3] >= 55)
    ink = (hue >= 7) & (hue <= 35) & (sat >= 50) & (value >= 90)
    return bool(cap.sum() >= 2 and ink.sum(0).max() >= .5*h
                and ink[h//3:-h//3].all(axis=0).any() and not _has_lens(hue, sat, value))


def unlit_capped_print(image, lamp, pad):
    """Check a narrow amber vote against both the cap and the entire padded crop."""
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .35 or pad < 1):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (4 <= w <= 8 and 2*w <= h <= 3*w and w < lamp.size_px <= h+2*pad):
        return False
    patch = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if patch is None or not _matching_capped_print(image, [lamp.box], min_value=100):
        return False
    hue, sat, value = patch
    face = np.s_[pad:-pad, pad:-pad]
    a, s, val = (channel[face] for channel in patch)
    cap = (a[:3] >= 95) & (a[:3] <= 165) & (s[:3] >= 35) & (val[:3] >= 60)
    foreign = (sat >= 95) & (value >= 100) & ((hue < 5) | (hue > 36))
    foreign[pad:pad+3, pad:-pad] &= ~cap
    # A dark outline on both sides can bound a narrow, continuous
    # printed stroke. Require a complete cool header, two uninterrupted
    # pigment columns and a uniform intensity along the entire stroke.
    # A local peak or a separate colour in the margin vetoes this case.
    if (not foreign.any() and value.max() < 180 and not ((sat >= 205) & (value >= 100)).any()
            and cap.all(axis=1).any() and val[:4].max() < 120 and (val[2:4] < 90).all()
            and not possible_lens(image, lamp.box, pad)):
        body = np.s_[h//3:-2]
        pigment = (a >= 7) & (a <= 35) & (s >= 40) & (val >= 65)
        stripe = pigment[body].all(axis=0)
        levels = val[body].max(axis=1)
        # Anti-aliasing can carry the pigment into a dark outline. Compare
        # that edge with the adjacent interior on the same scanline, never
        # with the brightest sample elsewhere on the panel.
        edges = val[body][:, (0, -1)]
        inside = val[body][:, (1, -2)].astype(np.int16)
        dark_border = (edges < 95) | ((edges < 110) & (inside-edges >= 20)
                                    & pigment[body][:, (0, -1)] & pigment[body][:, (1, -2)])
        if ((stripe[:-1] & stripe[1:]).any() and dark_border.all()
                and levels.min() >= 120 and np.ptp(levels) <= 35 and val[-2:].max() <= levels.max()+8
                and not ((s >= 150) & (val >= 100) & ~pigment).any()):
            return True
    if (foreign.any() or value.max() >= 200 or ((sat < 65) & (value >= 185)).any()
            or ((sat >= 95) & (value >= 170)).any()
            or ((sat >= 200) & (value >= 100)).any() or _has_lens(a, s, val)
            or _dim_aperture(a, s, val) or (cap.mean(axis=1) >= .6).sum() < 2):
        return False
    # Preserve even a disconnected dot. The one exception is a muted
    # border sample continuous with a brighter margin of the same hue.
    ink = (a >= 7) & (a <= 35) & (s >= 75) & (val >= 100)
    for col, outside in ((0, pad-1), (-1, -pad)):
        side = np.s_[pad:-pad, outside]
        bleed = ((s[:, col] < 95) & (val[:, col] < 115) & (sat[side] >= s[:, col])
                 & (value[side] > val[:, col]) & (np.abs(hue[side].astype(int)-a[:, col]) <= 3))
        ink[:, col] &= ~bleed
    _, _, components, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    if len(components) != 2:
        return False
    left, top, width, height, _ = components[1]
    if (val[top:top+height, left:left+width] < 45).any():
        return False
    return (top >= 3 and left > 0 and left+width < w and height >= 2*width
            and ink.sum(axis=0).max() >= .55*h and ink[top:top+height].all(axis=0).any())


def _continuous_amber_ink(hue, sat, value, pad, *, paired=False, full_span=False, previous=None):
    """Check for two neighbouring bright strokes through all three lamp positions."""
    # The classifier measures a padded silhouette. Check the full margin
    # for other lights and use only the original face to measure the ink.
    if (value.max() >= 240 or ((value >= 230) & (sat < 65)).any()
            or ((value >= 155) & (sat >= 95) & ((hue < 5) | (hue > 36))).any()):
        return False
    hue, sat, value = (a[pad:-pad, pad:-pad] for a in (hue, sat, value))
    h, w = value.shape
    # A saturated neighbour at the very edge is not an aperture. Without
    # a second panel require a continuous dim seam in one exterior column,
    # and compare the very same coloured columns across all three slots.
    vivid = (value >= 120) & (sat >= 225)
    other = (value >= 100) & (sat >= 100) & ((hue < 5) | (hue > 36))
    if paired:
        vivid[:, (0, -1)] &= value[:, (0, -1)] >= 155
    seam = False
    if full_span and not paired and other.any():
        rows, cols = np.nonzero(other)
        seam = (cols[0] in (0, w-1) and (cols == cols[0]).all()
                and len(rows) >= 3 and np.diff(rows).max() <= 2
                and (value[other] < 155).all() and (hue[other] >= 140).all())
        if (not seam and previous is not None and cols[0] in (0, w-1) and (cols == cols[0]).all()
                and len(rows) >= 3 and (value[other] < 155).all()):
            # Red wraps at the HSV origin. A dim exterior seam can cross
            # that boundary and dip below the brightness threshold. Prove
            # continuity in the intervening samples and in the prior view.
            rim = np.s_[rows[0]:rows[-1]+1, cols[0]]
            seam = bool(((hue[rim] >= 140) | (hue[rim] <= 12)).all()
                        and (sat[rim] >= 60).all() and (value[rim] < 155).all())
        if seam:
            vivid[other] = False
    if (_dim_aperture(hue, sat, value) or vivid.any()
            or ((value >= 210) & (sat < 65))[1:-1].any()
            or (other.any() and not seam)):
        return False
    bright = (hue >= 9) & (hue <= 34) & (sat >= 100) & (value >= 175)
    columns = bright.mean(axis=0) >= .75
    if (not (columns[:-1] & columns[1:]).any() or (bright & (hue < 16)).sum() < w//2
            or (bright & (hue >= 20)).sum() < 2*w):
        return False
    # The dark interruptions beside the strokes must also extend through
    # the whole panel. A local peak or a solid amber casing is insufficient.
    peaks, levels = [], []
    for rows in (slice(0, h//3), slice(h//3, h-h//3), slice(h-h//3, -1)):
        if (bright[rows].mean() < .30 or (value[rows, 1:-1] < 110).sum() < 2
                or bright[rows][:, columns].mean(axis=0).min() < .5):
            return False
        peaks.append(int(value[rows].max()))
        if seam:
            levels.append(float(np.median(value[rows][:, columns])))
    top, center, bottom = peaks
    if previous is not None:
        # Match the *same* long strokes in all three positions. A single
        # bright slot, a change of colour, or a newly lit core vetoes this.
        ph, ps, pv = previous
        if (not seam or ((pv >= 155) & (ps >= 95) & ((ph < 5) | (ph > 36) | (ps >= 225))).any()
                or ((pv >= 215) & (ps < 65)).sum() > 1 or pv.max() >= 250
                or ((value >= 215) & (sat < 65)).any()):
            return False
        ph, ps, pv = (a[pad:-pad, pad:-pad] for a in previous)
        old = (ph >= 9) & (ph <= 34) & (ps >= 100) & (pv >= 175)
        common = columns & (old.mean(axis=0) >= .75)
        if (_dim_aperture(ph, ps, pv) or not (common[:-2] & common[1:-1] & common[2:]).any()
                or not (((ph < 5) | (ph >= 140)) & (ps >= 100) & (pv >= 120))[:, cols[0]].any()
                or (old & bright).sum() < .65*(old | bright).sum()):
            return False
    if seam:
        return (min(levels) >= 175 and max(levels)-min(levels) <= 18
                and center <= max(top, bottom) and center <= min(levels)+40
                and not ((value >= 215) & (sat >= 210)).any())
    return center <= min(max(top, bottom)+8, min(top, bottom)+22)


def repeated_amber_strokes(previous, image, lamp, pad):
    """Review only an isolated, oversized side vote before phase confirmation."""
    if (lamp.color != 'yellow' or lamp.shape != 'arrow' or not lamp.relevant
            or not 0. < lamp.score < .4 or pad < 1):
        return False
    x, y, r, b = map(round, lamp.box)
    w, h = r-x, b-y
    if (not 8 <= w <= 12 or not max(18, 1.75*w) <= h <= 3*w or lamp.size_px < h+2*pad
            or abs(x+r-image.shape[1]) <= .12*image.shape[1]
            or min(x, y, image.shape[1]-r, len(image)-b) < 2*pad):
        return False
    now = image[y-pad:b+pad, x-pad:r+pad]
    area = previous[y-2*pad:b+2*pad, x-2*pad:r+2*pad]
    _, peak, _, (i, j) = cv2.minMaxLoc(cv2.matchTemplate(area, now, cv2.TM_CCOEFF_NORMED))
    if peak < .6 or max(abs(i-pad), abs(j-pad)) >= pad:
        return False
    before = area[j:j+len(now), i:i+now.shape[1]]
    current, prior = (cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)) for a in (now, before))
    return _continuous_amber_ink(*current, pad, full_span=True, previous=prior)


def extended_amber_print(image, lamp, pad):
    """Check a full-face vote, or a stripe with a continuation above the crop."""
    if (lamp.color != 'yellow' or lamp.shape not in ('arrow', 'arrow_left', 'arrow_right', 'arrow_up')
            or not 0. < lamp.score < .55
            or pad < 1):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if (8 <= w <= 12 and 1.75*w <= h <= 3*w and lamp.size_px >= h
            and x >= pad and y >= pad and right+pad <= image.shape[1] and bottom+pad <= len(image)):
        if (lamp.relevant and h >= 18 and lamp.size_px >= h+pad
                and abs(x+right-image.shape[1]) > .12*image.shape[1]
                and _continuous_amber_ink(*_channels(image, (x-pad, y-pad, right+pad, bottom+pad)), pad,
                                          full_span=lamp.shape == 'arrow' and lamp.size_px >= h+2*pad)):
            return True
        if lamp.shape != 'arrow_up' and lamp.score < .4 and _full_height_graphic(*_channels(image, lamp.box)):
            return True
        if (lamp.relevant and lamp.shape == 'arrow' and lamp.size_px >= h+(pad if lamp.score >= .4 else 1)
                and abs(x+right-image.shape[1]) > .12*image.shape[1]
                and _striped_graphic(*_channels(image, (x-pad, y-pad, right+pad, bottom+pad)), pad)):
            return True
    if lamp.shape != 'arrow':
        return False
    cropped = (lamp.score < .25 and 12 <= w <= 16 and 1.5*w <= h < 2*w and lamp.size_px >= h)
    if not ((cropped or (9 <= w <= 16 and 2*w <= h <= 3*w and lamp.size_px >= h+2*pad))
            and y >= w and x >= pad and right+pad <= image.shape[1] and bottom+pad <= len(image)):
        return False
    hue, sat, value = _channels(image, (x-pad, y-w, right+pad, bottom+pad))
    if cropped:
        return _cropped_amber_print(hue, sat, value, w, h, pad)
    # A vivid patch on a stripe is only pigment if the same bright
    # columns continue through all three lens positions, with no local
    # peak. Keep saturated, clipped, white and differently coloured cores.
    face = np.s_[w:w+h, pad:-pad]
    lit = (sat >= 100) & (value >= 120)
    if (value.max() >= 240 or ((value[face] >= 210) & (sat[face] < 60)).any()
            or (lit & ((hue < 4) | (hue > 36) | (sat >= 230)))[w-pad:].any()
            or _has_lens(hue[face], sat[face], value[face])):
        return False
    ink = (hue >= 12) & (hue <= 34) & (sat >= 100) & (value >= 165)
    above = ink[:w//3, pad:-pad]
    if above.mean() < .85 or ink[face].mean() < .60:
        return False
    stripe = ink[face][:-1].all(axis=0) & above.all(axis=0)
    middle = stripe[w//5:w-w//5]
    if np.convolve(middle, np.ones(w//3, int), 'valid').max() < w//3:
        return False
    strip = value[face][:-1, stripe]
    # A uniform lamp face alone is insufficient. Require a contrasting
    # graphic beside the stripe and even illumination along its length.
    if strip.min() < np.median(strip)-20 or (value[face] < 90).sum() < w:
        return False
    vivid = (sat[face] >= 210) & (value[face] >= 120)
    return bool(not vivid[:, ~stripe].any() and strip.max() <= np.median(strip)+15
                and value[face].max() <= int(strip.max())+10)


def bordered_amber_graphic(image, lamp):
    """Reject a pale horizontal graphic surrounded by continuous, dull amber ink."""
    if (lamp.color != 'yellow' or lamp.shape not in ('round', 'arrow', 'unknown')
            or not lamp.relevant or not 0. < lamp.score < .35):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if (4 <= w <= 6 and 2*w <= h <= 3.5*w and lamp.shape == 'unknown'
            and lamp.size_px >= h+2 and lamp.score < .25
            and abs(x+right-image.shape[1]) > .3*image.shape[1]):
        # A narrow crop on a facade can pick up the bright vertical
        # edge outside it. Require a continuous pale edge on one side
        # and unbroken, dimmer pigment on the other side of the crop.
        hsv = _channels(image, (x-2, y-2, right+2, bottom+2))
        if hsv is None:
            return False
        hue, sat, value = hsv
        face = np.s_[2:-2, 2:-2]
        if (value.max() >= 235 or sat.max() >= 205 or value[face].min() < 85
                or value[face][:, 1:-1].max() >= 200
                or ((sat >= 90) & ((hue < 6) | (hue > 32))).any()):
            return False
        ink = (hue >= 6) & (hue <= 28) & (sat >= 60) & (value >= 95)
        pale = (value >= 180) & (sat < 55)
        left, right = ink[:, :2], ink[:, -2:]
        return bool(ink[face].mean() >= .70 and ink[face][:-1].any(axis=1).all()
                    and ((pale[2:-2, :2].mean() >= .7 and right.all(axis=0).any() and right.mean() >= .9)
                         or (pale[2:-2, -2:].mean() >= .7 and left.all(axis=0).any() and left.mean() >= .9)))
    if (not 8 <= w <= 24 or not w <= h <= 1.65*w or lamp.size_px < h
            or abs(x+right-image.shape[1]) <= .24*image.shape[1]):
        return False
    hsv = _channels(image, (x, y, right, bottom+w//2))
    if hsv is None:
        return False
    hue, sat, value = hsv
    # The colour classifier closes holes in the mask. A printed rim can
    # then look like a solid disc. Use the unclosed, unpadded view here.
    middle = np.s_[h//3:h-h//3, w//4:w-w//4]
    if value.max() >= 205 or lamp.score >= .30:
        # On a framed poster specular highlights can run down the two
        # outside columns. Require a neutral rim, continuous orange sides,
        # and a pale band separating the upper and lower areas of print.
        if (lamp.shape != 'arrow' or lamp.size_px < h+2 or w < 10
                or value.max() >= 235 or value[:, 1:-1].max() >= 195
                or ((value >= 205) & (sat >= 85)).any()
                or ((value >= 90) & (sat >= 95) & ((hue < 4) | (hue > 35))).any()
                or _dim_aperture(hue[:h], sat[:h], value[:h])):
            return False
        rim = (value[:h] >= 200) & (sat[:h] < 60)
        ink = (hue >= 6) & (hue <= 34) & (sat >= 60) & (value >= 100)
        center = np.s_[h//3:h-h//3, w//3:w-w//3]
        pale = (sat[middle] < 70) & (value[middle] >= 105)
        return bool(rim[:, (0, -1)].mean(axis=0).max() >= .5
                    and ink[1:h, (1, -2)].mean(axis=0).min() >= .85
                    and ink[h:].mean() >= .7 and ink[:h//3].mean() >= .55
                    and pale.mean(axis=1).max() >= .8 and np.median(sat[middle]) < 75
                    and sat[center].max() < 150 and value[center].max() <= np.median(value[h:])+20)
    if (np.median(value[:h]) < 130
            or ((value >= 115) & (sat >= 95) & ((hue < 4) | (hue > 36))).any()
            or ((value[middle] >= 115) & (sat[middle] >= 150)).any()
            or _dim_aperture(hue[:h], sat[:h], value[:h])):
        return False
    ink = (hue >= 6) & (hue <= 34) & (sat >= 60) & (value >= 100)
    margin = max(2, w//4)
    # Both vertical edges must frame a desaturated band. The same pigment
    # must fill the area below the proposed housing, with no local peak.
    left, right = ink[1:h, :margin], ink[1:h, -margin:]
    pale = (sat[middle] < 70) & (value[middle] >= 105)
    return bool(min(left.mean(axis=0).max(), right.mean(axis=0).max()) >= .85
                and ink[h:].mean() >= .60 and ink[:h//3].mean() >= .55
                and pale.mean(axis=1).max() >= .8 and np.median(sat[middle]) < 75
                and value[middle].max() <= np.median(value[h:])+20)


def _paired_stripes(image, box, hue, sat, val, *, neighbours=()):
    """Resolve the second printed face even when only one was boxed."""
    x, y, u, v = box
    w, h = u-x, v-y
    if (val.max() >= 210 or val[:, 1:-1].max() >= 175 or sat.max() >= 205
            or ((sat >= 95) & (val >= 100) & ((hue < 5) | (hue > 36))).any()):
        return False
    # A detector can clip one neutral border. Recover only that border
    # from the current image. Never crop a possible lens out of the box.
    left_cut, right_cut = ((sat >= 80) & (val >= 90))[:, (0, -1)].any(axis=0)
    if left_cut and right_cut:
        return False
    if left_cut or right_cut:
        x -= int(left_cut)
        u += int(right_cut)
        w = u-x
        aligned = _channels(image, (x, y, u, v))
        if aligned is None or w > 6:
            return False
        hue, sat, val = aligned
        if (val.max() >= 210 or val[:, 1:-1].max() >= 175 or sat.max() >= 205
                or ((sat >= 80) & (val >= 90))[:, (0, -1)].any()):
            return False
    # Look for a muted cool header above a narrow, two-tone print. A
    # uniform housing, a point source and a dark aperture must all fail.
    cap = (hue[:2, 1:-1] >= 95) & (hue[:2, 1:-1] <= 165) & (sat[:2, 1:-1] >= 30)
    ink = (hue >= 7) & (hue <= 32) & (sat >= 40) & (val >= 55)
    body = ink[h//4:-1, 1:-1]
    interior = val[h//4:-1, 1:-1]
    # A three-pixel header may lose one sample to the neutral seam.
    # Require an adjacent pair of cool pixels even on the narrowest box.
    if (not (cap[:, 1:] & cap[:, :-1]).any() or cap.mean(axis=1).max() < 2/3
            or not body.any(axis=1).all() or body.mean() < .7
            or body.mean(axis=0).max() < .85 or (interior < 105).mean() < .15
            or (interior >= 125).mean() < .3):
        return False
    # The two strips can be quantised to different widths. An independent
    # off box must touch the neutral seam, and have two columns of pigment
    # right through the centre without any localised source of light.
    for other in neighbours:
        if not other.relevant or other.color != 'off' or other.shape != 'unknown':
            continue
        a, b, c, d = map(round, other.box)
        if (max(x-c, a-u) != 0 or c-a != w-1 or c-a < 4
                or abs(y-b) > 1 or abs(v-d) > 1):
            continue
        neighbour = _channels(image, other.box)
        if neighbour is None or not _housing(*neighbour):
            continue
        nh, ns, nv = neighbour
        warm = (nh >= 10) & (nh <= 32) & (ns >= 65) & (nv >= 135)
        seam = 0 if a == u else -1
        if (nv.max() < 225 and ns.max() < 210 and ns[:, seam].max() < 90
                and warm[:, 1:-1].all(axis=0).sum() >= 2
                and np.median(nv[warm]) >= np.median(interior)+40
                and not ((ns >= 95) & (nv >= 100) & ((nh < 5) | (nh > 36))).any()
                and not _has_lens(*neighbour) and not _dim_aperture(*neighbour)):
            return True
    # Require two continuous, brighter columns on the neighbouring face,
    # bounded by neutral borders. A second signal lens vetoes the match.
    for left in (x-w, u):
        other = _channels(image, (left, y, left+w, v))
        if other is None:
            continue
        nh, ns, nv = other
        warm = (nh >= 10) & (nh <= 32) & (ns >= 65) & (nv >= 145)
        margins = ns[:, (0, -1)]
        if (nv.max() < 225 and ns.max() < 205 and (margins < 90).mean(axis=0).max() >= .9
                and not ((margins >= 130) & (nv[:, (0, -1)] >= 90)).any()
                and (warm.sum(axis=0) >= h-2).sum() >= 2
                and np.median(nv[warm]) >= np.median(interior)+40
                and not _has_lens(*other) and not _dim_aperture(*other)):
            return True
    return False


def _panel_without_lens(image, box, pad):
    """A single saturated, coloured or white aperture invalidates either panel."""
    x, y, u, v = map(round, box)
    roi = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if roi is None or pad < 1:
        return False
    hue, sat, val = roi
    face = tuple(channel[pad:-pad, pad:-pad] for channel in roi)
    if (val.max() >= 240 or sat.max() >= 210 or val[pad+1:-pad-1, pad+1:-pad-1].max() >= 230
            or ((val >= 230) & (sat >= 55)).any()
            or ((sat >= 90) & (val >= 95) & ((hue < 4) | (hue > 32))).any()
            or ((sat >= 165) & (val >= 210)).any()
            or _has_lens(*face) or _dim_aperture(*face)):
        return False
    # Compare against the surrounding pigment, including the upper
    # and lower sockets. A local peak vetoes a full-height ink vote.
    # Measure neighbours outside the classifier crop too. Replicating
    # its border can make the middle of a stroke look like a point source.
    ext = pad+2
    surround = _channels(image, (x-ext, y-ext, u+ext, v+ext))
    if surround is None:
        return False
    levels = surround[2]
    background = cv2.medianBlur(levels, 5)
    rim = np.ones((3, 3), np.uint8)
    rim[1, 1] = 0
    neighbour = cv2.dilate(levels, rim)
    peak = (cv2.subtract(levels, background) >= 45) & (cv2.subtract(levels, neighbour) >= 12)
    return not ((val >= 195) & peak[2:-2, 2:-2]).any()


def paired_surface_vote(image, lamp, lamps, pad):
    """Require two separate current faces before rejecting a full-height colour vote."""
    if (lamp.color != 'red' or lamp.shape not in ('arrow', 'arrow_left', 'arrow_right', 'digits')
            or not lamp.relevant or not 0. < lamp.score < .4):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (5 <= w <= 10 and 2*w <= h <= 4*w and lamp.size_px >= h+pad):
        return False
    adjacent = []
    for peer in lamps:
        if peer is lamp or not peer.relevant:
            continue
        a, b, r, d = map(round, peer.box)
        if 1 <= max(a-u, x-r) <= w and abs(b-y) <= .12*h and abs(d-v) <= .12*h:
            adjacent.append(peer)
    if (len(adjacent) != 1 or not adjacent[0].surface_verified
            or not _matching_amber_panel(image, lamp, adjacent, min_gap=1)
            or not _panel_without_lens(image, lamp.box, pad)
            or not _panel_without_lens(image, adjacent[0].box, pad)):
        return False
    hue, sat, val = _channels(image, lamp.box)
    if not _mixed_print(hue, sat, val) or val[1:-1, 1:-1].min() < 115 or np.median(val) < 170:
        return False
    ink = ((hue >= 4) & (hue <= 24) & (sat >= 45) & (val >= 110))[1:-1, 1:-1]
    return bool(ink.mean() >= .82 and ink.any(axis=1).all()
                and all(part.mean() >= .7 for part in np.array_split(ink, 3)))


def margin_amber_strip(image, lamp, lamps, pad):
    """Check ownership of a tall amber vote that only lights up in the margin."""
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if (lamp.color != 'yellow' or lamp.shape != 'unknown' or not lamp.relevant
            or not 0. < lamp.score < .3 or not 3 <= w <= 5 or not max(9, 1.75*w) <= h <= 4*w
            or lamp.size_px < h or pad < 2 or len(lamps) not in (1, 2)):
        return False
    peer = next((l for l in lamps if l is not lamp), None)
    if peer is not None and (not peer.surface_verified or peer.color != 'off'
                             or not peer.relevant or not 0. < peer.score < .35):
        return False
    # Inspect both original edges, including the top just outside the box.
    # A local coloured peak, saturated pixel or white core must survive.
    roi = _channels(image, (x-pad, y-pad, u+pad, v+pad))
    if roi is None:
        return False
    hue, sat, val = roi
    if (val.max() >= 220 or sat.max() >= 200 or val.min() < 50
            or ((sat >= 90) & (val >= 100) & ((hue < 5) | (hue > 36))).any()):
        return False
    face = np.s_[pad:-pad, pad:-pad]
    if val[face].max() >= 175 or sat[face].max() >= 180:
        return False
    warm = (hue >= 5) & (hue <= 35) & (sat >= 70) & (val >= 65)
    ink = warm[face]
    cap = (hue[:pad+2, pad:-pad] >= 95) & (hue[:pad+2, pad:-pad] <= 160) & (sat[:pad+2, pad:-pad] >= 35)
    if (not cap.any() or not (ink.sum(axis=0) >= .7*h).any()
            or ink.any(axis=1).mean() < .7 or ink[h//3:h-h//3].sum(axis=1).min() < 2):
        return False
    # The brighter pigment must continue above and below the central
    # aperture, on the same side as the independently observed panel.
    hot = warm & (val >= 175)
    for side, start in ((1, u), (-1, x-4)):
        margin = hot[pad:-pad, -pad:] if side == 1 else hot[pad:-pad, :pad]
        if margin.sum() < 3 or (hot[:, :-pad] if side == 1 else hot[:, pad:]).any():
            continue
        if peer is not None:
            a, t, r, b = map(round, peer.box)
            if abs(a-start) > 1 or abs(r-start-4) > 1 or abs(t-y) > 1 or abs(b-v) > 1:
                continue
        other = _channels(image, (start, y, start+4, v))
        if other is None:
            continue
        nh, ns, nv = other
        pigment = (nh >= 10) & (nh <= 32) & (ns >= 95) & (nv >= 125)
        if (ns.max() < 200 and nv.max() < 220 and nv.min() >= 65
                and not ((ns >= 90) & (nv >= 100) & ((nh < 5) | (nh > 36))).any()
                and (pigment & (nv >= 175)).all(axis=0).any()
                and (pigment.sum(axis=1) >= 2).mean() >= .8
                and np.median(nv[pigment]) >= np.median(val[face])+40):
            return True
    return False


def _continuous_pigment(image, face, neighbour):
    """Check the warmer member of a verified print pair, in either order."""
    if not neighbour.surface_verified:
        return False
    warm, cool = _channels(image, face), _channels(image, neighbour.box)
    if warm is None or cool is None:
        return False
    for hsv in (warm, cool):
        hue, sat, val = hsv
        if (_has_lens(*hsv) or _dim_aperture(*hsv) or val.max() >= 225 or sat.max() >= 200
                or ((sat >= 95) & (val >= 100) & ((hue < 5) | (hue > 36))).any()):
            return False
    hue, sat, val = cool
    cap = (95 <= hue) & (hue <= 165) & (sat >= 30)
    if not cap[:2, 1:-1].all() or not _small_print(*cool):
        return False
    hue, sat, val = warm
    ink = (7 <= hue) & (hue <= 32) & (sat >= 65) & (val >= 135)
    # Quantised borders can add one row at each end. The same two
    # columns must run through the entire interior. Include both borders
    # in the aperture veto above, and test each column for a local peak.
    third = len(val)//3
    core = val[:, 1:-1]
    return bool(core.shape[1] >= 2 and ink[1:-1, 1:-1].all()
                and np.median(core) > np.median(cool[2][:, 1:-1])+45
                and (core[third:-third].max(axis=0) <= np.maximum(
                    core[:third].max(axis=0), core[-third:].max(axis=0))).all())


def _narrow_strip_pair(image, box, lamps, *, current_pair):
    """Recheck a clipped edge only when both dim surfaces are present."""
    x, y, u, v = box
    for other in lamps:
        a, b, c, d = map(round, other.box)
        if (not other.relevant or other.color != 'off' or other.shape != 'unknown'
                or not 0. < other.score < .35 or max(x-c, a-u) != 4-(u-x)
                or c-a != 4 or abs(y-b) > 1 or abs(v-d) > 1):
            continue
        if current_pair and x > 0 and u < image.shape[1] and y > 0 and v < len(image) and (
                _continuous_pigment(image, box, other)):
            return True
        # Recover missing margins only. Neither face can lose a column
        # to the seam or have its colour sampled from the other one.
        left = a-5 if a >= u else c
        full = _channels(image, (left, y, left+5, v))
        second = _channels(image, other.box)
        if (full is None or second is None or not _housing(*second)
                or any(_has_lens(*roi) or _dim_aperture(*roi) for roi in (full, second))):
            continue
        hue, sat, val = full
        cap = (hue[:2, 1:-1] >= 95) & (hue[:2, 1:-1] <= 165) & (sat[:2, 1:-1] >= 30)
        ink = (hue >= 7) & (hue <= 32) & (sat >= 40) & (val >= 55)
        if (not cap.all() or val.max() >= 205 or sat.max() >= 205 or val[:, 1:-1].max() >= 175
                or not ink[3:-1, 2].all() or ink[3:-1, 1:4].mean() < .8
                or ((sat >= 95) & (val >= 100) & ((hue < 5) | (hue > 36))).any()):
            continue
        nh, ns, nv = second
        warm = (nh >= 10) & (nh <= 32) & (ns >= 65) & (nv >= 135)
        if (nv.max() < 225 and ns.max() < 205 and warm[:, 1:-1].mean() >= .9
                and not ((ns >= 95) & (nv >= 100) & ((nh < 5) | (nh > 36))).any()
                and np.median(nv) > np.median(val[:, 1:-1])+45):
            return True
    return False


def adjacent_ink_strips(image, lamp, lamps, *, current_pair=False):
    """Check a full-height colour vote on two very small, adjoining vertical prints."""
    if (lamp.color != "yellow" or lamp.shape != "unknown" or not 0. < lamp.score < .4
            or not lamp.relevant):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    # The detector returns fractional edges. Rounding both ends outwards
    # can add a row that was never part of the measured colour span.
    span = int(lamp.box[3]-lamp.box[1])
    if (3 <= w <= 4 and 10 <= h <= 13 and lamp.size_px >= h-2 and lamp.score < .33
            and abs(x+u-image.shape[1]) > .24*image.shape[1]
            and not any(other is not lamp and other.relevant and other.color != 'off' for other in lamps)
            and _narrow_strip_pair(image, (x, y, u, v), lamps, current_pair=current_pair)):
        return True
    if not (4 <= w <= 6 and max(10, 2*w) <= h <= 3*w and lamp.size_px >= min(h, span)
            and abs(x+u-image.shape[1]) > .24*image.shape[1]):
        return False
    hsv = _channels(image, lamp.box)
    if hsv is None:
        return False
    hue, sat, val = hsv
    if (not any(other is not lamp and other.relevant and other.color != 'off' for other in lamps)
            and _paired_stripes(image, (x, y, u, v), hue, sat, val,
                                neighbours=lamps if lamp.score < .3 else ())):
        return True
    # A cool cap and a continuous dull stripe bounded by neutral margins.
    # Even a single bright or highly saturated point can be a distant light.
    if (lamp.size_px < h or lamp.score >= .35 or val.max() >= 210 or sat.max() >= 185
            or sat[:, (0, -1)].max() >= 60
            or val[:, 1:-1].max() >= 180
            or ((sat >= 95) & (val >= 100) & ((hue < 5) | (hue > 36))).any()):
        return False
    cap = (hue[:2, 1:-1] >= 100) & (hue[:2, 1:-1] <= 160) & (sat[:2, 1:-1] >= 35)
    ink = (hue >= 8) & (hue <= 32) & (sat >= 50) & (val >= 65)
    body = ink[h//4:-1, 1:-1]
    if (not cap.all(axis=1).any() or not (body.sum(axis=1) >= 2).all()
            or not body.all(axis=0).any() or body.mean() < .80):
        return False
    for other in lamps:
        if (not other.relevant or other.color != "off" or other.shape != "unknown"
                or not 0. < other.score < .4):
            continue
        a, b, c, d = map(round, other.box)
        if not (0 <= max(x-c, a-u) <= 1 and abs(c-a-w) <= 1
                and abs(y-b) <= 1 and abs(v-d) <= 1):
            continue
        neighbour = _channels(image, other.box)
        if neighbour is None or not _small_print(*neighbour):
            continue
        nh, ns, nv = neighbour
        warm = (nh >= 10) & (nh <= 32) & (ns >= 70) & (nv >= 120)
        if (nv.max() < 225 and ns.max() < 205 and (warm.sum(axis=0) >= .8*(d-b)).sum() >= 2
                and not _has_lens(*neighbour) and not _dim_aperture(*neighbour)):
            return True
    return False


def narrow_cool_print(image, lamp):
    """Require the two warm ends and a muted centre even on narrow turn votes."""
    if (lamp.color != 'yellow' or not lamp.relevant or not 0. < lamp.score < .35
            or lamp.shape not in ('unknown', 'arrow_left', 'arrow_right', 'arrow')):
        return False
    x, y, u, v = map(round, lamp.box)
    w, h = u-x, v-y
    if not (7 <= w < 10 and 2.5*w <= h <= 3.5*w and abs(x+u-image.shape[1]) > .3*image.shape[1]
            and (lamp.size_px >= h or (lamp.shape == 'unknown' and lamp.size_px == 0.))):
        return False
    hsv = _channels(image, (x-2, y-2, u+2, v+2))
    if hsv is None:
        return False
    hue, sat, val = hsv
    if (val.max() >= 230 or ((sat >= 175) & (val >= 110)).any()
            or ((sat >= 100) & (val >= 120) & ((hue < 4) | (hue > 36))).any()):
        return False
    return _cool_center_print(*(a[2:-2, 2:-2] for a in hsv), narrow=True)


def paired_printed_amber(image, lamp, lamps):
    """Recognize adjacent printed panels with no independent lamp aperture."""
    if (image is None or lamp.color != 'yellow' or lamp.shape != 'unknown'
            or lamp.score >= .55):
        return False
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    if w < 6 or h < 2*w:
        return False
    hsv = _channels(image, (x, y, right, bottom))
    if hsv is None or _has_lens(*hsv) or _dim_aperture(*hsv) or not _mixed_print(*hsv):
        return False
    if w < 9:
        # At this scale the fallback colour can come entirely from
        # reddish ink. A real colour component, dark slot or small
        # central highlight must still keep its vote.
        hue, sat, value = hsv
        rust = (hue <= 20) & (sat >= 45) & (value >= 120)
        if (not 0. < lamp.score < .35 or lamp.size_px or h > 3*w
                or value.max() >= 215 or value[:-1, 1:-1].min() < 125
                or sat[:, 2:-2].max() >= 175 or ((sat >= 150) & (value >= 185)).any()
                or ((sat >= 100) & ((hue > 35) | (hue < 4))).any()
                or rust.mean() < .80 or not rust[:-1, 1:-1].any(axis=1).all()):
            return False
    return _matching_amber_panel(image, lamp, lamps)


def _matching_amber_panel(image, lamp, lamps, *, min_gap=2):
    x, y, right, bottom = map(round, lamp.box)
    w, h = right-x, bottom-y
    # Confirm a matching off box beside the mixed pigment. The boxes must
    # occupy separate panels at the same height, with a gap between them.
    for other in lamps:
        if not other.relevant or other.color != 'off' or other.shape != 'unknown':
            continue
        a, b, c, d = map(round, other.box)
        gap = max(x-c, a-right)
        if (not min_gap <= gap <= w or not .7*w <= c-a <= 1.3*w
                or abs(y-b) > .12*h or abs(bottom-d) > .12*h):
            continue
        neighbour = _channels(image, (a, b, c, d))
        if (neighbour is not None and not _has_lens(*neighbour) and not _dim_aperture(*neighbour)
                and _diffuse_amber_panel(*neighbour)):
            return True
    return False


def paired_caption(image, lamp, lamps, pad):
    """Verify a cropped, full-height colour vote against a second printed face.

    A caption has a pale band between two dark strokes. Require that whole
    pattern at a different height on the adjacent panel, independently in
    brightness and saturation. Matching the colour of the backing is not
    enough. Reject a point source anywhere in the classifier footprint.
    """
    if (image is None or pad < 1 or len(lamps) != 2 or lamp.color != 'yellow'
            or lamp.shape not in ('arrow', 'arrow_left', 'arrow_right')
            or not lamp.relevant or not 0. < lamp.score < .30):
        return False
    peer = lamps[1] if lamp is lamps[0] else lamps[0]
    if (not any(l is lamp for l in lamps) or peer is lamp or not peer.relevant
            or peer.color != 'off' or peer.shape != 'unknown' or not lamp.score < peer.score < .6):
        return False
    x, y, r, b = map(round, lamp.box)
    a, top, u, end = map(round, peer.box)
    w, h = r-x, b-y
    if not (9 <= w <= 16 and 1.5*w <= h <= 2.25*w and lamp.size_px >= h+2*pad
            and abs(x+r-image.shape[1]) > .30*image.shape[1]
            and w <= u-a <= 1.3*w and 1.4*h <= end-top <= 2*h
            and abs(top-y) <= 1 and .3*w <= max(a-r, x-u) <= w
            and min(x, a, top, y, image.shape[1]-u, image.shape[1]-r, len(image)-end) >= pad):
        return False
    # Outside the detector rectangle a pale wall may be brighter than
    # the sign. A white spot there must belong to an extended background.
    # Measure the complete neighbourhood even at corners of the classifier
    # crop. Do not pad with replicated pixels or count the point itself as
    # independent support. At an image edge we lack that evidence.
    margin = pad + 1
    surround = _channels(image, (x-margin, y-margin, r+margin, b+margin))
    if surround is None:
        return False
    hue, sat, val = (c[1:-1, 1:-1] for c in surround)
    bright = (surround[1] < 65) & (surround[2] >= 195)
    support = cv2.boxFilter(bright.astype(np.uint8), -1, (3, 3), normalize=False,
                            borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1]
    if (val.max() >= 240 or ((val >= 210) & (sat >= 65)).any()
            or ((val >= 215) & (support < 3)).any() or ((val >= 115) & (sat >= 220)).any()
            or ((val >= 125) & (sat >= 80) & ((hue < 4) | (hue > 40))).any()):
        return False
    face = tuple(c[pad:-pad, pad:-pad] for c in (hue, sat, val))
    other = _channels(image, peer.box)
    for channels in (face, other):
        hh, ss, vv = channels
        # A weak intensity peak can lie on a broad saturated stroke. Require
        # neighbours with the same chroma, never just similarly bright ones.
        peak = vv.astype(np.int16) - cv2.medianBlur(vv, 5)
        pigment = (ss >= 175) & (hh >= 8) & (hh <= 32) & (vv >= 120)
        ink = cv2.boxFilter(pigment.astype(np.uint8), -1, (3, 3), normalize=False,
                            borderType=cv2.BORDER_CONSTANT)
        ring = np.ones((3, 3), np.uint8)
        ring[1, 1] = 0
        isolated = vv.astype(np.int16) - cv2.dilate(vv, ring) >= 15
        possible_point = (ss >= 100) & (vv >= 120) & (peak >= 20) & isolated
        if (_has_lens(*channels) or _dim_aperture(*channels) or vv.max() >= 235
                or vv[:, 1:-1].max() >= 210 or ((ss >= 70) & (vv >= 210)).any()
                or ((ss >= 100) & (vv >= 120) & (peak >= 40)).any()
                or (possible_point & ((ink < 4) | ~pigment)).any()
                or ((ss >= 190) & (vv >= 180)).any()
                or ((ss >= 80) & (vv >= 160) & ((hh < 4) | (hh > 40))).any()
                or ((ss >= 75) & (vv >= 105) & ((hh <= 40) | (hh >= 170))).mean() < .5):
            return False
    _, saturation, value = face
    band = (saturation < 80) & (value >= 125)
    centre = np.s_[h//6:2*h//3, 1:-1]
    dark = (value[centre] < 100).sum(axis=1)
    pale = band[centre].sum(axis=1)
    if not any(pale[i] >= .6*(w-2) and dark[:i].max() >= 3 and dark[i+1:].max() >= 3
               for i in range(2, len(pale)-2)):
        return False
    matches = [cv2.matchTemplate(sample, template[centre], cv2.TM_CCOEFF_NORMED)
               for sample, template in zip(other[1:], face[1:])]
    _, peak, _, (col, row) = cv2.minMaxLoc(np.minimum(*matches))
    return bool(peak >= .65 and row >= h//6+w*.7 and 0 < col <= (u-a)-(w-2))


def _printed_caption(hue, sat, value):
    """Separate broad pigment with a horizontal caption from an amber aperture.

    A whole-box colour vote can include small saturated strokes. Require
    extensive ink in all three thirds, a pale horizontal strip and dark
    print. Preserve white, coloured and locally emissive sources.
    """
    h, w = value.shape
    if w < 16 or not 1.8*w <= h <= 3.2*w:
        return False
    warm = (hue >= 4) & (hue <= 36) & (sat >= 70) & (value >= 140)
    if (warm.mean() < .65 or min(third.mean() for third in np.array_split(warm, 3)) < .5
            or (value < 100).mean() < .06 or (value[~warm] >= 230).any()
            or ((sat >= 210) & (value >= 225)).any()
            or ((sat >= 90) & (value >= 165) & ((hue < 4) | (hue > 40))).any()):
        return False
    # Keep even dim saturated sources when they differ from the local
    # background. A coloured stroke alone is not an emission peak.
    vivid = (sat >= 210) & (value >= 120)
    median = cv2.medianBlur(value, 5)
    sockets = np.s_[:, w//4:w-w//4]
    if (value.astype(np.int16)-median)[sockets][vivid[sockets]].max(initial=0) >= 25:
        return False
    pale = (sat < 65) & (value >= 130) & (value < 230)
    _, _, stats, _ = cv2.connectedComponentsWithStats(pale.astype(np.uint8))
    return any(0 < x and x+width < w and h*.1 < y < h*.9 and width >= .45*w
               and 2 <= height <= width/3 and area >= .6*width*height
               for x, y, width, height, area in stats[1:])


def is_amber_surface(image, box, *, fallback, score):
    """Colour support alone cannot resolve an aperture on a tall warm object."""
    hsv = _channels(image, box)
    if hsv is None or _has_lens(*hsv):
        return False
    hue, sat, value = hsv
    h, w = value.shape
    if (fallback and abs(box[0]+box[2]-image.shape[1]) > .3*image.shape[1]
            and _printed_caption(hue, sat, value)):
        return True
    # The padded colour crop may include an illuminated sign beside an
    # otherwise dark opening. Check the original detector footprint. Even
    # one saturated warm sample, a bright core or a dim lens vetoes removal.
    if (not fallback and score < .25 and 5 <= w <= 9 and 1.8*w <= h <= 3*w
            and (value < 65).mean() > .60 and value.max() < 225
            and not ((value >= 100) & (sat >= 100)).any()
            and not (value[h//3:h-h//3, w//3:w-w//3] >= 190).any()
            and np.count_nonzero(value >= 190) <= 1
            and not _dim_aperture(*hsv)):
        return True
    if w >= 8 and h >= 1.6*w:
        # A single saturated pixel or a flat rectangular ink patch can
        # otherwise bypass all surface checks, even beside a real signal.
        mixed = fallback and score < .7 and _mixed_print(*hsv)
        if _dim_aperture(hue, sat, value, mixed=mixed):
            return False
        if mixed:
            return True
        if fallback and score < .35 and _cool_center_print(*hsv):
            return True
        if not fallback and score < .35 and _edge_glare(*hsv):
            return True
        if not fallback and score < .4 and _faded_print(*hsv):
            return True
    return (_printed_yellow_panel(*hsv)
            or _diffuse_amber_panel(*hsv) or _housing(*hsv) or _small_print(*hsv))


def _cool_center_print(hue, sat, value, *, narrow=False):
    """Two broad warm bands around a muted blue graphic, without a lit aperture."""
    h, w = value.shape
    if w < (7 if narrow else 10) or h < 2*w:
        return False
    middle = np.s_[h//3:h-h//3, 1:-1]
    if (sat[middle].max() >= 120 or value[middle].max() >= 215 or value[middle].min() < 75
            or ((sat >= 150) & (value >= 65))[1:-1, 1:-1].any()):
        return False
    cool = (hue >= 90) & (hue <= 150) & (sat >= 12) & (sat <= 80)
    warm = (hue >= 6) & (hue <= 30) & (sat >= 60) & (value >= 120)
    quarter = h//4
    upper, lower = warm[:quarter, 1:-1].mean(), warm[-quarter:, 1:-1].mean()
    center = np.s_[2*h//5:h-2*h//5, w//4:w-w//4]
    spot = ((hue <= 38) | (hue >= 160)) & (sat >= 50)
    if cool[middle].mean() < .5 or min(upper, lower) < .45 or (upper+lower)/2 < .65:
        return False
    # Allow fading from the edge only. An independent coloured sample
    # or a local peak in either brightness or saturation vetoes removal.
    edge = warm & (sat >= 75)
    edge[center] = False
    kernel = np.ones((3, 3), np.uint8)
    brighter = cv2.dilate(np.where(edge, value, 0), kernel)
    stronger = cv2.dilate(np.where(edge, sat, 0), kernel)
    return not (spot & ((value >= brighter) | (sat >= stronger)))[center].any()


def _faded_print(hue, sat, value):
    """A pale vertical stripe beside a low-chroma print can resemble an arrow."""
    h, w = value.shape
    if h < 2*w:
        return False
    # Preserve even a single saturated or bright sample in the aperture.
    mid = np.s_[h//3:h-h//3, w//4:w-w//4]
    if sat[mid].max() >= 120 or value[mid].max() >= 215:
        return False
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (value >= 65)
    pale = (sat < 60) & (value >= 185)
    edges = np.r_[pale[:, :w//3].T, pale[:, w-w//3:].T]
    return (edges.mean(axis=1).max() >= .4 and ink.mean() >= .25
            and ink.any(axis=1).mean() >= .85 and (sat[:, 1:-1] < 120).mean() >= .9)


def _ink_fleck(hue, sat, value, component):
    """Check a tiny saturation spike against the immediately adjacent ink."""
    if not ((hue[component] >= 6) & (hue[component] < 14)
            & (sat[component] < 240) & (value[component] < 205)).all():
        return False
    ring, matching = _ink_neighbours(hue, sat, value, component)
    neighbours = value[ring]
    return (matching.mean() >= .33 and value[component].max() <= neighbours.max()
            and abs(np.median(value[component]) - np.median(neighbours)) <= 20)


def _dim_aperture(hue, sat, value, *, mixed=False):
    """Protect compact saturated lenses that lack a bright white core."""
    h, w = value.shape
    warm = (sat >= 210) & (value >= 120) & (hue <= 38)
    if not warm[h//3:h-h//3, w//4:w-w//4].any():
        return False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(warm.astype(np.uint8))
    for label, (bounds, (x, y)) in enumerate(zip(stats[1:], centers[1:]), 1):
        _, _, width, height, area = bounds
        if not (w//4 <= x < w-w//4 and h//3 <= y < h-h//3):
            continue
        if area < 3 or min(width, height) < 2:
            continue
        # The fallback colour classifier can pick up texture on red-orange
        # prints. Check every other component independently for a real lens.
        if mixed:
            # A diagonal stroke can occupy three rows with exactly one
            # sample per row. Require the same unbroken pigment around it,
            # without a bright core elsewhere on the print.
            stroke = (width == 2 and height == area == 3 and w >= 10
                      and not ((value >= 205) & (sat >= 100)).any()
                      and (labels == label).sum(axis=1).max() == 1)
            if (width == height == 2 or stroke) and _ink_fleck(hue, sat, value, labels == label):
                continue
        # Keep tiny unresolved cores. A larger solid block filling all
        # four corners has no curved boundary separating a lens from print.
        if min(width, height) >= 4 and area == width * height:
            continue
        return True
    return False


def _mixed_print(hue, sat, value):
    """Require both inks across a bright surface, without a middle intensity peak."""
    h, w = value.shape
    if h < 2*w:
        return False
    red = ((hue < 12) | (hue >= 160)) & (sat >= 60) & (value >= 120)
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (value >= 65)
    warm = red | ink
    third = h//3
    center = value[third:-third, 1:-1]
    return (red.mean() >= .2 and ink.mean() >= .2 and warm.mean() >= .55
            and warm.any(axis=1).mean() >= .9 and (value >= 100).mean() >= .9
            and np.median(value) >= 160 and center.max() < 240
            and center.max() < np.percentile(np.vstack((value[:third], value[-third:])), 95)+20)


def _edge_glare(hue, sat, value):
    """A bright border outside a continuous, dull vertical stripe has no lamp peak."""
    h, w = value.shape
    if h < 2*w or w > 12:
        return False
    third = h//3
    mid = np.s_[third:-third, 1:-1]
    if value[mid].max() >= 175 or sat[mid].max() >= 185:
        return False
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (value >= 65)
    glint = (value >= 205) & (sat < 60)
    edge = glint[:third].any(axis=0) & glint[-third:].any(axis=0)
    return bool((edge[0] or edge[-1]) and not glint[:, 2:-2].any()
                and ink.any(axis=1).mean() >= .75 and ink.mean() >= .4
                and (ink.sum(axis=0) >= .65*h).sum() >= 2)


def _housing(hue, sat, val):
    """A side/rear view of a yellow signal casing has no isolated lit lens."""
    h, w = hue.shape
    if w < 3 or h < 8 or h < 1.7*w:
        return False
    amber = (hue >= 12) & (hue <= 38) & (sat >= 50) & (val >= 110)
    if (amber.mean() < .65 or amber.any(axis=1).mean() < .90 or (val < 65).mean() > .15):
        return False
    # Preserve bright, compact cores in the central third.
    core = (val >= 225) & (sat < 55)
    return not core[h//3:2*h//3, w//4:w-w//4].any()


def _has_lens(hue, sat, val):
    """Preserve a compact luminous center against a similarly colored housing."""
    h, w = hue.shape
    if w < 3 or h < 1.55*w:
        return False
    mid = np.s_[h//3:h-h//3, w//4:w-w//4]
    background = np.median(np.vstack((val[:h//4], val[-h//4:])))
    if h >= 8 and w <= 7:
        # On a tiny housing the outermost rows can be entirely background.
        # Compare the same central columns above and below the candidate
        # aperture, so one continuous yellow strip is not a local peak.
        columns = slice(w//4, w-w//4)
        upper = val[1:h//3, columns]
        lower = val[h-h//3:-1, columns]
        background = max(background, min(np.median(upper), np.median(lower)))
    lens = ((hue >= 14) & (hue <= 34) & (sat >= 60)) | ((val >= 215) & (sat < 60))
    return np.count_nonzero(lens[mid] & (val[mid] >= max(205., background+45.))) >= 3


def _small_print(hue, sat, val):
    """Distant vertical banners have a dull face spanning the full housing."""
    h, w = hue.shape
    if not 4 <= w <= 8 or not max(10, 1.7*w) <= h <= 16:
        return False
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (val >= 65)
    # On an oblique casing the same narrow stripe reaches both ends.
    # A centre pixel with its own colour or intensity peak still vetoes
    # rejection, even if it is too small for the usual aperture test.
    if w <= 7 and h >= 2*w:
        middle = np.s_[h//3:h-h//3, 1:-1]
        ends = np.vstack((val[:h//3, 1:-1], val[-(h//3):, 1:-1]))
        stripe = ink & (val >= 100)
        if ((stripe.sum(axis=0) >= .85*h).sum() >= 2 and stripe[1:-1].any(axis=1).all()
                and sat[middle].max() < 200 and val[middle].max() < 225
                and not ((val[middle] >= 215) & (sat[middle] < 60)).any()
                and val[middle].max() <= np.median(ends) + 25):
            return True
    # A bright edge at the base of a small rust-coloured banner can
    # survive the whole-box test. Still veto a lit middle aperture.
    rust = (hue >= 6) & (hue <= 19) & (sat >= 65) & (val >= 95)
    if (rust.mean() >= .75 and ink.any(axis=1).mean() >= .9 and
            val[h//4:h-h//4].max() < 205 and val.max() < 235):
        return True
    return (val[:,1:-1].max() < 215 and val[h//3:2*h//3].max() < 220
            and ink.any(axis=1).mean() >= .80 and ink.mean() >= .36)


def _printed_yellow_panel(hue, saturation, value):
    """Distinguish vertical printed surfaces from a compact amber lens."""
    height, width = hue.shape
    if width < 6 or height < 16 or height < 1.4*width:
        return False
    amber = (hue >= 14) & (hue <= 34) & (saturation >= 60) & (value >= 120)
    ink = (hue >= 12) & (hue <= 37) & (saturation >= 52) & (value >= 65)
    bright = (value >= 220) & (amber | (saturation < 60))
    # Autoware can return amber for a board rejected by the padded ROI
    # classifier. A multicolour vertical print can have narrow ochre bands
    # down both halves even when neither band fills the whole rectangle.
    # Require a bright background throughout, and preserve a local aperture.
    if (height >= 1.8*width and ink.mean() >= .26 and ink.any(axis=1).mean() >= .90
            and (value >= 100).mean() >= .75 and np.median(value) >= 145):
        middle = np.s_[height//3:height-height//3, width//4:width-width//4]
        if not bright[middle].any() and value[middle].max() < np.median(value)+55:
            return True
    # A detector can crop the bottom off a banner. Require a dull middle
    # with no compact lens and a persistent vertical strip of pigment.
    if height < 1.6 * width:
        middle = np.s_[height//4:height-height//4, width//4:width-width//4]
        return bool(ink.mean() >= .4 and ink.any(axis=1).mean() >= .85
                    and ink.mean(axis=0).max() >= .75 and value[middle].max() < 145
                    and not np.any(amber & (value >= 200)))
    if not bright.any() and not np.any(amber & (value >= 200)):
        return bool(np.mean(ink.any(axis=1)) >= .55)
    margin = (width + 3) // 4
    center_rows = np.mean(ink[:, margin:width-margin].any(axis=1))
    if center_rows < .50 or bright[height//4:height-height//4, width//4:width-width//4].any():
        return False
    orange_print = ink & (hue <= 19)
    if center_rows >= .90 and ink.mean() >= .65 and orange_print.mean() >= .30:
        return True
    blue = (hue >= 100) & (hue <= 150) & (saturation >= 30) & (value >= 35)
    return bool(blue[:height//3].mean() >= .20 and ink.mean() >= .18
                and ink[height//3:2*height//3].mean() >= .30)


def _diffuse_amber_panel(hue, sat, value):
    """A long, nearly solid strip of pigment has no distinct illuminated lens."""
    h, w = hue.shape
    if w < 5 or h < 14 or h < 1.75*w:
        return False
    ink = (hue >= 12) & (hue <= 37) & (sat >= 52) & (value >= 65)
    # Keep white cores and bright or compact coloured lenses, including dim signals.
    # Test for an elongated coloured surface. A compact lens in the
    # middle third, even blurred, should never meet the aspect test.
    rows = np.flatnonzero(ink.mean(axis=1) >= .5)
    if len(rows) < max(1.4*w, .55*h) or ink.mean() < .45:
        return False
    core = (value >= 215) & (sat < 60)
    margin = max(1, w//3)
    if core[h//5:h-h//5, margin:w-margin].any() or np.mean(value >= 230) > .12:
        return False
    return bool(np.ptp(rows)+1 >= max(1.5*w, .55*h))
