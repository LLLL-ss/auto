"""Separate amber lenses from housing paint and signs in the unpadded camera ROI."""
from __future__ import annotations

import cv2
import numpy as np


def _channels(image, box):
    x, y, right, bottom = map(round, box)
    if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        return None
    return cv2.split(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV))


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


def is_amber_surface(image, box, *, fallback, score):
    """Colour support alone cannot resolve an aperture on a tall warm object."""
    hsv = _channels(image, box)
    if hsv is None or _has_lens(*hsv):
        return False
    hue, sat, value = hsv
    h, w = value.shape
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


def _cool_center_print(hue, sat, value):
    """Two broad warm bands around a muted blue graphic, without a lit aperture."""
    h, w = value.shape
    if w < 10 or h < 2*w:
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
    ring = (cv2.dilate(component.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0) & ~component
    neighbours = value[ring]
    matching = ((np.abs(hue[ring].astype(np.int16) - np.median(hue[component])) <= 5)
                & (sat[ring] >= 60) & (neighbours >= 120))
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
        if mixed and width == height == 2 and _ink_fleck(hue, sat, value, labels == label):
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
