"""Check the *final fitted* verge against this frame's unfilled pavement probabilities."""
from __future__ import annotations

import cv2
import numpy as np

# Ground distances along the inward normal, in fractions of the reference road width.
_OFFSETS = np.arange(-16, 17) / 100.


def _probe(pts, paved, cam, excluded_boxes):
    h, w = paved.shape
    u, v = cam.ground_to_image(*pts.reshape(-1, 2).T)
    # Inverse of the pixel-centre mapping used when extracting the contour.
    u = ((u.reshape(pts.shape[:2]) + .5) * (w / cam.width) - .5).astype(np.float32)
    v = ((v.reshape(pts.shape[:2]) + .5) * (h / cam.height) - .5).astype(np.float32)
    valid = (u >= 0) & (u < w-1) & (v >= 0) & (v < h-1)
    for x1, y1, x2, y2 in excluded_boxes:
        # Same working-pixel margin as candidate extraction. Erased vehicle / wiper
        # pixels must not be mistaken for positive evidence of a non-paved shoulder.
        valid &= ~((u >= x1*w/cam.width-4) & (u <= x2*w/cam.width+4) &
                   (v >= y1*h/cam.height-4) & (v <= y2*h/cam.height+4))
    p = cv2.remap(paved, np.where(valid, u, -1), np.where(valid, v, -1), cv2.INTER_LINEAR)
    valid &= np.isfinite(p)
    return u, v, valid, p


def _bracket(edge, inward, width, paved, cam, excluded_boxes):
    pts = edge[:, None, :] + (width * _OFFSETS[None, :, None]) * inward[:, None, :]
    u, v, valid, p = _probe(pts, paved, cam, excluded_boxes)
    mid = len(_OFFSETS)//2
    valid[:, :mid+1] = np.logical_and.accumulate(valid[:, mid::-1], axis=1)[:, ::-1]
    valid[:, mid:] = np.logical_and.accumulate(valid[:, mid:], axis=1)

    # Require three successive samples spanning at least one working pixel on
    # each bank. A single hot pixel or reversed/multiple strong edges do not count.
    banks = (valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:] &
             (np.hypot(u[:, 2:]-u[:, :-2], v[:, 2:]-v[:, :-2]) >= 1.))
    low = (p <= .30); high = (p >= .80)
    outside = banks & low[:, :-2] & low[:, 1:-1] & low[:, 2:]
    inside = banks & high[:, :-2] & high[:, 1:-1] & high[:, 2:]
    # Tightest bracket supported by BOTH banks; if the first interior is before
    # the last exterior, the section contains a reversal or several boundaries.
    lo = np.max(np.where(outside, _OFFSETS[2:], -np.inf), axis=1)
    hi = np.min(np.where(inside, _OFFSETS[:-2], np.inf), axis=1)
    ok = np.isfinite(lo) & np.isfinite(hi) & (lo < hi)
    return np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)


def verge_observations(edge, inward, width, paved, cam, excluded_boxes=(), *, check_width=False):
    """Bracket the fitted edge and optionally test a fallback width against BOTH current banks.

    All offsets are fractions of the reference width along the same ground normal.
    Missing evidence is NaN, not zero error. Nothing here changes the selected road.
    """
    paved = np.asarray(paved, dtype=np.float32)
    lo, hi = _bracket(edge, inward, width, paved, cam, excluded_boxes)
    bounds = np.column_stack([np.maximum(0., np.maximum(lo, -hi)), np.maximum(abs(lo), abs(hi))])
    if not check_width:
        return bounds, None
    errors = np.full(len(edge), np.nan)
    first = np.flatnonzero(np.isfinite(hi))
    if len(first):
        far_lo, far_hi = _bracket(edge[first]+width*inward[first], -inward[first], width,
                                  paved, cam, excluded_boxes)
        # The opposite bracket uses the reverse normal. The observed width is
        # in [1-hi-far_hi, 1-lo-far_lo]; do not treat the nominal width as measured.
        worst = np.maximum(abs(hi[first]+far_hi), abs(lo[first]+far_lo))
        keep = np.isfinite(worst) & (worst <= .15)
        ids = first[keep]
        if len(ids):
            # Two disjoint paved strips are not one road. Check the ENTIRE cross
            # section between the measured inner banks, at working-pixel density.
            start, end = hi[ids], 1.-far_hi[keep]
            steps = int(np.ceil(np.hypot(*paved.shape)))+1
            offsets = start[:, None]+(end-start)[:, None]*np.linspace(0., 1., steps)
            pts = edge[ids, None, :]+width*offsets[..., None]*inward[ids, None, :]
            u, v, valid, prob = _probe(pts, paved, cam, excluded_boxes)
            dense = np.hypot(np.diff(u), np.diff(v)).max(axis=1) <= 1.
            clear = dense & np.all(valid & (prob >= .80), axis=1)
            errors[ids[clear]] = worst[keep][clear]
    return bounds, errors


def transition_bounds(edge, inward, width, paved, cam, excluded_boxes=()):
    """Return minimum/maximum plausible absolute edge displacements, in road widths."""
    return verge_observations(edge, inward, width, paved, cam, excluded_boxes)[0]
