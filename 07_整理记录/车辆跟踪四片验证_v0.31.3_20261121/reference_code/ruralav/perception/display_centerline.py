"""Causal filtering of the optional cyan overlay, never of planner input."""
import math
import numpy as np


class DisplayCenterline:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.t = None

    def update(self, road, t, width, height, mask):
        points = road.center_px
        if points is None or road.status not in ('ok', 'low', 'hold') or mask is None:
            self.reset()
            return points
        pts = np.asarray(points, dtype=float)
        # A hook / interrupted polyline has no unique x at a given row. Do not
        # sort and join unrelated branches, or interpolate across a missing row.
        if len(pts) < 2 or not np.isfinite(pts).all():
            self.reset()
            return points
        reverse = pts[0, 1] > pts[-1, 1]
        q = pts[::-1] if reverse else pts
        if np.any(np.diff(q[:, 1]) <= 0):
            self.reset()
            return points
        dt = t-self.t if self.t is not None else 0.
        prev = self.last
        self.t = t
        out = q.copy()
        if prev is not None and 0 < dt <= .25:
            # Contract immediately if observations shorten. Ease in added length;
            # neither endpoint may ever extend past this frame's recognised line.
            lo, hi = q[0, 1], q[-1, 1]
            if min(hi, prev[-1, 1])-max(lo, prev[0, 1]) > .04*height:
                a = -math.expm1(-dt/.15)
                lo += (1-a)*max(0., prev[0, 1]-lo)
                hi -= (1-a)*max(0., hi-prev[-1, 1])
                rows = np.r_[lo, q[(q[:, 1]>lo)&(q[:, 1]<hi), 1], hi]
                raw = np.interp(rows, q[:, 1], q[:, 0])
                overlap_rows = np.clip(rows, prev[0, 1], prev[-1, 1])
                delta = np.interp(overlap_rows, prev[:, 1], prev[:, 0]) - np.interp(overlap_rows, q[:, 1], q[:, 0])
                # Fade the displacement over a newly visible tip. Switching
                # from smoothed x to raw x in one row creates an artificial kink.
                fade = np.clip(1-np.abs(rows-overlap_rows)/(.06*height), 0., 1.)
                # Limit lag on genuine changes, and use only currently visible
                # pavement for shifted samples (do not pull the overlay off-road).
                x = raw+(1-a)*fade*np.clip(delta, -.075*width, .075*width)
                mh,mw = mask.shape
                col = np.clip(np.rint(x*mw/width).astype(int),0,mw-1)
                row = np.clip(np.rint(rows*mh/height).astype(int),0,mh-1)
                keep = ((x>=0)&(x<width)&(rows>=0)&(rows<height)&(mask[row,col]!=0))
                out = np.column_stack((np.where(keep,x,raw),rows))
        self.last = out
        return out[::-1] if reverse else out
