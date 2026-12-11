"""Conservative output-only correction for a vehicle track that is much too narrow."""
from __future__ import annotations

from .occlusion_support import box_overlap


VEHICLES = frozenset(('car', 'truck', 'bus'))


def observed_vehicle_edges(track_box, rows, index, names, shape, mask=None):
    """Return corrected xyxy or None. `index` is the tracker's current input index.

    Use the model score (not the boosted association score). Never invent a box
    or a track, and leave the filtered vertical geometry and tracker state alone.
    """
    row = rows[index]
    if names[int(row[5])] not in VEHICLES or not row[4] >= .80:
        return None
    x1, y1, x2, y2 = map(float, row[:4]); l, t, r, b = map(float, track_box)
    w, h = x2-x1, y2-y1
    if not (h >= 24 and w >= 32 and 0 < r-l <= w/1.5 and x1 <= l < r <= x2):
        return None
    height, width = shape[:2]
    if not (x1 >= 2 and y1 >= 2 and x2 <= width-3 and y2 <= height-3
            and max(abs(t-y1), abs(b-y2)) <= .15*h and b > t):
        return None
    if box_overlap(mask, row[:4]) > 0:
        return None
    # Another screened observation inside or behind the proposed wider box
    # makes it unclear whose edges were measured (containment matters, not just IoU).
    for j, other in enumerate(rows):
        if j == index:
            continue
        a, c, d, e = map(float, other[:4])
        area = (d-a)*(e-c)
        overlap = max(0., min(x2, d)-max(x1, a))*max(0., min(y2, e)-max(y1, c))
        if area > 0 and overlap >= .25*min(w*h, area):
            return None
    return x1, t, x2, b
