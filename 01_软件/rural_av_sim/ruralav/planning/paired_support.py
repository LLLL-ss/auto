"""Current scan-row evidence for resolving an inferred approach vs a measured road."""
from __future__ import annotations

import cv2
import numpy as np


def _paired_section(road, v, cam):
    # Interpolate two adjacent scan rows, never across missing rows or off-image edges.
    data = (road.rows_v, road.left_u, road.right_u, road.left_ok, road.right_ok, road.row_w)
    if any(a is None for a in data):
        return None
    rows, left, right, lok, rok, weights = map(np.asarray, data)
    if rows.ndim != 1 or any(a.shape != rows.shape for a in (left, right, lok, rok, weights)):
        return None
    order = np.argsort(rows)
    j = np.searchsorted(rows[order], v)
    if not 0 < j < len(rows):
        return None
    ix = order[j-1:j+1]
    span = np.diff(rows[ix])[0]
    if (not 0 < span <= .04*cam.height or not np.all(lok[ix] & rok[ix])
            or not np.all(weights[ix] > 0) or not np.all((0 < left[ix]) & (left[ix] < right[ix])
                                                           & (right[ix] < cam.width-1))):
        return None
    return np.interp(v, rows[ix], left[ix]), np.interp(v, rows[ix], right[ix])


def paired_over_connector(road, primary, single, primary_tracker, single_tracker, t, fraction):
    """Prefer measured placement only when the single-verge target precedes its observed segment.

    Passing a pavement test proves a connector fits, not where it belongs on the road.
    Reproject both candidates into the original image (the trackers can have different
    scales/pitches). Require measured left AND right bounds both at the disputed row
    and at the primary's own target. No extrapolation or use of the wheel confidence.
    """
    if (single.verge_evidence is None or not single.near_connected or road.status != 'ok'
            or road.path_model != 'polynomial' or primary.verge_evidence is not None or primary.near_connected
            or not np.isfinite(primary.confidence) or primary.confidence < .75 or not 0 <= fraction <= 1):
        return False
    if any(not g.valid or g.source != 'visible_road_guidance' or g.observation_age_s != 0.
           or g.pavement_unverified or g.partially_visible for g in (primary, single)):
        return False
    ref = np.asarray(single.verge_evidence.reference_m)
    if (ref.ndim != 2 or ref.shape[1] != 2 or len(ref) < 2 or not np.isfinite(ref).all()
            or not np.all(np.diff(ref[:, 0]) > 0) or not 0 < single.target_x_m < ref[0, 0]):
        return False
    for tracker in (primary_tracker, single_tracker):
        if (tracker.tracked_t != t or tracker.tracked_projection is None or tracker.tracked_scale is None
                or not np.isfinite(tracker.tracked_scale) or tracker.tracked_scale <= 0):
            return False
    cam, other = primary_tracker.tracked_projection, single_tracker.tracked_projection
    if (cam.width, cam.height) != (other.width, other.height):
        return False
    line = np.asarray(primary.center_ground)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
        return False
    try:
        uv = np.column_stack(cam.ground_to_image(*(line / primary_tracker.tracked_scale).T))[::-1]
        def target(g, tracker):
            xy = np.array([g.target_x_m, g.target_y_m]) / tracker.tracked_scale
            return np.asarray(tracker.tracked_projection.ground_to_image(*xy)).reshape(2)
        su, sv = target(single, single_tracker)
        pu, pv = target(primary, primary_tracker)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return False
    if (not np.isfinite(uv).all() or not np.isfinite([su, sv, pu, pv]).all()
            or not np.all(np.diff(uv[:, 1]) > 0) or not uv[0, 1] <= sv <= uv[-1, 1]):
        return False
    here, ahead = _paired_section(road, sv, cam), _paired_section(road, pv, cam)
    if here is None or ahead is None:
        return False
    def error(u, section):
        left, right = section
        return abs((u-left)/(right-left) - fraction)
    main_error = error(np.interp(sv, uv[:, 1], uv[:, 0]), here)
    # Fractions of local measured width, not pixel or steering-angle thresholds.
    return bool(max(main_error, error(pu, ahead)) <= .15 and error(su, here) - main_error >= .15)
