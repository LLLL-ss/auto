"""Current visible verge geometry for road preview, independent of vehicle yaw.

This produces an explicitly uncertain road-width offset from an observed edge.
It is a preview input only: it does not replace the displayed segmentation or
the motion prediction. Local windows are fitted before rejecting a whole edge,
so a hairpin's near and far sections need not share one polynomial.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..types import RoadGeometry
from .reference_offset import reference_fraction_from_edge
from .visible_verge import pixel_support, runs
from .verge_fit import verge_observations


# Fixed sample positions and clamped cubic knots for every contour window.
_SPLINE_POSITIONS = np.linspace(.005, .995, 160)
_KNOTS = {segments: np.r_[np.zeros(4), np.linspace(0., 1., segments + 1)[1:-1], np.ones(4)]
          for segments in (1, 2, 3)}


def _fit_errors(errors):
    """Median and linearly interpolated 90th percentile of a small residual vector."""
    ordered = np.sort(errors)
    if not np.isfinite(ordered[-1]):
        return np.median(errors), np.percentile(errors, 90)
    middle = len(ordered) // 2
    median = .5 * (ordered[(len(ordered) - 1) // 2] + ordered[middle])
    position = .9 * (len(ordered) - 1)
    lower, upper = ordered[int(position)], ordered[math.ceil(position)]
    fraction = position - int(position)
    # Interpolate from the nearer endpoint as in NumPy's linear quantile.
    tail = (lower + (upper - lower) * fraction if fraction < .5
            else upper - (upper - lower) * (1. - fraction))
    return median, tail


def _pavement_sides(edge, normal, paved, cam):
    """Project both sides and both possible outside edges in the same pass."""
    offset = cam.height_m * normal
    near = .35 * cam.height_m * normal
    probes = np.concatenate((edge + near, edge - near, edge - offset, edge + offset))
    supported, _ = pixel_support(probes.reshape(-1, 2), paved, cam, .8)
    plus, minus, outside, opposite = supported.reshape((4,) + edge.shape[:-1])
    flip = minus.sum(axis=-1, keepdims=True) > plus.sum(axis=-1, keepdims=True)
    return (np.where(flip[..., None], -normal, normal), np.where(flip, minus, plus),
            np.where(flip, opposite, outside))


def _windows(indices):
    yield indices
    if len(indices) < 60:
        return
    for ratio in (2 / 3, .5):
        size = round(len(indices) * ratio)
        for start in sorted({0, (len(indices) - size) // 2, len(indices) - size}):
            yield indices[start:start + size]


def _window_arcs(points):
    """Share step lengths across overlapping windows, summing each from zero."""
    if len(points) < 30:
        return
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    for window in _windows(range(len(points))):
        start, stop = window.start, window.stop
        arc = np.empty(len(window), dtype=float)
        arc[0] = 0.
        np.cumsum(steps[start:stop - 1], out=arc[1:])
        yield points[start:stop], arc


def _candidates(paved, evidence, cam, width, cfg, excluded_boxes=()):
    h, w = paved.shape
    mask = (paved > .85).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    valid = ((contour[:, 0] > 3) & (contour[:, 0] < w - 4)
             & (contour[:, 1] > cam.horizon_v() * h / cam.height + .04 * h)
             & (contour[:, 1] < .97 * h))
    for x1, y1, x2, y2 in excluded_boxes:
        valid &= ~((contour[:, 0] >= x1 * w / cam.width - 4)
                   & (contour[:, 0] <= x2 * w / cam.width + 4)
                   & (contour[:, 1] >= y1 * h / cam.height - 4)
                   & (contour[:, 1] <= y2 * h / cam.height + 4))
    chunks = runs(valid)
    if len(chunks) > 1 and valid[0] and valid[-1]:
        chunks = [np.r_[chunks[-1], chunks[0]]] + chunks[1:-1]
    windows = []
    output = []
    for chunk in chunks:
        uv = (contour[chunk] + .5) * [cam.width / w, cam.height / h] - .5
        ground = np.column_stack(cam.image_to_ground(*uv.T))
        finite = (np.isfinite(ground).all(1) & (ground[:, 0] > .5 * cam.height_m)
                  & (ground[:, 0] < 60 * cam.height_m))
        for whole in runs(finite):
            for observed, arc in _window_arcs(uv[whole[0]:whole[-1] + 1]):
                if arc[-1] < .18 * cam.width:
                    continue
                parameter = arc / arc[-1]
                segments = max(1, min(3, int(arc[-1] / 350.)))
                knots = _KNOTS[segments]
                try:
                    spline, _ = splprep(observed.T, u=parameter, t=knots, k=3, task=-1, s=0.)
                except (ValueError, TypeError):
                    continue
                fitted = np.column_stack(splev(parameter, spline))
                error = np.linalg.norm(fitted - observed, axis=1)
                median_error, tail_error = _fit_errors(error)
                if median_error > 7. or tail_error > 20.:
                    continue
                edge_px = np.column_stack(splev(_SPLINE_POSITIONS, spline))
                windows.append((edge_px, median_error))
                # Bound working memory even for fragmented contours. Preserve
                # insertion order so ties still select the first candidate.
                if len(windows) == 16:
                    output.extend(_fit_windows(windows, paved, evidence, cam, width, cfg))
                    windows.clear()
    if windows:
        output.extend(_fit_windows(windows, paved, evidence, cam, width, cfg))
    return output


def _fit_windows(windows, paved, evidence, cam, width, cfg):
    """Fit fixed-size spline samples together, keeping one quadratic per window."""
    pixels, errors = zip(*windows)
    edge_px = np.stack(pixels)
    ground = np.column_stack(cam.image_to_ground(*edge_px.reshape(-1, 2).T))
    edge = gaussian_filter1d(ground.reshape(edge_px.shape), 1.2, axis=1)
    finite = np.isfinite(edge).all(axis=(1, 2))
    if not finite.any():
        return []
    edge, edge_px, errors = edge[finite], edge_px[finite], np.asarray(errors)[finite]
    # Fit in each edge's principal coordinates. The leading dimension always
    # indexes windows, so smoothing and tangent differences never cross edges.
    origin = np.median(edge, axis=1, keepdims=True)
    centered = edge - origin
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    axis = basis[:, 0]
    cross = np.column_stack((-axis[:, 1], axis[:, 0]))
    along = (centered @ axis[..., None])[..., 0]
    across = (centered @ cross[..., None])[..., 0]
    keep = np.ptp(along, axis=1) >= 2 * cam.height_m
    if not keep.any():
        return []
    origin, axis, cross = origin[keep], axis[keep, None], cross[keep, None]
    edge_px, errors, along = edge_px[keep], errors[keep], along[keep]
    weights = 1 / np.maximum(edge[keep, :, 0], cam.height_m)
    coef = np.array([np.polynomial.polynomial.polyfit(x, y, 2, w=w)
                     for x, y, w in zip(along, across[keep], weights)])
    height = np.polynomial.polynomial.polyval(along, coef.T[..., None], tensor=False)
    projected = origin + along[..., None] * axis + height[..., None] * cross
    fit_px = np.column_stack(cam.ground_to_image(*projected.reshape(-1, 2).T))
    smooth_error = np.linalg.norm(fit_px.reshape(edge_px.shape) - edge_px, axis=2)
    keep = np.array([not (median > 9. or tail > 24.)
                     for median, tail in map(_fit_errors, smooth_error)])
    if not keep.any():
        return []
    origin, axis, cross = origin[keep], axis[keep], cross[keep]
    along, coef, errors = along[keep], coef[keep], errors[keep]
    progress = np.linspace(along.min(axis=1), along.max(axis=1), 96, axis=1)
    height = np.polynomial.polynomial.polyval(progress, coef.T[..., None], tensor=False)
    edge = origin + progress[..., None] * axis + height[..., None] * cross
    slope = coef[:, 1, None] + (2. * coef[:, 2, None]) * progress
    tangent = axis + slope[..., None] * cross
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
    curvature = abs(2 * coef[:, 2, None]) / (1 + slope * slope) ** 1.5
    return _supported_edges(edge, normal, curvature, errors, paved, evidence, cam, width, cfg)


def _supported_edges(edge, normal, curvature, errors, paved, evidence, cam, width, cfg):
    normal, plus, outside = _pavement_sides(edge, normal, paved, cam)
    # Each border needs both current pavement and a transition off it.
    transition = np.mean(plus & ~outside, axis=1)
    keep = (transition >= .45) & ~(curvature.max(axis=1) * width >= .8)
    if not keep.any():
        return []
    edge, normal, plus, errors = edge[keep], normal[keep], plus[keep], errors[keep]
    center = edge + .5 * width * normal
    reverse = np.array([np.linalg.norm(c[-1]) < np.linalg.norm(c[0]) for c in center])
    if reverse.any():
        for values in (edge, normal, center, plus):
            values[reverse] = values[reverse, ::-1]
    tangent = np.gradient(center, axis=1)
    left = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
    is_left = np.median(np.sum(left * normal, axis=2), axis=1) < 0
    fractions = np.array([reference_fraction_from_edge(cfg, edge_is_left=side) for side in is_left])
    reference = edge + fractions[:, None, None] * width * normal
    supported, _ = pixel_support(reference.reshape(-1, 2), evidence, cam, .5)
    supported = supported.reshape(plus.shape) & plus
    output = []
    for i, valid in enumerate(supported):
        for segment in runs(valid):
            if len(segment) < 16:
                continue
            ref = reference[i, segment]
            length = np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
            if length < 2 * cam.height_m or ref[-1, 0] < ref[0, 0] - cam.height_m:
                continue
            output.append(dict(edge=edge[i, segment], normal=normal[i, segment],
                               center=center[i, segment], reference=ref, length=float(length),
                               fit_px=float(errors[i]), edge_is_left=bool(is_left[i])))
    return output


def _local_candidates(paved, evidence, cam, width, cfg, excluded_boxes=()):
    """Fit observed contour pieces without imposing one quadratic on a bend.

    A long jagged verge (or both sides joined at the distant tip) is not one
    polynomial. Work in image arc length, then use the local ground normal.
    All returned samples still require current pavement and a real transition;
    image borders and object-box edges cannot become road observations.
    """
    h, w = paved.shape
    mask = (paved > .85).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    valid = ((contour[:, 0] > 3) & (contour[:, 0] < w-4)
             & (contour[:, 1] > cam.horizon_v()*h/cam.height+.04*h)
             & (contour[:, 1] < .97*h))
    for x1, y1, x2, y2 in excluded_boxes:
        valid &= ~((contour[:, 0] >= x1*w/cam.width-4)
                   & (contour[:, 0] <= x2*w/cam.width+4)
                   & (contour[:, 1] >= y1*h/cam.height-4)
                   & (contour[:, 1] <= y2*h/cam.height+4))
    chunks = runs(valid)
    if len(chunks) > 1 and valid[0] and valid[-1]:
        chunks = [np.r_[chunks[-1], chunks[0]]] + chunks[1:-1]
    output = []
    for chunk in chunks:
        observed = (contour[chunk]+.5)*[cam.width/w, cam.height/h]-.5
        if len(observed) < 30:
            continue
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(observed, axis=0), axis=1))]
        if arc[-1] < .18*cam.width:
            continue
        observed_tree = cKDTree(observed)
        # Dense local knots follow a changing bend; smoothing removes pixel
        # stair steps without the global quadratic's inward corner cutting.
        count = max(40, int(arc[-1]/2.)+1)
        sample_s = np.linspace(0., arc[-1], count)
        uv = np.column_stack([np.interp(sample_s, arc, observed[:, k]) for k in range(2)])
        uv = gaussian_filter1d(uv, 3., axis=0, mode="nearest")
        edge = np.column_stack(cam.image_to_ground(*uv.T))
        finite = (np.isfinite(edge).all(1) & (edge[:, 0] > .5*cam.height_m)
                  & (edge[:, 0] < 60.*cam.height_m))
        for part in runs(finite):
            if len(part) < 20:
                continue
            e = edge[part]
            progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
            if progress[-1] < 2.*cam.height_m:
                continue
            s = np.linspace(0., progress[-1], max(32, int(progress[-1]/(.12*cam.height_m))+1))
            e = np.column_stack([np.interp(s, progress, e[:, k]) for k in range(2)])
            e = gaussian_filter1d(e, 8., axis=0, mode="nearest")
            tangent = np.gradient(e, axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
            normal = np.c_[-tangent[:, 1], tangent[:, 0]]
            normal, plus, outside = _pavement_sides(e, normal, paved, cam)
            curvature = np.linalg.norm(np.gradient(tangent, axis=0), axis=1)/np.maximum(
                np.linalg.norm(np.gradient(e, axis=0), axis=1), 1e-9)
            usable = plus & ~outside & (curvature*width < .8)
            # A few noisy normals need not split one otherwise observed edge.
            # This joins qualification only, never pavement pixels: the final
            # full-width guidance must independently reject any actual hole.
            for gap in runs(~usable):
                if (gap[0] > 0 and gap[-1]+1 < len(usable)
                        and s[gap[-1]]-s[gap[0]] <= .8*cam.height_m
                        and np.all(curvature[gap]*width < 1.2)):
                    usable[gap] = True
            for segment in runs(usable):
                if len(segment) < 16:
                    continue
                ee, nn = e[segment], normal[segment]
                _, edge_pixels = pixel_support(ee, evidence, cam)
                fit_px = float(np.median(observed_tree.query(edge_pixels)[0]))
                center = ee+.5*width*nn
                if np.linalg.norm(center[-1]) < np.linalg.norm(center[0]):
                    ee, nn, center = ee[::-1], nn[::-1], center[::-1]
                forward = np.gradient(center, axis=0)
                left = np.c_[-forward[:, 1], forward[:, 0]]
                edge_is_left = bool(np.median(np.sum(left*nn, axis=1)) < 0.)
                reference = ee+reference_fraction_from_edge(cfg, edge_is_left=edge_is_left)*width*nn
                reference = gaussian_filter1d(reference, 4., axis=0, mode="nearest")
                supported, _ = pixel_support(reference, evidence, cam, .5)
                for section in runs(supported):
                    ref = reference[section]
                    length = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())
                    if len(ref) < 16 or length < 2.*cam.height_m or ref[-1, 0] <= ref[0, 0]:
                        continue
                    # Offset normals amplify edge ripples. Regularize only
                    # the supported local section; the full edge may fold at
                    # a distant tip that is absent from this usable section.
                    degree = 0
                    if np.all(np.diff(ref[:, 0]) > 1e-6):
                        _, reference_pixels = pixel_support(ref, evidence, cam)
                        for order in (1, 2, 3):
                            coef = np.polynomial.polynomial.polyfit(ref[:, 0], ref[:, 1], order,
                                w=1./np.maximum(ref[:, 0], cam.height_m))
                            fitted = np.c_[ref[:, 0], np.polynomial.polynomial.polyval(ref[:, 0], coef)]
                            accepted, fitted_pixels = pixel_support(fitted, evidence, cam)
                            error = np.linalg.norm(fitted_pixels-reference_pixels, axis=1)
                            if (accepted.all() and np.median(error) <= 8.
                                    and np.percentile(error, 90.) <= 20. and np.max(error) <= 30.):
                                ref, degree = fitted, order
                                length = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())
                                break
                    output.append(dict(edge=ee[section], normal=nn[section], center=center[section],
                        reference=ref, length=length, fit_px=fit_px, edge_is_left=edge_is_left,
                        local_contour=True, reference_degree=degree))
    return output


def preview_road(road, motion, paved, evidence, cam, cfg, excluded_boxes=()):
    """Return supported preview geometry, or the original road when uncertain.

    ``motion`` is accepted for the pipeline interface; its direction never
    determines the direction of the road ahead.
    """
    if paved is None or evidence is None or paved.shape != evidence.shape:
        return road
    if road.usable and road.path_model == 'polyline' and (
            road.conf_parts.get('paired_visible') or road.conf_parts.get('visible_verge')):
        return road
    # A continuous, low-uncertainty bilateral fit already measures both road
    # edges. Searching the segmentation contour again with a spline, KD-tree,
    # and multiple normal offsets cannot improve a clear straight reference.
    # Restrict this fast path to measured geometry and genuinely gentle
    # headings. Curves, inferred edges, and weak fits retain the recovery path.
    if (road.usable and road.status == 'ok' and road.confidence >= .7
            and road.conf_parts.get('bilateral', 0.) >= .50
            and road.conf_parts.get('inferred_fraction', 0.) < .20):
        reference = road.ref_ground
        if reference is None and road.ref_coef is not None and road.x_far > road.x_near:
            xx = np.linspace(road.x_near, road.x_far, 65)
            from ..geometry.poly import polyval
            reference = np.column_stack((xx, polyval(road.ref_coef, xx)))
        if (reference is not None and np.asarray(reference).ndim == 2
                and np.asarray(reference).shape[1] == 2 and len(reference) >= 5
                and np.isfinite(reference).all()
                and np.all(np.diff(reference[:, 0]) > 1e-5)):
            tangent = np.diff(np.asarray(reference, dtype=float), axis=0)
            heading = np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0]))
            if np.percentile(np.abs(heading), 90.) < 15.:
                return road
    width = float(road.width)
    default_width = not math.isfinite(width) or not 2 <= width / cam.height_m <= 8
    if default_width:
        width = float(cfg.get('obstacles', {}).get('default_width_h', 4.)) * cam.height_m
    candidates = _candidates(paved, evidence, cam, width, cfg, excluded_boxes)
    if not candidates:
        candidates = _local_candidates(paved, evidence, cam, width, cfg, excluded_boxes)
    if not candidates:
        return road
    def score(c):
        # Prefer long nearby evidence. This does not reward a larger angle.
        near_weight = 1.2 if c.get('local_contour') else .3
        return min(c['length'], 5 * width) - near_weight * np.linalg.norm(c['reference'][0]) - .1 * c['fit_px']
    chosen = max(candidates, key=score)
    ref, center, edge, normal = (chosen[key] for key in ('reference', 'center', 'edge', 'normal'))
    tangent = np.gradient(ref, axis=0)
    angles = np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0]))
    # Ordinary well-supported road geometry already supplies the preview.
    # This fallback specifically covers visibly curved sections or lost rows.
    if road.usable and np.percentile(abs(angles), 90) < 15:
        if (road.ref_ground is None
                or np.linalg.norm(ref[0])+2.*cam.height_m >= np.linalg.norm(road.ref_ground[0])):
            return road
    projected = np.column_stack(cam.ground_to_image(*np.concatenate((ref, center, edge)).T))
    rp, cp, ep = projected.reshape(3, len(ref), 2)
    left = edge if chosen['edge_is_left'] else edge + width * normal
    right = edge + width * normal if chosen['edge_is_left'] else edge
    # Preserve the legacy planning/selection weight. The offline wheel display
    # grades the selected target separately, after range and anchoring filters.
    assumed_width = bool(default_width or road.conf_parts.get('width_defaulted', 0.))
    diagnostics = cfg.get('steering_wheel', {}).get('corridor_control', {}).get('single_verge_evidence_score', True)
    fit, width_errors = verge_observations(edge, normal, width, paved, cam, excluded_boxes,
                                          check_width=assumed_width and diagnostics)
    return RoadGeometry(status='low', confidence=.45, unit=road.unit,
                        reason='道路预瞄：当前单侧可见路缘法向推算，路宽为参考值',
                        conf_parts={'visible_verge': 1., 'preview_only': 1., 'inferred_fraction': 1.,
                                    'verge_fit_px': chosen['fit_px'], 'pavement_support': 1.,
                                    'local_contour': float(chosen.get('local_contour', False)),
                                    'local_reference_degree': float(chosen.get('reference_degree', 0)),
                                    'width_reference': 1., 'verge_default_width': float(assumed_width),
                                    'verge_width_fraction': reference_fraction_from_edge(cfg, edge_is_left=chosen['edge_is_left'])},
                        path_model='polyline', path_camera=cam, width=width,
                        x_near=float(ref[:, 0].min()), x_far=float(ref[:, 0].max()),
                        center_ground=center, ref_ground=ref, center_px=cp, ref_px=rp,
                        left_ground=left, right_ground=right, visible_edge_px=ep,
                        verge_fit_bound_widths=fit, verge_width_error_bounds=width_errors,
                        support_mask=(evidence >= .5).astype(np.uint8))
