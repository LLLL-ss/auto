"""Single-verge observations and steering diagnostics; the grade is never a planner weight.

All scores are heuristic evidence grades, not calibrated probabilities. The
width perturbation is a sensitivity experiment, not an estimated width error.
"""
from __future__ import annotations

from dataclasses import replace
import math
import cv2
import numpy as np

from ..types import VergeEvidence


def collect(road, camera, scale, transported):
    parts = road.conf_parts
    if not parts.get('preview_only') or 'verge_width_fraction' not in parts:
        return None
    ref = np.asarray(road.ref_ground, dtype=float)*scale
    width = road.width*scale
    return VergeEvidence(fit_per_1280=parts['verge_fit_px']*1280/camera.width,
                         span_widths=float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())/width,
                         offset_m=width*abs(parts['verge_width_fraction']),
                         default_width=bool(parts['verge_default_width']), reference_m=ref,
                         previous_m=transported, fit_bound_widths=road.verge_fit_bound_widths,
                         road_width_m=width, width_error_bounds=road.verge_width_error_bounds)


def _ordered(path):
    return (path is not None and path.ndim == 2 and path.shape[1] == 2 and len(path) >= 2
            and np.isfinite(path).all() and np.all(np.diff(path[:, 0]) > 0.))


def _at_x(path, x):
    # Never clamp to an endpoint: no same-station observation outside the span.
    if not _ordered(path) or not path[0, 0] <= x <= path[-1, 0]:
        return None
    return float(np.interp(x, path[:, 0], path[:, 1]))


def with_primary_check(g, primary, primary_tracker, preview_tracker, t):
    """Read-only cross-check after selection; never borrow a stale, inferred or self path."""
    if (not g.valid or g.source != 'visible_road_guidance' or g.verge_evidence is None
            or not primary.valid or primary.verge_evidence is not None or primary.source != 'visible_road_guidance'
            or not math.isfinite(primary.confidence) or primary.confidence < .75 or primary.observation_age_s != 0.
            or primary.pavement_unverified or primary.partially_visible or primary.near_connected
            or primary_tracker.tracked_t != t or preview_tracker.tracked_t != t):
        return g
    a, b = primary_tracker.tracked_projection, preview_tracker.tracked_projection
    sa, sb = primary_tracker.tracked_scale, preview_tracker.tracked_scale
    path = primary.center_ground
    if (a is None or b is None or not _ordered(path) or sa is None or sb is None
            or not all(math.isfinite(v) and v > 0 for v in (sa, sb))):
        return g
    # The primary branch can use the live horizon and the verge a fixed camera.
    # Compare the same image geometry in ONE metric frame, not just equal numeric x.
    try:
        uv = a.ground_to_image(*(path/sa).T)
        aligned = np.column_stack(b.image_to_ground(*uv))*sb
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return g
    other = _at_x(aligned, g.target_x_m)
    if other is None:
        return g
    return replace(g, verge_evidence=replace(g.verge_evidence, primary_y_at_target_m=other))


def _grade(value, good, poor):
    # A limiting factor alone can trigger review; excellent fit must not mask an unsupported target.
    return .75 - .45*max(0., min(1., (value-good)/(poor-good)))


def _fit_grade(bound, width):
    # 1/20 of a reference width is close; 15% is the material offset used
    # by paired-path arbitration. Also limit absolute displacement on wide roads.
    return min(_grade(bound, .05, .15), _grade(bound*width, .25, 1.2))


def _target_fit(e, x):
    legacy = _grade(e.fit_per_1280, 1.5, 6.)
    stations = e.reference_m[:, 0]
    if e.fit_bound_widths is None or not stations[0] <= x <= stations[-1]:
        # No local measurement for historical evidence or an extrapolated connector.
        # The existing coverage / primary-path checks still apply.
        return legacy, '路缘拟合残差', '目标处无直接路缘复核', False
    bounds = np.asarray(e.fit_bound_widths)
    width = e.road_width_m
    unconfirmed = (min(.45, legacy), '目标附近路缘过渡未确认', '目标处缺少可核对的路缘内外侧', False)
    if not math.isfinite(width) or width <= 0. or bounds.shape != (len(stations), 2):
        return unconfirmed
    # One road width around the final, range-filtered target. Never extrapolate.
    lo, hi = max(stations[0], x-width/2), min(stations[-1], x+width/2)
    i = max(0, stations.searchsorted(lo, 'right')-1)
    j = min(len(stations), stations.searchsorted(hi, 'left')+1)
    s, b = stations[i:j], bounds[i:j]
    if (len(s) < 3 or hi-lo < .45*width or np.max(np.diff(s)) > width/3
            or np.any(b[:, 0] < 0.) or np.any(b[:, 1] < b[:, 0])):
        return unconfirmed
    # Interpolating with NaNs intentionally leaves a gap unobserved.
    target = np.array([np.interp(x, s, column) for column in b.T])
    if not np.isfinite(target).all():
        return unconfirmed
    if not np.isfinite(b).all():
        # A hole away from the target is neither evidence for promotion nor
        # proof the fitted edge is misplaced. A confirmed target conflict counts.
        ceiling = _fit_grade(target[0], width)
        return (min(legacy, ceiling), '目标处路缘横向偏差' if ceiling < legacy else '路缘拟合残差',
                '目标处可见，邻域不连续；不据此上调', False)
    grid = np.linspace(lo, hi, 9)
    near = [np.percentile(np.interp(grid, s, col), 90) for col in b.T]
    lower, upper = np.maximum(target, near)  # never average away a bad target
    # Only promote if even the far side of the observed transition is close;
    # only demote a previously good fit if even the near side is displaced.
    conservative = _fit_grade(upper, width)
    score = float(np.clip(legacy, conservative, _fit_grade(lower, width)))
    reason = '目标附近路缘横向偏差' if score != legacy else '路缘拟合残差（目标附近复核）'
    return (score, reason, f'目标附近路缘横向偏差范围 {lower:.1%}–{upper:.1%} 路宽'
            f'（约 {lower*width:.2f}–{upper*width:.2f} m，依据分割过渡带）', conservative >= .50)


def _endpoint_section(e, x, y):
    """Only a perpendicular foot ON the end segment counts, never a clamped endpoint.

    A pavement-checked parallel offset changes both x and y on a sloping verge.
    Conversely a genuine longitudinal miss, however small, is still a miss.
    """
    p = e.reference_m
    a, b = p[:2] if x < p[0, 0] else p[-2:]
    delta = b-a
    q = np.array([x, y])
    along = float((q-a)@delta / (delta@delta))
    if not 0. <= along <= 1.:
        return None
    foot = a+along*delta
    gap = float(np.linalg.norm(q-foot))
    return (float(foot[0]), gap) if gap <= .25 else None


def _verified_width_at_target(e, x):
    """Worst local width discrepancy over a continuous, two-sided measured span."""
    if (e.width_error_bounds is None or e.fit_bound_widths is None
            or not np.isfinite(e.road_width_m) or not 0. <= e.offset_m <= e.road_width_m
            or e.road_width_m <= 0.):
        return None
    s, w = e.reference_m[:, 0], e.road_width_m
    errors = np.asarray(e.width_error_bounds)
    fit = np.asarray(e.fit_bound_widths)
    if errors.shape != s.shape or fit.shape != (len(s), 2):
        return None
    seen = np.isfinite(fit).all(axis=1) & (fit[:, 0] >= 0.) & (fit[:, 0] <= fit[:, 1])
    ids = np.flatnonzero(seen & (abs(s-x) <= w/2) & np.isfinite(errors) & (errors >= 0.) & (errors <= .15)
                         & (errors*e.offset_m <= .25))
    # No gap at the target, no isolated hit and no one-sided extrapolation.
    breaks = (np.diff(ids) > 1) | (np.diff(s[ids]) > w/3)
    for k in np.split(ids, np.flatnonzero(breaks)+1):
        if (len(k) >= 3 and s[k[-1]]-s[k[0]] >= w/2
                and min(x-s[k[0]], s[k[-1]]-x) >= w/8):
            return float(np.max(errors[k]))
    return None


def assess(g, wheelbase, ratio, road_weight, geometry_share=1.):
    """Score the final target (after range filtering); never change its angle or availability.

    ``geometry_share`` is the part of the suggested angle that comes from the road geometry; the rest is
    the measured turn, which does not depend on the reference width.
    """
    e = g.verge_evidence
    x, y = g.target_x_m, g.target_y_m
    if not _ordered(e.reference_m):
        return min(g.confidence, .45), '路缘无法按同一前向距离核对', ''
    ref_y = _at_x(e.reference_m, x)
    forward_gap = max(0., e.reference_m[0, 0]-x, x-e.reference_m[-1, 0])
    main_y = e.primary_y_at_target_m
    def angle(lateral):
        return ratio*math.degrees(math.atan(wheelbase*2*lateral/(x*x+lateral*lateral)))
    # Stress the lateral placement at fixed forward distance under +/-25% reference width.
    spread = geometry_share*max(abs(angle(y+sign*.25*e.offset_m)-angle(y)) for sign in (-1, 1))
    numbers = (e.fit_per_1280, e.span_widths, e.offset_m, spread, x, y, road_weight)
    if not all(math.isfinite(v) for v in numbers):
        return min(g.confidence, .45), '单侧路缘证据不完整', ''
    factors = []
    # Corroboration can soften a longitudinal coverage warning, but cannot
    # override width sensitivity, temporal disagreement or source safety caps.
    main_gap = abs(y-main_y) if main_y is not None and math.isfinite(main_y) else None
    if main_gap is not None:
        factors.append((_grade(main_gap, .25, 1.2), f'同距两条路径横向相差 {main_gap:.2f} m'))
    fit_grade, fit_reason, fit_detail, _ = _target_fit(e, x)
    section = None
    if ref_y is None and e.fit_bound_widths is not None and not e.primary_lost:
        candidate = _endpoint_section(e, x, y)
        if candidate is not None:
            # Require a complete, close current edge, not an old pixel residual.
            local_grade, local_reason, local_detail, confirmed = _target_fit(e, candidate[0])
            if confirmed:
                section = candidate
                fit_grade, fit_reason, fit_detail = local_grade, local_reason, local_detail
    if section is not None:
        factors.append((_grade(section[1], .35, 1.5), '端部实测横截面与目标的横向差'))
    elif ref_y is None:
        # Only the near connector passed the current full-width pavement check;
        # no promotion for a far-end extrapolation or an unconfirmed connector.
        corroborated = (g.near_connected and x < e.reference_m[0, 0]
                        and main_gap is not None and main_gap <= .25)
        factors.append((.60 if corroborated else .45, '单侧路缘未覆盖目标距离'))
    else:
        factors.append((_grade(abs(y-ref_y), .35, 1.5), '同距目标与单侧推算线的横向差'))
    factors.extend([(fit_grade, fit_reason),
                    (_grade(e.span_widths, 3., .5), '连续可见路缘长度'),
                    (_grade(spread, 5., 18.), '对参考路宽的敏感度')])
    previous_y = _at_x(e.previous_m, x)
    previous_gap = None if previous_y is None else abs(previous_y-y)
    if previous_gap is not None:
        factors.append((_grade(previous_gap, .25, 1.2), '与上一帧运动补偿路径的同距横向差'))
    else:
        factors.append((.60, '缺少跨帧重叠观测'))
    if e.default_width:
        error = _verified_width_at_target(e, x)
        if error is None:
            factors.append((.45, '仅有默认路宽'))
        else:
            factors.append((.45, '主道路持续失跟，局部宽度不能确认前方路线') if e.primary_lost else
                           (.60, '默认路宽获当帧双侧路缘局部印证'))
            fit_detail += f'；当帧双侧连续印证，宽度偏差上界 {error:.1%}（对参考位置约 {error*e.offset_m:.2f} m）'
    if g.partially_visible or g.pavement_unverified or g.observation_age_s > 0. or road_weight < .5:
        factors.append((min(.45, g.confidence), '侧缘出画或当前路面观测受限'))
    score, reason = min(factors, key=lambda item: item[0])
    temporal = '无重叠' if previous_gap is None else f'{previous_gap:.2f} m'
    coverage = f'单侧同距横差 {abs(y-ref_y):.2f} m' if ref_y is not None else f'单侧纵向未覆盖 {forward_gap:.2f} m（横差未测）'
    if section is not None:
        coverage = f'实测端部横截面横差 {section[1]:.2f} m（前向坐标超出 {forward_gap:.3f} m，垂足在观测段内）'
    comparison = '无合格主路径可比' if main_gap is None else f'主路径同距横差 {main_gap:.2f} m'
    share_note = '' if geometry_share >= 1. else f'（建议角中道路几何占 {geometry_share:.0%}）'
    detail = (f'候选轮廓拟合残差 {e.fit_per_1280:.1f} px（1280宽等效）；{fit_detail}，路缘长 {e.span_widths:.1f} 倍路宽，'
              f'前方 {x:.2f} m：{coverage}，{comparison}；路宽±25%角度敏感量 {spread:.1f}°{share_note}，跨帧同距横差 {temporal}')
    return score, reason, detail
