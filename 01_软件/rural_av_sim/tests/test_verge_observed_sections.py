"""Regression for straight-looking low scores: require current geometry, not a zero wheel angle."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.verge_fit import verge_observations
from ruralav.planning.verge_confidence import assess
from test_verge_target_fit import guidance, straight_edge


def endpoint_case(far=True, sign=1., lateral=.10, along=-.001):
    g = guidance(np.full(57, .02), pixel_fit=5.5)
    e = g.verge_evidence
    # Centre the end at y=0; flip slope and offset for the other side of the road.
    xs = e.reference_m[:, 0]; side = 1. if far else -1.
    end = xs[-1 if far else 0]
    slope = -.10*sign
    ref = np.c_[xs, slope*(xs-end)]
    tangent = np.array([1., slope])/np.hypot(1., slope)
    normal = np.array([-tangent[1], tangent[0]])
    x, y = [end, 0.] + side*(along*tangent + sign*lateral*normal)
    assert (x > xs[-1]) if far else (x < xs[0])
    return replace(g, target_x_m=x, target_y_m=y, verge_evidence=replace(e, reference_m=ref, previous_m=ref, offset_m=.20))


@pytest.mark.parametrize('far', [False, True])
@pytest.mark.parametrize('side', [-1., 1.])
def test_small_normal_shift_at_observed_end_is_not_forward_extrapolation(far, side):
    g = endpoint_case(far, side)
    # The unobserved previous station still caps the grade; no angle-based bypass.
    score, _, detail = assess(g, 2.7, 15., 1.)
    assert score == pytest.approx(.60) and '实测端部横截面横差 0.10 m' in detail
    assert assess(replace(g, partially_visible=True), 2.7, 15., 1.)[0] <= .45


@pytest.mark.parametrize('mode', ['along', 'lateral', 'missing', 'hole_away', 'wide', 'no_profile', 'conflict'])
def test_an_endpoint_or_a_flat_display_is_not_evidence(mode):
    g = endpoint_case(lateral=.30 if mode == 'lateral' else .10, along=.001 if mode == 'along' else -.001)
    e = g.verge_evidence; band = e.fit_bound_widths.copy()
    if mode == 'missing': band[-1] = np.nan
    if mode == 'hole_away': band[-6] = np.nan
    if mode == 'wide': band[:] = [0., .15]  # good legacy residual cannot certify ambiguous banks
    e = replace(e, fit_per_1280=1., fit_bound_widths=None if mode == 'no_profile' else band,
                primary_y_at_target_m=2. if mode == 'conflict' else None)
    assert assess(replace(g, verge_evidence=e), 2.7, 15., 1.)[0] < .5


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('cam_width', [960, 1920])
def test_current_opposite_bank_can_verify_nominal_width_in_both_directions(side, cam_width):
    edge, normal, w, paved, cam = straight_edge(side, cam_width)
    both, errors = verge_observations(edge, normal, w, paved, cam, check_width=True)
    single, disabled = verge_observations(edge, normal, w, paved, cam)
    np.testing.assert_equal(both, single); assert disabled is None
    assert np.isfinite(errors).all() and np.max(errors) <= .05
    g = guidance(both); e = replace(g.verge_evidence, default_width=True)
    assert assess(replace(g, verge_evidence=e), 2.7, 15., 1.)[0] == .45
    score, reason, detail = assess(replace(g, verge_evidence=replace(e, width_error_bounds=errors)), 2.7, 15., 1.)
    assert score == .60 and '双侧' in reason and '双侧连续印证' in detail


@pytest.mark.parametrize('mode', ['missing_far', 'too_wide', 'split_road', 'one_pixel_hole', 'middle_box', 'opposite_box'])
def test_wrong_width_disconnected_pavement_or_occlusion_is_not_a_second_bank(mode):
    edge, normal, w, paved, cam = straight_edge()
    h, iw = paved.shape; v, u = np.indices((h, iw)); _, y = cam.image_to_ground(2*u+.5, 2*v+.5)
    y = y.reshape(h,iw); boxes = []
    if mode == 'missing_far': paved = y > -w/2
    if mode == 'too_wide': paved = (y > -w/2) & (y < .72*w)
    if mode == 'split_road': paved = paved & (np.abs(y) > .10*w)
    if mode == 'one_pixel_hole': paved[:, iw//2] = False
    if mode == 'middle_box': boxes = [(cam.cx-1, 0, cam.cx+1, cam.height)]
    if mode == 'opposite_box': boxes = [(0, 0, cam.cx-1, cam.height)]
    fit, errors = verge_observations(edge, normal, w, paved, cam, boxes, check_width=True)
    assert np.isfinite(fit).all() and np.isnan(errors).all()


def test_width_bracket_uses_reverse_normal_and_bounds_actual_width_error():
    edge, normal, w, paved, cam = straight_edge()
    v, u = np.indices(paved.shape); _, y = cam.image_to_ground(2*u+.5, 2*v+.5); y = y.reshape(paved.shape)
    # Translate both real edges; near and far offsets have opposite signs on their inward normals.
    for lo, hi, actual in [(-.44,.56,0.),(-.47,.44,.09),(-.54,.53,.07)]:
        _, errors = verge_observations(edge, normal, w, (y>lo*w)&(y<hi*w), cam, check_width=True)
        assert np.isfinite(errors).all() and np.all((errors >= actual-.01) & (errors <= actual+.045))


@pytest.mark.parametrize('mode', ['gap', 'one_side', 'one_station', 'too_sparse', 'wrong_shape', 'nan', 'wide',
                                  'lateral_error', 'no_width', 'nonpositive_width', 'no_fit', 'fit_shape', 'missing_near_bank', 'stale', 'partial', 'unverified', 'motion', 'prior', 'primary'])
def test_corroboration_must_span_the_actual_target_and_cannot_override_other_limits(mode):
    g = guidance(np.full(57, .02)); e = g.verge_evidence; errors = np.full(57, .02)
    if mode == 'gap': errors[28] = np.nan
    if mode == 'one_side': errors[:29] = np.nan
    if mode == 'one_station': errors[:] = np.nan; errors[28] = .01
    if mode == 'too_sparse': errors[::3] = np.nan
    if mode == 'wrong_shape': errors = errors[:-1]
    if mode == 'nan': errors[:] = np.nan
    if mode == 'wide': errors[:] = .22
    if mode == 'lateral_error': errors[:] = .14; e = replace(e, offset_m=2.)
    if mode == 'no_width': e = replace(e, road_width_m=np.nan)
    if mode == 'nonpositive_width': e = replace(e, road_width_m=0.)
    if mode == 'no_fit': e = replace(e, fit_bound_widths=None)
    if mode == 'fit_shape': e = replace(e, fit_bound_widths=np.zeros(3))
    if mode == 'missing_near_bank':
        fit = e.fit_bound_widths.copy(); fit[28] = np.nan; e = replace(e, fit_bound_widths=fit)
    if mode == 'prior': e = replace(e, previous_m=e.previous_m+[0.,2.])
    if mode == 'primary': e = replace(e, primary_y_at_target_m=1.5)
    g = replace(g, verge_evidence=replace(e, default_width=True, width_error_bounds=errors),
                observation_age_s=.1 if mode=='stale' else 0., partially_visible=mode=='partial',
                pavement_unverified=mode=='unverified')
    assert assess(g, 2.7, 15., .3 if mode=='motion' else 1.)[0] <= .45


@pytest.mark.parametrize('source', ['motion_trend_guidance', 'pavement_supported_motion_preview'])
def test_genuinely_unconfirmed_straight_motion_keeps_warning_and_explains_both_displays(source):
    from test_road_guidance_export import guided_result, InfoPanel, QApplication, QImage, Renderer
    from ruralav.config import load_config
    from ruralav.types import straight_motion_warning
    r = guided_result(); t = r.steering_wheel_turn = replace(r.steering_wheel_turn, angle_deg=0., direction='straight',
        confidence=.45, corridor_source=source, status='straight_zero')
    text = straight_motion_warning(t)
    assert '按车辆运动推算' in text and '路缘尚未确认' in text
    assert not straight_motion_warning(replace(t, confidence=.5))
    assert not straight_motion_warning(replace(t, valid=False))
    assert not straight_motion_warning(replace(t, source='steering_wheel_sensor'))
    assert not straight_motion_warning(replace(t, status='filtered'))
    app = QApplication.instance() or QApplication([]); panel = InfoPanel()
    try:
        panel.update_result({'result':r, 'bev':QImage(10,10,QImage.Format_RGB32), 'proc_ms':40., 'fps':16.})
        assert not panel.banner.isHidden() and panel.banner.text() == text and panel.conf.value() == 45
        messages = []; ren = Renderer(load_config())
        ren.tp.panel = lambda img, rect, items, **kw: messages.extend(i[2] for i in items)
        ren._banner(np.zeros((720,1280,3),np.uint8), r)
        assert messages == [text]
    finally:
        panel.close(); app.processEvents()


def test_sustained_loss_cannot_be_cleared_by_a_local_width_or_an_endpoint():
    g = guidance(np.full(57, .02))
    e = replace(g.verge_evidence, default_width=True, width_error_bounds=np.full(57, .02), primary_lost=True)
    score, why, detail = assess(replace(g, verge_evidence=e), 2.7, 15., 1.)
    assert score == .45 and '持续失跟' in why and '双侧连续印证' in detail
    g = endpoint_case()
    assert assess(replace(g, verge_evidence=replace(g.verge_evidence, primary_lost=True)), 2.7, 15., 1.)[0] <= .45
