"""Target-local verge evidence, independent of the path selector and wheel filters."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.perception.verge_fit import transition_bounds
from ruralav.planning.verge_confidence import assess
from ruralav.types import RoadGuidanceOutput, VergeEvidence


def straight_edge(side=1, cam_width=1280, shift=0.):
    """Known synthetic edge in ground coordinates; shift is a fraction of real width."""
    h = cam_width*9//16
    cam = CameraModel(cam_width, h, .9*cam_width, .9*cam_width, cam_width/2, h/2, .08, 0.)
    road_width = 5.
    w = cam_width//2
    v, u = np.indices((h//2,w))
    gx, gy = cam.image_to_ground(2*u+.5,2*v+.5)
    inward_distance = side*gy + road_width/2
    paved = ((gx > 0) & (inward_distance > 0) & (inward_distance < road_width)).reshape(u.shape)
    x = np.linspace(8., 22., 57)
    edge = np.c_[x, np.full_like(x, -side*(.5+shift)*road_width)]
    inward = np.tile([0., side], (len(x),1))
    return edge, inward, road_width, paved, cam


def guidance(profile, pixel_fit=5.6, x=15.):
    ref = np.c_[np.linspace(8.,22.,57), np.zeros(57)]
    if profile is not None and profile.ndim == 1:
        profile = np.column_stack([profile, profile])
    evidence = VergeEvidence(pixel_fit, 3.5, 1., False, ref, ref,
                             fit_bound_widths=profile, road_width_m=5.)
    return RoadGuidanceOutput(valid=True, confidence=.45, speed_mps=8., lookahead_m=x, distance_m=20.,
                              target_x_m=x, target_y_m=0.,
                              verge_evidence=evidence)


def grade(g): return assess(g, 2.7, 15., 1.)[0]


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('cam_width', [960, 1920])
def test_same_physical_edge_at_different_depths_resolutions_and_sides(side, cam_width):
    args = straight_edge(side, cam_width, shift=.02)
    b = transition_bounds(*args)
    assert np.isfinite(b).all() and np.all(np.abs(b-.02) <= .021)
    assert grade(guidance(b)) > .5 > grade(guidance(None))
    # Good old contour residual is not enough if the final verge cuts the road.
    wrong = transition_bounds(*straight_edge(side, cam_width, shift=-.13))
    assert np.nanmedian(wrong[:,0]) == pytest.approx(.13, abs=.02)
    assert grade(guidance(wrong, pixel_fit=1.)) < .5


@pytest.mark.parametrize('scene', ['all_road','all_shoulder','ambiguous','reversed','two_edges'])
def test_missing_diffuse_or_ambiguous_transition_does_not_gain_confidence(scene):
    edge, normal, width, paved, cam = straight_edge()
    v, u = np.indices(paved.shape)
    _, y = cam.image_to_ground(2*u+.5,2*v+.5)
    fraction = (y.reshape(paved.shape)+width/2)/width
    if scene == 'reversed': paved = ~paved
    elif scene == 'two_edges': paved = paved | ((fraction > -.13) & (fraction < -.07))
    else: paved = np.full(paved.shape, {'all_road':1.,'all_shoulder':0.,'ambiguous':.5}[scene])
    b = transition_bounds(edge,normal,width,paved,cam)
    score,why,_ = assess(guidance(b, pixel_fit=1.),2.7,15.,1.)
    assert np.isnan(b).all() and score <= .45 and '未确认' in why


def test_mask_cut_and_image_border_are_not_observed_shoulders():
    edge, normal, width, paved, cam = straight_edge()
    k = len(edge)//2
    u,v = (float(a[0]) for a in cam.ground_to_image(*edge[k]))
    # The positive/negative step in the raster might just be the edge of an
    # erased obstacle or wiper box. Its zero pixels cannot confirm a shoulder.
    box = (u-2,v-2,u+70,v+2)
    b = transition_bounds(edge,normal,width,paved,cam,[box])
    assert np.isnan(b[k]).all() and np.isfinite(b[0]).all()
    assert grade(guidance(b, pixel_fit=1.)) <= .45
    outside = edge + [0., 50.]
    assert np.isnan(transition_bounds(outside,normal,width,paved,cam)).all()


def test_final_target_not_residual_on_a_different_piece_of_the_curve():
    b = np.full(57,.02); b[-15:] = .14
    assert grade(guidance(b, x=13.)) > .5 > grade(guidance(b, x=21.))
    # A narrow disagreement at the target itself cannot be smoothed out by P90.
    b = np.full(57,.02); b[28] = .14
    assert grade(guidance(b, x=15.)) < .5
    # Nor can interpolation cross a hole at the target and hide a bad old fit.
    b[28] = np.nan
    assert grade(guidance(b)) <= grade(guidance(None))


def test_local_fit_cannot_waive_conflict_width_provenance_or_observation_caps():
    g = guidance(np.full(57,.02)); e = g.verge_evidence
    assert grade(g) > .5
    assert grade(replace(g,verge_evidence=replace(e,default_width=True))) <= .45
    assert grade(replace(g,verge_evidence=replace(e,primary_y_at_target_m=1.4))) < .5
    assert grade(replace(g,verge_evidence=replace(e,previous_m=e.previous_m+[0.,2.]))) < .5
    assert grade(replace(g,partially_visible=True)) <= .45
    assert grade(replace(g,pavement_unverified=True)) <= .45
    assert grade(replace(g,observation_age_s=.125)) <= .45
    assert grade(replace(g,target_x_m=26.)) <= .45
    assert assess(g,2.7,15.,.3)[0] <= .45


@pytest.mark.parametrize('change', [dict(road_width_m=np.nan),dict(fit_bound_widths=np.ones(3)),
                                   dict(road_width_m=.01),dict(fit_bound_widths=np.full(57,-.1))])
def test_malformed_or_unresolved_local_profile_fails_closed(change):
    g = guidance(np.full(57,.02),pixel_fit=1.)
    assert grade(replace(g,verge_evidence=replace(g.verge_evidence,**change))) <= .45


def test_wide_transition_is_not_its_far_bank_and_cannot_clear_a_bad_fit():
    band = np.tile([.01,.14],(57,1))
    for old in (1., 4.5, 5.45):
        g = guidance(band,pixel_fit=old)
        assert grade(g) == pytest.approx(grade(guidance(None,pixel_fit=old)))
    narrow_bad = np.tile([.13,.14],(57,1))
    assert grade(guidance(narrow_bad,pixel_fit=1.)) < .5


def test_hole_off_target_neither_promotes_nor_proves_a_displacement():
    b = np.tile([.01,.02],(57,1)); b[20] = np.nan  # inside the window, but not at x=15
    for old in (1.,5.7):
        assert grade(guidance(b,old)) == pytest.approx(grade(guidance(None,old)))
    b[28] = [.13,.14]
    assert grade(guidance(b,1.)) < .5


@pytest.mark.parametrize('profile, expect_warning', [(np.full(57,.02), False), (np.full(57,np.nan), True)])
def test_same_score_and_warning_reach_panel_video_and_export(tmp_path,profile,expect_warning):
    import csv
    from test_road_guidance_export import guided_result, InfoPanel, QApplication, QImage, Renderer, SteeringCSV
    from test_road_guidance_steering import estimator, prediction
    from ruralav.config import load_config

    g = guidance(profile); r = guided_result()
    r.road_guidance = g
    t = r.steering_wheel_turn = estimator().update(prediction(), 1., g)
    assert t.valid and (t.confidence < .5) == expect_warning
    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    try:
        panel.update_result({'result': r, 'bev': QImage(10,10,QImage.Format_RGB32), 'proc_ms': 40., 'fps': 16.})
        assert panel.banner.isHidden() == (not expect_warning)
        assert panel.conf.value() == round(100*t.confidence)
        labels = []
        renderer = Renderer(load_config())
        renderer.tp.panel = lambda img, rect, items, **kwargs: labels.extend(item[2] for item in items)
        renderer._banner(np.zeros((720,1280,3),np.uint8),r)
        assert bool(labels) == expect_warning
        filename = tmp_path/'wheel.csv'; writer = SteeringCSV(filename)
        try: writer.write(r)
        finally: writer.close()
        with filename.open(encoding='utf-8-sig') as f: exported = next(csv.DictReader(f))
        assert float(exported['confidence']) == pytest.approx(t.confidence, abs=.0005)
        assert '非概率' in exported['note']
    finally:
        panel.close(); app.processEvents()
