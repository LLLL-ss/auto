"""Evidence grade contracts, including known reference-width perturbations."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.planning.verge_confidence import assess, collect
from ruralav.types import RoadGuidanceOutput, VergeEvidence
from test_road_guidance_steering import estimator, prediction
from test_preview_verge import curved_pavement
from ruralav.config import load_config
from ruralav.perception.preview_verge import preview_road
from ruralav.types import RoadGeometry, VisualMotion


LINE = np.array([[6., 1.], [16., 1.], [24., 1.]])


def good(**changes):
    e = VergeEvidence(1., 5., 1.2, False, LINE, LINE)
    return RoadGuidanceOutput(valid=True, confidence=.45, speed_mps=8., target_x_m=16.,
                              target_y_m=1., lookahead_m=16., distance_m=20., verge_evidence=replace(e, **changes))


def grade(g):
    return assess(g, 2.7, 15., 1.)[0]


def test_clean_verge_can_pass_without_changing_angle_or_selection_weight():
    g = good(); legacy = replace(g, verge_evidence=None)
    old = estimator().update(prediction(), 1., legacy)
    new = estimator().update(prediction(), 1., g)
    assert new.valid == old.valid and new.angle_deg == old.angle_deg
    assert new.confidence > .5 > old.confidence == g.confidence
    assert new.confidence_reason and '非概率' in new.note


@pytest.mark.parametrize('change', [dict(fit_per_1280=7.), dict(span_widths=.6),
    dict(offset_m=10.), dict(default_width=True), dict(reference_m=LINE+[0.,2.]),
    dict(previous_m=LINE+[0.,2.]), dict(fit_per_1280=math.nan)])
def test_one_weak_factor_cannot_be_averaged_away(change):
    assert grade(good(**change)) < .5 < grade(good())


@pytest.mark.parametrize('edits', [dict(partially_visible=True),dict(observation_age_s=.125),dict(pavement_unverified=True)])
def test_unverified_crop_and_age_do_not_gain_confidence(edits):
    assert grade(replace(good(), **edits)) <= .45
    assert assess(good(), 2.7, 15., .3)[0] <= .45


def test_first_frame_without_motion_compensation_is_capped():
    assert grade(good(previous_m=None)) == pytest.approx(.6)


def test_stress_width_orders_known_synthetic_angular_errors():
    # Same 25% error on the offset of three paths; true steering is independently
    # obtained by Pure Pursuit on their known laterally displaced true targets.
    g = good(); rows = []
    for offset in [1., 2., 4.]:
        actual_y = g.target_y_m + .25*offset
        def steer(y): return 15.*math.degrees(math.atan(2.7*2*y/(16**2+y*y)))
        rows.append((abs(steer(actual_y)-steer(1.)), grade(good(offset_m=offset))))
    assert rows[0][0] < rows[1][0] < rows[2][0]
    assert rows[0][1] > rows[1][1] > rows[2][1]


def test_default_width_provenance_survives_a_finite_upstream_fallback():
    cam,paved = curved_pavement(1)
    road=RoadGeometry(width=4.,conf_parts={'width_defaulted':1.})
    candidate=preview_road(road,VisualMotion(),paved,paved,cam,load_config())
    assert collect(candidate,cam,1.,None).default_width
    assert collect(road,cam,1.,None) is None


def test_disabled_switch_restores_legacy_confidence_on_identical_evidence():
    est = estimator(); est.single_verge_evidence_score = False
    result = est.update(prediction(), 1., good())
    assert result.valid and result.confidence == .45 and not result.confidence_reason


def test_missing_longitudinal_coverage_is_not_lateral_conflict():
    # Exactly the same lateral line, but the observations start 3 m ahead of the target.
    short = np.array([[19., 1.], [22., 1.], [25., 1.]])
    g = replace(good(reference_m=short), near_connected=True)
    score,why,details = assess(g, 2.7, 15., 1.)
    assert score == pytest.approx(.45) and '覆盖' in why and '横差未测' in details
    checked = replace(g, verge_evidence=replace(g.verge_evidence, primary_y_at_target_m=1.1))
    assert grade(checked) == pytest.approx(.60)
    assert grade(replace(checked, near_connected=False)) <= .45
    assert grade(replace(checked, partially_visible=True)) <= .45
    assert grade(replace(checked, target_x_m=26.)) <= .45  # no corroborated far extension
    assert grade(replace(checked,verge_evidence=replace(checked.verge_evidence,offset_m=10.))) < .5


def test_same_forward_station_not_nearest_diagonal_distance():
    diagonal = np.array([[12., -3.], [20., 5.]])
    g = good(reference_m=diagonal, previous_m=diagonal, primary_y_at_target_m=1.)
    assert grade(g) > .5
    # No longitudinal gap; genuine disagreement at the same x is not excused.
    g = replace(g,verge_evidence=replace(g.verge_evidence,primary_y_at_target_m=2.5))
    score,why,_ = assess(g,2.7,15.,1.)
    assert score == pytest.approx(.30) and '两条路径' in why


def test_primary_check_aligns_projections_and_never_mutates_candidate():
    from types import SimpleNamespace
    from ruralav.planning.verge_confidence import with_primary_check
    cam,_ = curved_pavement(1); other = replace(cam,pitch=cam.pitch+.008, yaw=cam.yaw+.02)
    # Synthetic primary points representing precisely the same pixel path but
    # expressed with different calibration and ground units.
    uv = cam.ground_to_image(*(LINE/1.25).T)
    main_points = np.column_stack(other.image_to_ground(*uv))*1.5
    p = replace(good(), confidence=.9, verge_evidence=None, center_ground=main_points)
    a = SimpleNamespace(tracked_t=1., tracked_projection=other,tracked_scale=1.5)
    b = SimpleNamespace(tracked_t=1., tracked_projection=cam,tracked_scale=1.25)
    g = good(); checked=with_primary_check(g,p,a,b,1.)
    assert checked.verge_evidence.primary_y_at_target_m == pytest.approx(1.)
    assert g.verge_evidence.primary_y_at_target_m is None
    for invalid in (dict(valid=False),dict(partially_visible=True),dict(near_connected=True),
                    dict(observation_age_s=.2),dict(pavement_unverified=True),dict(confidence=.45),
                    dict(source='wiper_road_guidance'),dict(verge_evidence=g.verge_evidence),
                    dict(center_ground=main_points[::-1])):
        assert with_primary_check(g,replace(p,**invalid),a,b,1.) is g
    assert with_primary_check(g,p,a,b,2.) is g
    far=replace(g,target_x_m=40.); assert with_primary_check(far,p,a,b,1.) is far
