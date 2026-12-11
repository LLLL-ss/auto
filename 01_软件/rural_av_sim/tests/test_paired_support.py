"""Resolve connector-only steering targets from local evidence, not confidence alone."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.guidance_selection import RoadGuidanceSelector
from ruralav.planning.paired_support import paired_over_connector
from ruralav.types import RoadGeometry, RoadGuidanceOutput, VergeEvidence


def scene(fraction=.75):
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., .1, 0.)
    a = SimpleNamespace(tracked_t=1., tracked_scale=1.4, tracked_projection=cam)
    b = SimpleNamespace(tracked_t=1., tracked_scale=1.7, tracked_projection=replace(cam, pitch=.09, yaw=.015))
    rows = np.arange(520., 310., -10.)
    road = RoadGeometry(status='ok', rows_v=rows, left_u=rows*0+400, right_u=rows*0+1000,
                        left_ok=rows>0, right_ok=rows>0, row_w=rows*0+1)
    def ground(tr, us, vs):
        return np.column_stack(tr.tracked_projection.image_to_ground(us, vs))*tr.tracked_scale
    u = 400+fraction*600
    center = ground(a, [u]*3, [510., 425., 345.]); x, y = center[2]
    main = RoadGuidanceOutput(valid=True, confidence=.9, center_ground=center, target_x_m=x, target_y_m=y)
    sx, sy = ground(b, [u+(-180 if fraction >= .5 else 180)], [435.])[0]
    evidence = VergeEvidence(1., 4., 2., False, np.array([[sx+2, 0.], [sx+5, 1.]]), None)
    single = replace(main, target_x_m=sx, target_y_m=sy, near_connected=True, verge_evidence=evidence, confidence=.45)
    return road, main, single, a, b


@pytest.mark.parametrize('fraction', [.25, .5, .75])
def test_current_measured_rows_can_break_preview_hysteresis(fraction):
    r, p, s, a, b = scene(fraction)
    sel = RoadGuidanceSelector(); sel.update(replace(p, valid=False), s, .95)
    assert sel.update(p, s, 1.) is s  # a score difference alone must wait
    supported = paired_over_connector(r, p, s, a, b, 1., fraction)
    assert supported
    out = sel.update(p, s, 1., paired_support=supported)
    assert sel.branch == 'primary' and sel.pending is None
    assert out.center_ground is p.center_ground and out.target_y_m == p.target_y_m and out.confidence == p.confidence
    assert p.reason != out.reason


@pytest.mark.parametrize('edit', [dict(valid=False), dict(near_connected=True), dict(partially_visible=True),
                                 dict(confidence=.45), dict(pavement_unverified=True), dict(observation_age_s=.1)])
def test_inferred_weak_or_stale_main_does_not_overrule_verge(edit):
    r, p, s, a, b = scene()
    assert not paired_over_connector(r, replace(p, **edit), s, a, b, 1., .75)


def test_no_override_if_target_has_verge_evidence_or_rows_favour_single():
    r, p, s, a, b = scene()
    e = replace(s.verge_evidence, reference_m=np.array([[s.target_x_m-1, 0.], [s.target_x_m+2, 1.]]))
    assert not paired_over_connector(r, p, replace(s, verge_evidence=e), a, b, 1., .75)
    assert not paired_over_connector(r, p, s, a, b, 1., .45)
    assert not paired_over_connector(r, p, s, a, b, 2., .75)
    assert not paired_over_connector(r, p, s, a, b, 1., .63)  # small relative advantage is insufficient
    assert not paired_over_connector(replace(r,status='low'), p, s, a, b, 1., .75)


@pytest.mark.parametrize('row,field', [(430.,'left_ok'), (440.,'right_ok'), (340.,'row_w'), (350.,'right_ok')])
def test_each_target_needs_direct_adjacent_row_support(row,field):
    r, p, s, a, b = scene(); getattr(r,field)[r.rows_v==row] = 0
    assert not paired_over_connector(r, p, s, a, b, 1., .75)


def test_neither_road_width_nor_projected_line_may_be_extrapolated():
    r, p, s, a, b = scene()
    assert not paired_over_connector(r, replace(p,center_ground=p.center_ground[1:]), s, a, b, 1., .75)
    assert not paired_over_connector(replace(r,rows_v=r.rows_v-200), p, s, a, b, 1., .75)
    # A measured but incompatible right boundary at the primary's own target
    # invalidates the switch even if the nearer disputed row supports it.
    r.right_u[r.rows_v <= 350.] = 880.
    assert not paired_over_connector(r, p, s, a, b, 1., .75)
