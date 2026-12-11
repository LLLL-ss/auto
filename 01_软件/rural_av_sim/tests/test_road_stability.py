"""Known geometry, motion, pavement and corridor regressions."""
import copy

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.poly import polyval
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.obstacles import build_corridor
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.road_motion import ground_motion,measured_curvature,TurnPathTracker,PathContinuityFilter
from dataclasses import replace
from ruralav.perception.quality import needs_refinement
from ruralav.perception.surface import PavedSurfaceRecovery
from ruralav.types import RoadGeometry, VisualMotion
from test_centerline import W,H,WW,WH,camera,road_prob


def geometry(c2=0.):
    cfg,cam=load_config(),camera()
    ex=RoadExtractor(cfg,W,H,WW,WH)
    tr=CenterlineTracker(cfg,cam)
    scan=ex.extract(road_prob(cam,0.,0.,c2),cam.horizon_v())
    for i in range(6):g=tr.update(scan,i/16)
    return cfg,cam,ex,tr,scan,g


@pytest.mark.parametrize("curve",[-.025,0.,.025])
def test_curved_corridor_and_reference_share_actual_road_boundaries(curve):
    cfg,cam,ex,tr,scan,g=geometry(curve)
    assert g.usable
    polygon=build_corridor(g,cam,cfg,None)
    assert polygon is not None
    n=len(polygon)//2
    lx,ly=cam.image_to_ground(polygon[:n,0],polygon[:n,1])
    rx,ry=cam.image_to_ground(polygon[n:][::-1,0],polygon[n:][::-1,1])
    assert np.all(ly <= g.left_ground[:,1]+1e-6)
    assert np.all(ry >= g.right_ground[:,1]-1e-6)
    assert np.all(ly>ry)
    assert np.allclose(polyval(g.ref_coef,g.ref_ground[:,0]),g.ref_ground[:,1])
    assert np.allclose(np.column_stack(cam.ground_to_image(*g.ref_ground.T)),g.ref_px)


def test_lost_road_has_no_invented_straight_corridor():
    assert build_corridor(RoadGeometry(),camera(),load_config(),None) is None


def test_corridor_does_not_bridge_a_current_pavement_gap():
    cfg,cam,ex,tr,scan,g=geometry()
    g.support_mask=g.support_mask.copy()
    g.support_mask[225:240]=0
    polygon=build_corridor(g,cam,cfg,None)
    assert polygon is not None
    assert np.all(polygon[:,1]<450.) or np.all(polygon[:,1]>=480.)


def test_hold_is_removed_when_current_view_no_longer_contains_road():
    cfg,cam,ex,tr,scan,g=geometry()
    missing=ex.extract(np.zeros((WH,WW),np.float32),cam.horizon_v())
    failed=tr.update(missing,6/16)
    assert failed.status=="fail"
    assert failed.center_px is None and failed.ref_px is None
    assert build_corridor(failed,cam,cfg,None) is None


def test_measured_homography_moves_prior_without_refreshing_observation():
    cfg,cam,ex,tr,scan,g=geometry(.008)
    old_time,old_conf=tr.last_t,tr.last_conf
    points=g.center_px.copy()
    transform=np.array([[1.,.015,-12.],[0.,1.,1.],[0.,0.,1.]])
    expected=cv2.perspectiveTransform(points[:,None,:],transform)[:,0]
    assert tr.warp_prior(transform)
    x,y=cam.image_to_ground(expected[:,0],expected[:,1])
    u,v=cam.ground_to_image(x,polyval(tr.c,x))
    assert np.median(np.linalg.norm(np.c_[u,v]-expected,axis=1))<2.
    assert tr.last_t==old_time and tr.last_conf==old_conf


def test_ground_motion_requires_well_distributed_current_pavement_matches():
    cam=camera()
    a=np.array([[x,y] for y in np.linspace(470,620,5) for x in np.linspace(300,950,8)])
    b=a+[8.,2.]
    m=VisualMotion(valid=True,points_px=b,flow_px=b-a)
    full=np.ones((WH,WW),np.float32)
    transform=ground_motion(m,full,full,cam)
    assert transform is not None
    moved=cv2.perspectiveTransform(a[:,None,:],transform)[:,0]
    assert np.max(abs(moved-b))<.1
    assert ground_motion(m,full,np.zeros_like(full),cam) is None
    m.points_px,m.flow_px=b[:8],(b-a)[:8]
    assert ground_motion(m,full,full,cam) is None


def surface_scene():
    p=np.zeros((WH,WW),np.float32)
    sidewalk=np.zeros_like(p)
    p[int(.80*WH):,:]=.98
    sidewalk[int(.53*WH):int(.80*WH),:]=.98
    img=np.full((H,W,3),115,np.uint8)
    img[:int(.53*H)]=(40,110,35)
    return p,sidewalk,img


def test_broad_matching_concrete_can_recover_from_sidewalk_misclassification():
    p,s,img=surface_scene()
    recovery=PavedSurfaceRecovery(load_config())
    out=recovery.refine(p,s,img,.47*H)
    assert np.mean(out[int(.56*WH):int(.78*WH),int(.3*WW):int(.7*WW)]>.5)>.95
    assert np.array_equal(out[:int(.50*WH)],p[:int(.50*WH)])
    assert np.array_equal(p[int(.56*WH):int(.78*WH)],np.zeros_like(p[int(.56*WH):int(.78*WH)]))


def test_lateral_sidewalk_is_not_added_to_visible_road():
    p=np.zeros((WH,WW),np.float32)
    p[170:,220:420]=.98
    s=np.zeros_like(p);s[170:,:210]=.98;s[170:,430:]=.98
    recovery=PavedSurfaceRecovery(load_config())
    out=recovery.refine(p,s,np.full((H,W,3),115,np.uint8),.47*H)
    assert np.array_equal(out,p)
    assert recovery.last_fraction==0.


def test_pavement_recovery_excludes_objects_and_different_appearance():
    p,s,img=surface_scene()
    recovery=PavedSurfaceRecovery(load_config())
    out=recovery.refine(p,s,img,.47*H,[(500.,420.,700.,550.)])
    assert not np.any(out[220:270,255:345]>.5)
    img[int(.53*H):int(.80*H)]=(40,130,35)
    out=recovery.refine(p,s,img,.47*H)
    assert np.array_equal(out,p)


def test_reset_clears_reference_restoration_and_processing_clock():
    cfg,cam,ex,tr,scan,g=geometry()
    assert tr.ref_factor is not None and tr.process_t is not None
    tr.reset()
    assert tr.ref_factor is None and tr.process_t is None


def rigid_motion(cam,angle=-.01,distance=.30):
    points=np.array([[x,y] for x in [4.,6.,10.,15.] for y in [-2.,0.,2.]])
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    moved=points@rotation.T+[-distance,0.]
    a=np.column_stack(cam.ground_to_image(*points.T))
    b=np.column_stack(cam.ground_to_image(*moved.T))
    transform,_=cv2.findHomography(a,b,0)
    return transform


@pytest.mark.parametrize("angle",[-.01,.01])
def test_motion_curvature_has_known_turn_sign_and_radius(angle):
    cam=camera()
    transform=rigid_motion(cam,angle)
    value=measured_curvature(transform,cam)
    assert value == pytest.approx(-angle/.30,rel=.01)


def test_ambiguous_turn_uses_measured_curve_and_retains_low_confidence():
    cfg,cam,ex,tr,scan,g=geometry()
    g.conf_parts['inferred_fraction']=.7
    g.width=4.
    motion=VisualMotion(valid=True,yaw_rate_deg_s=-10.)
    turn=TurnPathTracker(cfg,cam)
    transform=rigid_motion(cam,.006,.30)
    p=np.ones((WH,WW),np.float32)
    guided=turn.update(g,motion,transform,p,0.)
    assert guided.conf_parts.get('motion_guided')==1.
    assert guided.status=='low' and guided.confidence<=.4
    assert np.all(np.diff(guided.ref_ground[:,1])<0.)
    assert np.allclose(polyval(guided.ref_coef,guided.ref_ground[:,0]),guided.ref_ground[:,1])
    assert np.array_equal(turn.update(g,motion,transform,np.zeros_like(p),1.).ref_px,g.ref_px)
    turn.reset()
    assert turn.curvature is None and turn.last_t is None


def test_road_filling_the_entire_view_does_not_establish_measured_centerline():
    cfg,cam=load_config(),camera()
    ex=RoadExtractor(cfg,W,H,WW,WH)
    scan=ex.extract(np.ones((WH,WW),np.float32),cam.horizon_v())
    assert not scan.ok


def test_out_of_view_verges_do_not_trigger_redundant_semantic_refinement():
    g=RoadGeometry(status='low',confidence=.5,conf_parts={
        'inferred_fraction':.5,'fit':.9,'inlier_frac':.95,'seg':.8,'temporal':.8})
    assert not needs_refinement(g)
    g.conf_parts['seg']=.2
    assert needs_refinement(g)
    g.status='hold'
    assert needs_refinement(g)


def test_final_center_and_reference_filter_reduces_jitter_without_stale_output():
    cfg,cam,ex,tr,scan,base=geometry()
    tracker=PathContinuityFilter(cfg,cam)
    raw,filtered=[],[]
    for i in range(24):
        delta=.12*(-1)**i
        c,r=base.coef.copy(),base.ref_coef.copy()
        c[0]+=delta;r[0]+=delta
        center=base.center_ground.copy();ref=base.ref_ground.copy()
        center[:,1]+=delta;ref[:,1]+=delta
        g=replace(base,coef=c,ref_coef=r,center_ground=center,ref_ground=ref,support_mask=None)
        result=tracker.update(g,None,i/16)
        raw.append(delta);filtered.append(result.coef[0]-base.coef[0])
        assert np.allclose(polyval(result.ref_coef,result.ref_ground[:,0]),result.ref_ground[:,1])
        assert np.allclose(result.center_ground[:,1],polyval(result.coef,result.center_ground[:,0]))
    assert np.std(np.diff(filtered)[4:])<.7*np.std(np.diff(raw)[4:])
    failed=RoadGeometry()
    assert tracker.update(failed,None,24/16) is failed
    assert tracker.previous is None
    restored=tracker.update(base,None,25/16)
    assert restored is base


def test_final_path_filter_discards_history_on_seek():
    cfg,cam,ex,tr,scan,base=geometry()
    filt=PathContinuityFilter(cfg,cam)
    filt.update(base,None,5.)
    current=copy.deepcopy(base)
    current.coef[0]+=.3
    assert filt.update(current,None,2.) is current
    filt.reset()
    assert filt.previous is None and filt.last_t is None


def test_measured_turn_does_not_blend_with_opposite_boundary_guess():
    cfg,cam,ex,tr,scan,left=geometry(.02)
    cfg,cam,ex,tr,scan,right=geometry(-.02)
    right=replace(right,conf_parts={**right.conf_parts,"motion_guided":1.},support_mask=None)
    filt=PathContinuityFilter(cfg,cam)
    filt.update(replace(left,support_mask=None),None,0.)
    result=filt.update(right,None,1/16)
    x=min(10.,result.x_far)
    derivative=np.polynomial.polynomial.polyval(x,np.polynomial.polynomial.polyder(result.coef))
    assert derivative<0.
    assert np.allclose(result.coef,right.coef)


def test_motion_guided_path_is_not_blended_with_boundary_polynomial():
    cfg,cam,ex,tr,scan,base=geometry()
    guided=replace(base,conf_parts={**base.conf_parts,"motion_guided":1.})
    filt=PathContinuityFilter(cfg,cam)
    filt.update(base,None,0.)
    assert filt.update(guided,None,1/16) is guided
