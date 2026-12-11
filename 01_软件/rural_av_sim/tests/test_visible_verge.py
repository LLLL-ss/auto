import csv
import hashlib
import json
import math
import copy

import cv2
import numpy as np
import pytest

from ruralav.config import load_config,apply_camera_profile
from ruralav.perception.visible_verge import WidthHistory,normal_corridor,pixel_support,VisibleVergeTracker
from ruralav.perception.obstacles import _box_in_parametric_corridor,build_corridor
from ruralav.planning.steering import SteeringEstimator
from ruralav.types import RoadGeometry,FrameResult,VisualMotion
from ruralav.export import FrameCSV
from test_centerline import camera


def parametric_road(sign=-1.):
    cam=camera();cfg=load_config()
    angle=np.linspace(.18,.55,48);radius=22.
    reference=np.c_[radius*np.sin(angle),sign*radius*(1-np.cos(angle))]
    tangent=np.c_[np.cos(angle),sign*np.sin(angle)]
    normal=np.c_[-tangent[:,1],tangent[:,0]]
    center=reference+normal
    left=reference+3*normal;right=reference-normal
    cp=np.column_stack(cam.ground_to_image(*center.T));rp=np.column_stack(cam.ground_to_image(*reference.T))
    g=RoadGeometry(status='low',confidence=.45,path_model='polyline',width=4.,center_ground=center,
        ref_ground=reference,center_px=cp,ref_px=rp,left_ground=left,right_ground=right,
        x_near=reference[:,0].min(),x_far=reference[:,0].max(),support_mask=np.ones((360,640),np.uint8),
        conf_parts={'visible_verge':1.})
    return cfg,cam,g


@pytest.mark.parametrize('sign',[-1.,1.])
def test_parametric_corridor_uses_metric_normals_and_contains_actual_reference(sign):
    cfg,cam,g=parametric_road(sign)
    polygon=build_corridor(g,cam,cfg,None)
    assert polygon is not None and np.isfinite(polygon).all()
    assert cv2.contourArea(polygon.astype(np.float32))>4
    assert all(cv2.pointPolygonTest(polygon.astype(np.float32),tuple(map(float,p)),False)>=0 for p in g.ref_px[1:-1])
    n=len(polygon)//2
    assert n==len(g.ref_ground)
    left=np.column_stack(cam.image_to_ground(*polygon[:n].T))
    right=np.column_stack(cam.image_to_ground(*polygon[n:][::-1].T))
    assert np.max(np.linalg.norm(left-g.ref_ground,axis=1))<=1.+1e-6
    assert np.max(np.linalg.norm(right-g.ref_ground,axis=1))<=1.+1e-6


def test_parametric_reference_supports_lateral_geometry_without_fictitious_coefficients():
    cfg,cam,g=parametric_road()
    points=np.c_[np.full(40,10.),np.linspace(1.,-3.,40)]
    g.ref_ground=points;g.center_ground=points+[1.,0.]
    g.ref_px=np.column_stack(cam.ground_to_image(*points.T));g.coef=g.ref_coef=None
    g.x_near=g.x_far=10.
    out=SteeringEstimator(cfg,cam,None).update(g,10.,1.)
    assert g.usable and out.road_heading_deg==pytest.approx(-90.)
    assert out.preview_point_px is not None
    assert not out.front_wheel_reference_valid and not out.path_reference_valid
    assert math.isnan(out.front_wheel_deg)


def test_parametric_projection_is_independent_of_legacy_dynamic_horizon():
    cfg,stable,g=parametric_road()
    g.path_camera=stable
    legacy=copy.deepcopy(stable);legacy.pitch+=.04
    a=build_corridor(g,stable,cfg,None);b=build_corridor(g,legacy,cfg,None)
    assert np.allclose(a,b)
    out=SteeringEstimator(cfg,legacy,None).update(g,10.,1.)
    distances=np.linalg.norm(g.ref_px-np.array(out.preview_point_px),axis=1)
    assert distances.min()<1e-6
    tracker_cfg=load_config(overrides={'road':{'visible_verge':{'enabled':True}}})
    tracker=VisibleVergeTracker(tracker_cfg,stable)
    old=tracker.cam.pitch;stable.pitch+=.03
    assert tracker.cam.pitch==old


def test_parametric_obstacle_membership_handles_horizontal_corridor_without_extrapolation():
    p=np.array([[20.,100.],[180.,100.],[180.,130.],[20.,130.]])
    assert _box_in_parametric_corridor(p,60,95,115)
    assert not _box_in_parametric_corridor(p,190,220,115)
    assert not _box_in_parametric_corridor(p,60,95,145)


def test_export_records_polyline_vertices_and_leaves_polynomial_coefficients_blank(tmp_path):
    cfg,cam,g=parametric_road()
    out=SteeringEstimator(cfg,cam,None).update(g,10.,1.)
    frame=FrameResult(16,1.,g,out,corridor_px=build_corridor(g,cam,cfg,None))
    writer=FrameCSV(tmp_path/'frames.csv',12);writer.write(frame,{});writer.close()
    with (tmp_path/'frames.csv').open(encoding='utf-8-sig',newline='') as f:row=next(csv.DictReader(f))
    assert row['path_model']=='polyline' and row['c0']==row['c1']==row['c2']==''
    assert np.allclose(json.loads(row['reference_ground_points_json']),g.ref_ground,atol=1e-4)
    assert len(json.loads(row['corridor_polygon_px_json']))>=6


def test_width_history_is_causal_hash_checked_and_uses_filtered_observations(tmp_path):
    cam=camera();source=tmp_path/'video.mp4';source.write_bytes(b'local-test-recording')
    history=tmp_path/'width.json'
    payload={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'camera':{'width':cam.width,'height':cam.height,'fx':cam.fx},
             'observations':[{'t':2.,'width_h':4.,'filtered_width_h':4.1,'relative_mad':.03},
                             {'t':8.,'width_h':6.,'filtered_width_h':5.,'relative_mad':.05}]}
    history.write_text(json.dumps(payload))
    cfg=load_config(overrides={'road':{'visible_verge':{'width_history':str(history),'width_max_age_s':10.}}})
    width=WidthHistory(cfg,cam,source)
    assert width.at(1.) is None
    assert width.at(7.)==pytest.approx((4.1,5.,.03))
    width.update({'width_h':9.,'relative_mad':.1},7.)
    assert width.at(7.)==pytest.approx((4.1,5.,.03))
    assert width.at(20.) is None
    source.write_bytes(b'another-recording')
    assert WidthHistory(cfg,cam,source).at(7.) is None


def test_missing_evidence_cannot_invent_a_midpoint_or_corridor():
    cfg,cam,g=parametric_road()
    cfg['road']['visible_verge']={'enabled':True}
    tracker=VisibleVergeTracker(cfg,cam)
    raw=RoadGeometry(status='low',confidence=.35,coef=np.zeros(4),ref_coef=np.zeros(4),
        conf_parts={'inferred_fraction':.8},unit='h')
    motion=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-10.)
    result=tracker.update(raw,motion,np.ones((360,640)),np.ones((360,640)),1.)
    assert tracker.handled and not result.usable
    assert result.center_px is None and build_corridor(result,cam,cfg,None) is None


def test_full_view_pavement_cannot_inherit_a_confident_but_unobserved_midpoint():
    cfg,cam,g=parametric_road();cfg['road']['visible_verge']={'enabled':True}
    tracker=VisibleVergeTracker(cfg,cam)
    raw=RoadGeometry(status='ok',confidence=.9,coef=np.zeros(4),ref_coef=np.zeros(4),
        conf_parts={'bilateral':1.,'inferred_fraction':0.},unit='h')
    result=tracker.update(raw,VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-10.),
                          np.ones((360,640)),np.ones((360,640)),1.)
    assert tracker.handled and not result.usable


def test_visible_verge_is_scoped_to_target_video_and_segmentation_backend():
    cfg,_=apply_camera_profile(load_config(),'云E29729_2.mp4')
    assert VisibleVergeTracker(cfg,camera()).enabled
    other,_=apply_camera_profile(load_config(),'云E29729_1.mp4')
    assert not VisibleVergeTracker(other,camera()).enabled
    cfg['segmentation']['backend']='twinlitenet'
    assert not VisibleVergeTracker(cfg,camera()).enabled


def test_lost_motion_does_not_revert_to_an_unobserved_quadratic():
    cfg,cam,g=parametric_road();cfg['road']['visible_verge']={'enabled':True}
    tracker=VisibleVergeTracker(cfg,cam)
    raw=RoadGeometry(status='low',confidence=.35,coef=np.zeros(4),ref_coef=np.zeros(4),
                     conf_parts={'inferred_fraction':.8,'bilateral':.3})
    p=np.ones((360,640))
    tracker.update(raw,VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-10.),p,p,1.)
    result=tracker.update(raw,VisualMotion(),p,p,1.0625)
    assert tracker.handled and not result.usable


def transport_scene():
    cfg=load_config(overrides={'road':{'visible_verge':{'enabled':True}}});cam=camera()
    tracker=VisibleVergeTracker(cfg,cam)
    ref=np.c_[np.full(40,9.),np.linspace(1.,-3.,40)]
    center=ref+[1.,0.];left=ref+[3.,0.];right=ref-[1.,0.]
    edge=np.column_stack(cam.ground_to_image(*left.T))
    road=RoadGeometry(status='low',confidence=.4,path_model='polyline',path_camera=cam,width=4.,
        ref_ground=ref,center_ground=center,left_ground=left,right_ground=right,
        ref_px=np.column_stack(cam.ground_to_image(*ref.T)),center_px=np.column_stack(cam.ground_to_image(*center.T)),
        visible_edge_px=edge,conf_parts={'visible_verge':1.})
    tracker._remember(road,1.)
    before=np.array([[cam.width*x,cam.height*y] for x in [.2,.35,.5,.65,.8] for y in [.2,.3,.4,.5,.6,.7]],float)
    shift=np.array([2.,1.]);after=before+shift
    motion=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-10.,points_px=after,
                        flow_px=np.tile(shift,(len(after),1)),observation_dt_s=.0625)
    paved=np.zeros((360,640),np.float32)
    row=round((edge[0,1]+shift[1])*360/cam.height)
    paved[row:]=1.
    return tracker,motion,paved


def test_short_transport_requires_current_verge_and_does_not_refresh_observation_age():
    tracker,motion,paved=transport_scene()
    result=tracker._transport(motion,paved,paved,1.0625)
    assert result is not None and result.confidence<=.28
    assert result.conf_parts['verge_hold']==1.
    assert tracker.observed_t==1.
    assert result.path_model=='polyline' and result.coef is None
    assert tracker._transport(motion,paved,paved,1.25) is None


def test_green_pixels_without_current_verge_cannot_validate_a_held_path():
    tracker,motion,paved=transport_scene()
    assert tracker._transport(motion,np.ones_like(paved),np.ones_like(paved),1.0625) is None
