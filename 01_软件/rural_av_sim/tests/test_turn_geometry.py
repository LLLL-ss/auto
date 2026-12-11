from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.config import apply_camera_profile
from ruralav.geometry.poly import polyval
from ruralav.perception.obstacles import build_corridor
from ruralav.perception.turn_geometry import TurnGeometryGuard,reversal_amplitude,local_motion_curvature,prefer_turn_specialist
from ruralav.types import RoadGeometry,VisualMotion
from test_road_stability import geometry


def folded_road():
    cfg,cam,_,_,_,road=geometry()
    # A large image-space U from a weak polynomial, with genuine scan rows
    # still available to fit a conservative replacement.
    n=len(road.ref_ground)
    u=np.r_[np.linspace(.60,.15,n//2),np.linspace(.15,.70,n-n//2)]*cam.width
    px=np.c_[u,np.linspace(.94,.55,n)*cam.height]
    road=replace(road,status='low',confidence=.5,ref_px=px,center_px=px.copy(),
                 conf_parts={**road.conf_parts,'inferred_fraction':.7,'bilateral':.3})
    return cfg,cam,road


@pytest.mark.parametrize('sign',[-1.,1.])
def test_weak_fold_is_replaced_by_supported_consistent_low_confidence_path(sign):
    cfg,cam,road=folded_road()
    motion=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=sign*12.)
    prob=np.ones((360,640),np.float32)
    result=TurnGeometryGuard(cfg,cam).update(road,motion,prob,0.)
    assert result.usable and result.confidence<=.35
    assert result.conf_parts['turn_constrained']==1.
    assert result.ref_coef[2]*sign>0.
    assert reversal_amplitude(result.ref_px)<.04*cam.width
    assert np.allclose(polyval(result.ref_coef,result.ref_ground[:,0]),result.ref_ground[:,1])
    assert np.allclose(polyval(result.coef,result.center_ground[:,0]),result.center_ground[:,1])
    assert np.allclose(np.column_stack(cam.ground_to_image(*result.ref_ground.T)),result.ref_px)
    corridor=build_corridor(result,cam,cfg,None)
    assert corridor is not None and np.isfinite(corridor).all()


def test_guard_preserves_observed_s_bend_and_does_not_invent_motion():
    cfg,cam,road=folded_road();guard=TurnGeometryGuard(cfg,cam)
    confident=replace(road,conf_parts={'inferred_fraction':0.,'bilateral':1.,'inlier_frac':1.})
    m=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-12.)
    assert guard.update(confident,m,np.ones((360,640)),0.) is confident
    assert guard.update(road,VisualMotion(),np.ones((360,640)),0.) is road


def test_guard_withdraws_fold_if_current_pavement_does_not_support_candidate():
    cfg,cam,road=folded_road();guard=TurnGeometryGuard(cfg,cam)
    m=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-12.)
    result=guard.update(road,m,np.zeros((360,640)),0.)
    assert not result.usable and result.ref_px is None
    assert build_corridor(result,cam,cfg,None) is None
    assert guard.previous is None


def test_guard_clears_temporal_state_after_missing_geometry_or_explicit_reset():
    cfg,cam,road=folded_road();guard=TurnGeometryGuard(cfg,cam)
    m=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-12.)
    guard.update(road,m,np.ones((360,640)),0.)
    assert guard.previous is not None
    failed=RoadGeometry()
    assert guard.update(failed,m,np.ones((360,640)),.1) is failed
    assert guard.previous is None and guard.last_t is None


def test_turn_dataset_has_separate_events_and_explicit_weak_label_scope(tmp_path):
    from tools.train_turn_segformer import audit
    import hashlib
    import json
    from tools.annotate_turn_scenes import POLYGONS, build
    from tools.turn_scene_experiment import PROJECT, RECORD, sample
    root = RECORD / 'dataset'
    if not root.exists():
        # Clean installations keep the original movie and polygon recipe, not
        # the derived JPEGs. Rebuild in isolation; never repair a partial archive silently.
        sample(POLYGONS, record=tmp_path)
        build(record=tmp_path)
        root = tmp_path / 'dataset'
    report = audit(root)
    # Training was on Windows: normalize only serialization line endings.
    manifest = (root/'annotations.json').read_text(encoding='utf-8').replace('\n', '\r\n').encode('utf-8')
    original = json.loads((PROJECT/'models/segformer-b0-turn-scenes-20261108/training_metrics.json').read_text(encoding='utf-8'))
    assert original['audit']['manifest_sha256'] in (report['manifest_sha256'], hashlib.sha256(manifest).hexdigest())
    assert report['counts']=={'train':24,'val':8,'test':8}
    assert report['minimum_cross_split_gap_s']>=12.
    assert report['route_disjoint'] is False


@pytest.mark.parametrize('angle',[-.008,.008])
def test_local_pavement_motion_recovers_known_curvature_without_osd_speed(angle):
    from test_centerline import camera
    from test_road_stability import rigid_motion
    import cv2
    cam=camera();transform=rigid_motion(cam,angle,.30)
    points=np.array([[cam.width*x,cam.height*y] for y in [.64,.73,.82,.91] for x in [.2,.35,.5,.65,.8]],float)
    moved=cv2.perspectiveTransform(points[:,None,:],transform)[:,0]
    motion=VisualMotion(valid=True,confidence=.9,yaw_rate_deg_s=-np.sign(angle)*12.,points_px=moved,flow_px=moved-points)
    value=local_motion_curvature(motion,np.ones((360,640)),cam)
    assert value==pytest.approx(-angle/.30,rel=.03)
    assert local_motion_curvature(motion,np.zeros((360,640)),cam) is None


def test_corridor_smoothing_only_shrinks_inside_existing_supported_boundaries():
    import copy
    cfg,cam,_,_,_,road=geometry(.015)
    # A width profile with small alternating quantization errors.
    road=replace(road,left_ground=road.left_ground.copy(),right_ground=road.right_ground.copy())
    n=len(road.left_ground)
    jitter=.08*(-1.)**np.arange(n)
    road.left_ground[:,1]+=jitter;road.right_ground[:,1]+=jitter
    raw_cfg=copy.deepcopy(cfg);raw_cfg['obstacles']['corridor_smoothing_samples']=0
    raw=build_corridor(road,cam,raw_cfg,None)
    smooth=build_corridor(road,cam,cfg,None)
    assert raw.shape==smooth.shape
    n=len(raw)//2
    assert np.all(smooth[:n,0]>=raw[:n,0]-1e-7)
    assert np.all(smooth[n:,0]<=raw[n:,0]+1e-7)
    assert np.all(smooth[:n,0]<smooth[n:][::-1,0])
    pu,pv=cam.ground_to_image(*road.ref_ground.T)
    wl,wr=pu-smooth[:n,0],smooth[n:][::-1,0]-pu
    assert np.all(np.abs(np.diff(wl))<=np.abs(np.diff(pv))+1e-6)
    assert np.all(np.abs(np.diff(wr))<=np.abs(np.diff(pv))+1e-6)


def test_turn_camera_profile_preserves_fast_mode_and_other_camera_model():
    fast,_=apply_camera_profile(load_config('configs/fast.yaml'),'云E29729_2.mp4')
    standard,_=apply_camera_profile(load_config(),'云E29729_2.mp4')
    other,_=apply_camera_profile(load_config(),'云E29415_2.mp4')
    other_trip,_=apply_camera_profile(load_config(),'云E29729_1.mp4')
    assert fast['segmentation']['refinement']['enabled'] is False
    assert standard['segmentation']['refinement']['enabled'] is True
    assert fast['segmentation']['turn_specialist']['enabled']
    assert 'turn-scenes' in fast['segmentation']['turn_specialist']['model_dir']
    assert 'cityscapes' in fast['segmentation']['segformer']['model_dir']
    assert 'cityscapes' in other['segmentation']['segformer']['model_dir']
    assert 'cityscapes' in other_trip['segmentation']['segformer']['model_dir']


def test_turn_specialist_cannot_replace_observed_road_with_failure_or_worse_evidence():
    cfg,cam,_,_,_,base=geometry()
    prob=np.ones((360,640),np.float32)
    assert not prefer_turn_specialist(base,RoadGeometry(),prob,prob,cam)
    assert not prefer_turn_specialist(base,base,prob,prob,cam)
    weaker=replace(base,status='low',confidence=.35)
    assert not prefer_turn_specialist(base,weaker,prob,prob,cam)
    assert prefer_turn_specialist(RoadGeometry(),base,prob,prob,cam)
