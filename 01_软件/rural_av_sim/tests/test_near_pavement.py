import copy

import numpy as np

from ruralav.config import load_config,apply_camera_profile
from ruralav.perception.surface import PavedSurfaceRecovery


def scene():
    cfg,_=apply_camera_profile(load_config(),'云E29729_2.mp4')
    p=np.zeros((360,640),np.float32);p[220:]=.98
    s=np.zeros_like(p);p[285:,260:610]=.10;s[285:,260:610]=.90
    hint=np.zeros_like(p);hint[220:]=.98
    image=np.full((720,1280,3),115,np.uint8);image[:440]=(40,110,35)
    return cfg,p,s,hint,image


def test_bottom_connected_false_sidewalk_is_recovered_with_independent_current_road_evidence():
    cfg,p,s,hint,image=scene();original=p.copy()
    recovery=PavedSurfaceRecovery(cfg)
    out=recovery.recover_near(p,s,hint,image,340.)
    assert recovery.needs_near_review(p,s)
    assert np.mean(out[300:350,300:570]>.5)>.98
    assert np.array_equal(p,original)
    assert np.array_equal(out[:220],p[:220])
    assert recovery.last_near_fraction>0


def test_near_recovery_requires_a_road_hint_and_existing_road_seed():
    cfg,p,s,hint,image=scene();recovery=PavedSurfaceRecovery(cfg)
    assert np.array_equal(recovery.recover_near(p,s,None,image,340.),p)
    assert np.array_equal(recovery.recover_near(p,s,np.zeros_like(p),image,340.),p)
    p[:]=.1;s[:]=.9
    assert np.array_equal(recovery.recover_near(p,s,hint,image,340.),p)


def test_near_recovery_preserves_lateral_sidewalk_and_nonmatching_surface():
    cfg,p,s,hint,image=scene();recovery=PavedSurfaceRecovery(cfg)
    p[220:]=.98;s[:]=0
    p[220:,480:]=.1;s[220:,480:]=.9
    assert not recovery.needs_near_review(p,s)
    assert np.array_equal(recovery.recover_near(p,s,hint,image,340.),p)
    cfg,p,s,hint,image=scene()
    image[570:,520:1220]=(40,130,35)
    out=PavedSurfaceRecovery(cfg).recover_near(p,s,hint,image,340.)
    assert np.mean(out[300:350,300:570]>.5)<.02


def test_near_recovery_excludes_detected_occluders():
    cfg,p,s,hint,image=scene();recovery=PavedSurfaceRecovery(cfg)
    out=recovery.recover_near(p,s,hint,image,340.,[(650.,600.,1000.,700.)])
    assert np.all(out[305:345,330:490]<.5)
    assert np.mean(out[300:345,510:570]>.5)>.9


def test_consensus_recovery_is_scoped_to_requested_video():
    for name in ['云E29729_1.mp4','云E29415_2.mp4','unseen.mp4']:
        cfg,_=apply_camera_profile(load_config(),name)
        assert not PavedSurfaceRecovery(cfg).near_enabled
