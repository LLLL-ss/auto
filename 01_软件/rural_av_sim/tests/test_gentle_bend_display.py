"""Offline-only regression tests for the two reported windows."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from ruralav.config import load_config, ConfigError
from ruralav.perception.display_centerline import DisplayCenterline
from ruralav.types import PredictionOutput, RoadGeometry, motion_evidence_warning
from test_straight_zero_and_selection import estimator, guidance


def motion(rate, **options):
    p = PredictionOutput(valid=True, source='constant_speed_yaw', speed_source='sensor', speed_mps=10.,
                         confidence=.9, yaw_rate_deg_s=rate, yaw_rate_std_deg_s=.03,
                         motion_observation_status='observed')
    return replace(p, **options)


@pytest.mark.parametrize('sign', [-1,1])
@pytest.mark.parametrize('fps', [10,16,30])
def test_confirmed_small_bend_and_seek(sign,fps):
    est=estimator(corroborated_bend=True); g=guidance(6*sign); p=motion(1.4*sign)
    rows=[est.update(p,i/fps,g) for i in range(fps)]
    assert rows[0].direction=='straight' and rows[-1].gentle_bend
    assert rows[-1].angle_deg==pytest.approx(6*sign,abs=.05)
    assert rows[-1].direction_text==('轻微左转' if sign>0 else '轻微右转')
    assert est.update(p,0.,g).direction=='straight'


@pytest.mark.parametrize('changes',[{'wiper_guard_active':True},{'motion_observation_status':'missing'},
    {'motion_observation_age_s':.1},{'speed_source':'constant_assumption'},{'yaw_rate_std_deg_s':2.}])
def test_no_small_bend_from_poor_or_stale_motion(changes):
    est=estimator(corroborated_bend=True)
    assert all(est.update(motion(1.4,**changes),i/16,guidance(6)).angle_deg==0. for i in range(24))


def test_no_small_bend_from_chatter_or_from_repeating_stale_corridor():
    est=estimator(corroborated_bend=True);g=guidance(6)
    assert all(est.update(motion(1.4*(-1)**i),i/16,g).angle_deg==0. for i in range(24))
    assert all(est.update(motion(1.4),2+i/16,replace(g,observation_age_s=.2)).angle_deg==0. for i in range(24))


def test_confirmed_exit_requires_current_road_and_current_motion():
    def run(current, rate):
        est=estimator(corroborated_bend=True,return_requires_release=True,tracking_tau_s=.30,target_median_window_s=.5)
        for i in range(20): est.update(motion(6.),i/16,guidance(30.))
        return [est.update(motion(rate),i/16,current) for i in range(20,24)]
    out=run(guidance(0.),0.)
    assert all('连续支持回正' not in x.note for x in out[:2])
    assert '连续支持回正' in out[-1].note
    assert out[-1].angle_deg < run(guidance(0.,observation_age_s=.2),0.)[-1].angle_deg
    assert all('连续支持回正' not in x.note for x in run(guidance(0.),5.))


def test_overlay_smooths_overlap_without_mutating_or_extending_recognition():
    f=DisplayCenterline();mask=np.ones((200,320),np.uint8)
    def road(x,lo=50,hi=150): return RoadGeometry(status='ok',center_px=np.array([[x,hi],[x,100],[x,lo]],float))
    f.update(road(50),0,320,200,mask); g=road(60,40,160);raw=g.center_px.copy()
    q=f.update(g,.0625,320,200,mask);assert np.all(q[:,0]>=50) and np.any(q[:,0]<60)
    assert np.array_equal(raw,g.center_px) and q[-1,1]>40 and q[0,1]<160
    mask[:]=0; q=f.update(road(80,70,130),.125,320,200,mask)
    assert np.all(q[:,0]==80) and q[:,1].min()>=70 and q[:,1].max()<=130
    assert f.update(RoadGeometry(status='fail'),.18,320,200,mask) is None
    assert np.array_equal(f.update(g,.25,320,200,mask),raw)


def test_evidence_warning_describes_source_without_promoting_score():
    est=estimator();g=guidance(-22,.45,source='motion_trend_guidance');turn=est.update(motion(-5),0.,g)
    r=SimpleNamespace(vehicle_turn=turn,road_guidance=g)
    assert '未独立确认' in motion_evidence_warning(r) and turn.confidence==.45
    r.road_guidance=replace(g,observation_age_s=.125);assert '沿用' in motion_evidence_warning(r)


def test_feature_switch_requires_boolean():
    with pytest.raises(ConfigError):load_config(overrides={'steering_wheel':{'corridor_control':{'corroborated_bend':'false'}}})
