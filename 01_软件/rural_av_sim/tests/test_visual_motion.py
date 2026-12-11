"""Known camera rotations, independent moving objects, and lost-road UI/export."""
import csv
import math

import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.motion import VisualMotionTracker, use_motion_direction
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput, VisualMotion


def camera():
    return CameraModel(1280,720,1800.,1800.,639.5,359.5,0.,0.)


def correspondences(omega, outlier_fraction=0., roll=0.):
    rng=np.random.default_rng(11)
    # Independent pinhole projection of a static 3D scene after camera rotation
    # and forward translation; depths vary to test parallax rejection.
    u=rng.uniform(80,1200,400);v=rng.uniform(100,620,400);z=rng.uniform(12,90,400)
    x=(u-639.5)/1800*z;y=(v-359.5)/1800*z
    xx=np.cos(omega)*x+np.sin(omega)*z
    zz=-np.sin(omega)*x+np.cos(omega)*z-.25
    yy=y.copy()
    xx,yy=np.cos(roll)*xx-np.sin(roll)*yy,np.sin(roll)*xx+np.cos(roll)*yy
    a=np.c_[u,v];b=np.c_[639.5+1800*xx/zz,359.5+1800*yy/zz]
    n=round(len(a)*outlier_fraction)
    b[:n]+=rng.uniform(-60,60,(n,2))
    return a,b


@pytest.mark.parametrize('omega',[-.008,.008])
def test_rotation_sign_and_rate_with_translation_and_outliers(omega):
    tracker=VisualMotionTracker(load_config(),camera())
    a,b=correspondences(omega,.15)
    for _ in range(4):
        result=tracker._fit(a,b,1/16)
    assert result.valid
    assert result.direction==('left' if omega>0 else 'right')
    assert abs(result.yaw_rate_deg_s-math.degrees(omega)*16)<.8


def test_small_moving_region_cannot_establish_camera_motion():
    tracker=VisualMotionTracker(load_config(),camera())
    rng=np.random.default_rng(4)
    a=rng.uniform([500,300],[700,400],(200,2))
    assert not tracker._fit(a,a+[-10,0],1/16).valid


def test_body_roll_does_not_hide_right_turn():
    tracker=VisualMotionTracker(load_config(),camera())
    a,b=correspondences(-.008,.1,roll=.015)
    for _ in range(4):
        result=tracker._fit(a,b,1/16)
    assert result.valid and result.direction=='right'
    assert abs(result.yaw_rate_deg_s-math.degrees(-.008)*16)<1.


def test_forward_translation_with_roll_does_not_create_a_turn():
    tracker=VisualMotionTracker(load_config(),camera())
    a,b=correspondences(0.,.1,roll=.012)
    for _ in range(5):
        result=tracker._fit(a,b,1/16)
    assert result.valid and result.direction=='straight'
    assert abs(result.yaw_rate_deg_s)<.8


@pytest.mark.parametrize('fy,dist', [
    (700., None),
    (1500., np.array([-.35, .12, .003, -.002, 0.])),
    (700., np.array([-.35, .12, .003, -.002, 0.])),
])
@pytest.mark.parametrize('omega', [-.0125, .0125])
def test_calibrated_intrinsics_and_lens_distortion_do_not_bias_visual_yaw(fy, dist, omega):
    """Project a static 3D scene through the actual camera, independent of flow fitting."""
    cam = CameraModel(1280, 720, 1500., fy, 639.5, 359.5,
                      math.radians(12.), math.radians(2.), dist=dist)
    rng = np.random.default_rng(71)
    uv = rng.uniform([70., 75.], [1210., 645.], (500, 2))
    z = rng.uniform(12., 90., len(uv))
    points = np.c_[(uv[:, 0]-cam.cx)*z/cam.fx,
                   (uv[:, 1]-cam.cy)*z/cam.fy, z]
    def basis(heading):
        forward = np.array([np.cos(heading), np.sin(heading), 0.])
        left = np.array([-np.sin(heading), np.cos(heading), 0.])
        up = np.array([0., 0., 1.])
        return np.c_[-left, -np.sin(cam.pitch)*forward-np.cos(cam.pitch)*up,
                     np.cos(cam.pitch)*forward-np.sin(cam.pitch)*up]

    world = points @ basis(cam.yaw).T
    moved = (world-[.25, 0., 0.]) @ basis(cam.yaw+omega)
    a = cv2.projectPoints(points, np.zeros(3), np.zeros(3), cam.K, dist)[0][:, 0]
    b = cv2.projectPoints(moved, np.zeros(3), np.zeros(3), cam.K, dist)[0][:, 0]
    result = VisualMotionTracker(load_config(), cam)._fit(a, b, 1/16)
    assert result.valid
    assert result.direction == ('left' if omega > 0 else 'right')
    assert result.raw_yaw_rate_deg_s == pytest.approx(math.degrees(omega)*16, abs=.12)
    # Consumers transport road features in the original, distorted video coordinates.
    np.testing.assert_array_equal(result.points_px, b)
    np.testing.assert_allclose(result.flow_px, b-a)


def test_real_lk_tracks_rotation_and_clears_on_missing_frames():
    cam=camera();tracker=VisualMotionTracker(load_config(),cam)
    noise=np.random.default_rng(9).integers(0,255,(720,1280),dtype=np.uint8)
    base=cv2.GaussianBlur(noise,(3,3),.7)
    for k in range(6):
        angle=-.008*k;c,s=np.cos(angle),np.sin(angle)
        rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        image=cv2.warpPerspective(base,cam.K@rotation@np.linalg.inv(cam.K),(1280,720))
        result=tracker.update(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR),k/16)
    assert result.valid and result.direction=='right'
    assert abs(result.yaw_rate_deg_s-math.degrees(-.008)*16)<1.
    result=tracker.update(np.zeros((720,1280,3),np.uint8),6/16)
    assert not result.valid and result.direction=='unknown'
    assert math.isnan(result.yaw_rate_deg_s)
    assert not tracker.update(cv2.cvtColor(base,cv2.COLOR_GRAY2BGR),3.).valid


def test_motion_direction_does_not_fabricate_road_angles_or_geometry():
    road=RoadGeometry(status='fail')
    motion=VisualMotion(valid=True,direction='right',yaw_rate_deg_s=-12.,turn_angle_deg=-30.,confidence=.9)
    steer=use_motion_direction(SteeringOutput(),road,motion)
    assert steer.direction=='right' and steer.direction_source=='visual_motion'
    assert math.isnan(steer.road_heading_deg) and math.isnan(steer.front_wheel_deg)
    assert not road.usable and road.center_px is None


def test_visible_reliable_road_keeps_its_own_direction():
    road=RoadGeometry(status='ok',confidence=.95,conf_parts={'bilateral':1.})
    motion=VisualMotion(valid=True,direction='right',yaw_rate_deg_s=-12.)
    steer=use_motion_direction(SteeringOutput(direction='left',road_heading_deg=15.),road,motion)
    assert steer.direction=='left' and steer.direction_source=='road' and steer.road_heading_deg==15.


def test_export_distinguishes_visual_motion_from_missing_road(tmp_path):
    from ruralav.export import FrameCSV
    road=RoadGeometry(status='fail')
    motion=VisualMotion(valid=True,direction='right',yaw_rate_deg_s=-12.,turn_angle_deg=-30.,confidence=.9)
    steer=use_motion_direction(SteeringOutput(),road,motion)
    result=FrameResult(1,.0625,road,steer,motion=motion)
    path=tmp_path/'frames.csv';writer=FrameCSV(path,12)
    writer.write(result,{});writer.close()
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);row=next(reader)
    assert None not in row and all(v is not None for v in row.values())
    assert row['status']=='fail' and row['road_heading_deg']==''
    assert row['direction']=='right' and row['direction_source']=='visual_motion'
    assert float(row['motion_yaw_rate_deg_s'])==-12.
