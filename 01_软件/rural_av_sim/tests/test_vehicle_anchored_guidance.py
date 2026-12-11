"""Display corridor has a fixed base on the vehicle heading line and stays continuous through turns."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import ConfigError, validate_road_guidance
from ruralav.planning.anchored_guidance import SOURCE, VehicleAnchoredGuidance
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import RoadGuidanceOutput
from test_road_guidance import scene, warm
import test_pavement_motion_guidance as motion_scene


def anchored(cfg, camera):
    return VehicleAnchoredGuidance(cfg, [camera])


def near_pavement(camera, centre_y, half_width=3.):
    """Pavement that also covers the camera's near field (the source scenes start at 5 m)."""
    v, u = np.mgrid[0:camera.height, 0:camera.width]
    x, y = camera.image_to_ground(u.ravel(), v.ravel())
    x, y = x.reshape(v.shape), y.reshape(v.shape)
    with np.errstate(invalid="ignore"):
        return ((x > 0) & (np.abs(y-centre_y(x)) <= half_width)).astype(np.uint8)


def bottom_centre_u(result):
    pixels = np.asarray(result.polygon_px)
    n = len(pixels)//2
    return .5*(pixels[0, 0]+pixels[2*n-1, 0])


def supported(result, mask):
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(raster, [np.rint(np.asarray(result.polygon_px)).astype(np.int32)], 1)
    return np.mean(mask[raster > 0] > 0) >= .99


@pytest.mark.parametrize("offset", [-1.2, 0., 1.2])
def test_near_end_sits_on_vehicle_centre_whatever_the_reference_offset(offset):
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    road = replace(road, ref_ground=road.ref_ground+[0., offset])
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    assert source.valid
    mask = near_pavement(camera, lambda x: 0.*x, 3.+abs(offset))
    result = anchored(cfg, camera).update(source, None, 3/16., mask, 8.)
    assert result.valid and result.vehicle_anchored
    assert result.center_ground[0, 1] == pytest.approx(0., abs=1e-9)
    assert result.anchor_offset_m == pytest.approx(offset, abs=.05)
    u, _ = camera.ground_to_image(*result.center_ground[:1].T)
    assert float(u[0]) == pytest.approx(camera.cx, abs=.5)
    assert bottom_centre_u(result) == pytest.approx(camera.cx, abs=4.)
    # Far part keeps the road's own shape and position.
    far = result.center_ground[-1]
    assert far[1] == pytest.approx(np.interp(far[0], road.ref_ground[:, 0], road.ref_ground[:, 1]), abs=.05)
    assert result.width_m == source.width_m
    assert supported(result, mask)


def test_bottom_does_not_slide_when_source_jumps_between_frames():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    stage = anchored(cfg, camera)
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    mask = near_pavement(camera, lambda x: 0.*x, 4.)
    positions = []
    for index, shift in enumerate((0., .9, -.9, .6, 0.)):
        moved = replace(source, center_ground=source.center_ground+[0., shift])
        result = stage.update(moved, None, 1.+index/16., mask, 8.)
        assert result.vehicle_anchored
        positions.append(bottom_centre_u(result))
    assert np.ptp(positions) < 1.


def test_base_stays_fixed_when_the_centre_line_is_not_on_pavement():
    """The base is a display convention: a verge under it is reported, it does not move the band."""
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    assert source.valid
    clear = near_pavement(camera, lambda x: 0.*x, 6.)
    mask = clear.copy()
    mask[int(.9*camera.height):, :int(camera.cx)+40] = 0     # verge under the vehicle centre line
    stage = anchored(cfg, camera)
    reference = stage.update(source, None, 3/16., clear, 8.)
    result = anchored(cfg, camera).update(source, None, 3/16., mask, 8.)
    assert result.valid and result.vehicle_anchored and not result.pavement_unverified
    assert np.allclose(np.asarray(result.polygon_px)[[0, -1]], np.asarray(reference.polygon_px)[[0, -1]])
    assert result.near_pavement_fraction < .9 < reference.near_pavement_fraction


def test_base_pixels_do_not_follow_dynamic_pitch_or_the_source():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    mask = near_pavement(camera, lambda x: 0.*x, 6.)
    live = replace(camera)
    stage = VehicleAnchoredGuidance(cfg, [live, camera])
    corners = []
    for index, (pitch, shift) in enumerate(((0., 0.), (.004, .8), (-.004, -.8), (.002, .3))):
        live.pitch = camera.pitch+pitch
        moved = replace(source, center_ground=source.center_ground+[0., shift], polygon_px=None)
        result = stage.update(moved, None, 1.+index/16., mask, 8.)
        assert result.vehicle_anchored
        corners.append(np.asarray(result.polygon_px)[[0, -1]].ravel())
    assert np.ptp(corners, axis=0).max() < .01


def test_far_part_off_pavement_is_cut_but_the_near_band_remains():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    full = near_pavement(camera, lambda x: 0.*x, 6.)
    v, u = np.mgrid[0:camera.height, 0:camera.width]
    x, _ = camera.image_to_ground(u.ravel(), v.ravel())
    with np.errstate(invalid="ignore"):
        short = full*(x.reshape(v.shape) < 14.)
    result = anchored(cfg, camera).update(source, None, 1., short.astype(np.uint8), 8.)
    reference = anchored(cfg, camera).update(source, None, 1., full, 8.)
    assert result.valid and result.center_ground[-1, 0] < 14.5 < reference.center_ground[-1, 0]
    assert supported(result, short)


def test_band_stops_before_a_detected_object_and_never_covers_it():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    mask = near_pavement(camera, lambda x: 0.*x, 6.)
    (u1, u2), (v1, _) = camera.ground_to_image([12., 12.], [.9, -.9])
    box = (float(min(u1, u2)), float(v1)-80., float(max(u1, u2)), float(v1))
    result = anchored(cfg, camera).update(source, None, 1., mask, 8., boxes=[box])
    free = anchored(cfg, camera).update(source, None, 1., mask, 8.)
    assert result.valid and result.center_ground[-1, 0] < 12. < free.center_ground[-1, 0]
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(raster, [np.rint(np.asarray(result.polygon_px)).astype(np.int32)], 1)
    assert not raster[int(box[1]):int(box[3])-1, int(box[0])+1:int(box[2])].any()


def test_one_frame_source_dropout_does_not_make_the_length_jump():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    mask = near_pavement(camera, lambda x: 0.*x, 6.)
    stage = anchored(cfg, camera)
    lengths = []
    for index in range(8):
        current = source
        if index == 5:      # the source band is cut to a stub for one frame; pavement is unchanged
            keep = source.center_ground[:, 0] < source.center_ground[0, 0]+5.
            current = replace(source, center_ground=source.center_ground[keep], polygon_px=None)
        lengths.append(stage.update(current, None, 1.+index/16., mask, 8.).distance_m)
    assert np.abs(np.diff(lengths)).max() < 3.


@pytest.mark.parametrize("sign", [-1., 1.])
def test_motion_trend_keeps_corridor_when_road_guidance_is_lost(sign):
    cfg, camera, prediction, _ = motion_scene.scene(sign)
    yaw = np.radians(prediction.yaw_rate_deg_s)/prediction.speed_mps    # path curvature 1/m
    mask = near_pavement(camera, lambda x: .5*yaw*x*x)
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="等待本帧可靠道路观测，不沿用历史走廊")
    result = anchored(cfg, camera).update(lost, prediction, 1., mask, 5.)
    assert result.valid and result.source == SOURCE and not result.pavement_unverified
    u, _ = camera.ground_to_image(*result.center_ground[:1].T)
    assert float(u[0]) == pytest.approx(camera.cx, abs=.5)
    assert sign*result.target_y_m > 0.
    # The steering target lies on the measured arc, so pure pursuit returns its curvature.
    assert 2.*result.target_y_m/(result.target_x_m**2+result.target_y_m**2) == pytest.approx(yaw, rel=.02)
    assert result.confidence <= .45
    assert supported(result, mask)


def test_motion_trend_refuses_unobserved_or_slow_motion():
    cfg, camera, prediction, mask = motion_scene.scene(1.)
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="lost")
    stage = anchored(cfg, camera)
    for bad in (replace(prediction, motion_observation_status="predicted"),
                replace(prediction, wiper_guard_active=True),
                replace(prediction, source="wiper_short_motion_prediction")):
        assert stage.update(lost, bad, 1., mask, 5.) is lost
    assert stage.update(lost, prediction, 1., mask, 1.5) is lost


def test_anchor_can_be_disabled_and_config_is_validated():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["vehicle_anchor"] = {"enabled": False}
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    assert anchored(cfg, camera).update(source, None, 1., road.support_mask, 8.) is source
    validate_road_guidance({"road_guidance": {"vehicle_anchor": {"enabled": True, "blend_m": 8., "coast_s": .6}}})
    for bad in ({"enabled": 1}, {"blend_m": 0.}, {"fallback_max_confidence": 2.}, {"coast_s": 5.},
                {"lock_base": 1}, []):
        with pytest.raises(ConfigError):
            validate_road_guidance({"road_guidance": {"vehicle_anchor": bad}})


def test_road_out_of_view_keeps_a_flagged_motion_band_for_a_limited_time():
    cfg, camera, prediction, _ = motion_scene.scene(1.)
    prediction = replace(prediction, yaw_rate_deg_s=12.)
    wall = np.zeros((camera.height, camera.width), np.uint8)     # road has left the camera view
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="lost")
    cfg["road_guidance"]["vehicle_anchor"] = {"hold_max_s": .5}
    stage = anchored(cfg, camera)
    results = [stage.update(lost, prediction, k/16., wall, 5.) for k in range(16)]
    held = results[0]
    assert held.valid and held.pavement_unverified and held.confidence <= .30 and held.target_y_m > 0.
    assert held.center_ground[-1, 0]-held.center_ground[0, 0] <= 12.+1e-6     # shorter than a road band
    assert not results[-1].valid                        # limited, never indefinite
    cfg["road_guidance"]["vehicle_anchor"] = {"turn_hold": False}
    assert anchored(cfg, camera).update(lost, prediction, 0., wall, 5.) is lost


def test_driving_straight_at_non_pavement_draws_nothing():
    cfg, camera, prediction, _ = motion_scene.scene(1.)
    straight = replace(prediction, yaw_rate_deg_s=1.5)
    fence = np.zeros((camera.height, camera.width), np.uint8)
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="lost")
    assert anchored(cfg, camera).update(lost, straight, 0., fence, 5.) is lost
    # Recognised pavement under the vehicle's immediate path is enough, also when a far patch is missing.
    patchy = near_pavement(camera, lambda x: 0.*x, 6.)
    v, u = np.mgrid[0:camera.height, 0:camera.width]
    x, _ = camera.image_to_ground(u.ravel(), v.ravel())
    with np.errstate(invalid="ignore"):
        hole = (x.reshape(v.shape) > 4.) & (x.reshape(v.shape) < 4.6)
    patchy[hole] = 0
    result = anchored(cfg, camera).update(lost, straight, 0., patchy, 5.)
    assert result.valid and result.pavement_unverified


def test_tight_turn_arc_outside_the_view_still_shows_its_direction():
    cfg, camera, prediction, _ = motion_scene.scene(1.)
    wall = np.zeros((camera.height, camera.width), np.uint8)
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="lost")
    for sign in (-1., 1.):
        tight = replace(prediction, yaw_rate_deg_s=sign*43., speed_mps=3., raw_speed_mps=3.)   # radius 4 m
        result = anchored(cfg, camera).update(lost, tight, 0., wall, 3.)
        assert result.valid and result.pavement_unverified and "示意" in result.reason
        assert sign*result.target_y_m > 0. and sign*(result.center_ground[-1, 1]-result.center_ground[0, 1]) > 0.


def test_missing_observation_coasts_briefly_with_a_flag_then_stops():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    source = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    mask = near_pavement(camera, lambda x: 0.*x, 6.)
    lost = RoadGuidanceOutput(enabled=True, valid=False, reason="lost")
    stage = anchored(cfg, camera)
    shown = stage.update(source, None, 1., mask, 8.)
    results = [stage.update(lost, None, 1.+k/16., np.zeros_like(mask), 8.) for k in range(1, 16)]
    first = results[0]
    assert first.valid and first.pavement_unverified and first.observation_age_s == pytest.approx(1/16.)
    assert first.confidence <= .30 and first.source == shown.source
    assert np.allclose(np.asarray(first.polygon_px)[[0, -1]], np.asarray(shown.polygon_px)[[0, -1]])
    ages = [r.observation_age_s for r in results if r.valid]
    assert max(ages) <= .6+1e-9 and not results[-1].valid
    # Nothing is kept without a preceding observed band, at standstill, or when disabled.
    assert anchored(cfg, camera).update(lost, None, 1., mask, 8.) is lost
    stage = anchored(cfg, camera)
    stage.update(source, None, 1., mask, 8.)
    assert stage.update(lost, None, 1.+1/16., mask, 0.) is lost
    cfg["road_guidance"]["vehicle_anchor"] = {"coast_s": 0.}
    stage = anchored(cfg, camera)
    stage.update(source, None, 1., mask, 8.)
    assert stage.update(lost, None, 1.+1/16., mask, 8.) is lost


def test_near_part_of_a_road_path_leans_on_the_measured_arc_and_the_far_part_keeps_the_road():
    cfg, camera, prediction, _ = motion_scene.scene(1.)
    cfg["road_guidance"]["vehicle_anchor"] = {"motion_weight": 1., "motion_full_until_m": 12., "motion_zero_at_m": 30.,
                                              "motion_median_window_s": .3}
    stage = anchored(cfg, camera)
    x = np.linspace(2., 40., 80)
    road = np.column_stack((x, np.zeros_like(x)))                      # the road reference says straight
    arc = stage._motion_points(prediction, 5., 1., smooth=True)         # the vehicle is turning left
    fused = stage._with_motion(road, arc)
    expected = np.interp(10., arc[:, 0], arc[:, 1])
    assert np.interp(10., fused[:, 0], fused[:, 1]) == pytest.approx(expected, abs=1e-2) and expected > .05
    assert np.interp(21., fused[:, 0], fused[:, 1]) == pytest.approx(.5*np.interp(21., arc[:, 0], arc[:, 1]), abs=1e-2)
    assert np.all(fused[fused[:, 0] >= 30., 1] == 0.)                  # far ahead: road geometry only
    cfg["road_guidance"]["vehicle_anchor"] = {"motion_weight": 0.}
    assert anchored(cfg, camera)._with_motion(road, arc) is road
    assert stage._with_motion(road, None) is road                       # no current motion: road only


def test_measured_arc_uses_the_recent_median_yaw_only_when_asked():
    cfg, camera, prediction, _ = motion_scene.scene(1.)
    cfg["road_guidance"]["vehicle_anchor"] = {"motion_median_window_s": .3}
    stage = anchored(cfg, camera)
    for k, yaw in enumerate((3., 3., 3., 3., 12.)):                     # one deviating frame
        jumpy = replace(prediction, yaw_rate_deg_s=yaw)
        raw = stage._motion_points(jumpy, 5., k/16.)
        steady = stage._motion_points(jumpy, 5., k/16., smooth=True)
    assert raw[-1, 1] > 2.*steady[-1, 1]                                # the drawn fallback follows this frame
    reference = stage._motion_points(replace(prediction, yaw_rate_deg_s=3.), 5., 4/16., smooth=False)
    assert steady[-1, 1] == pytest.approx(reference[-1, 1], rel=1e-6)
