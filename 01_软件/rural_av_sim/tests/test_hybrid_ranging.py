"""Known synthetic geometry and independent failure cases, not accuracy claims."""
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.config import load_config, ConfigError
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger, GroundContactRanger
from ruralav.types import Obstacle


def camera():
    return CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), .04, 1.5, True)


def object_at(cam, x=12., y=.5, track_id=1):
    u, v = cam.ground_to_image([x], [y])
    return Obstacle(track_id, "person", .95, (float(u[0]) - 20, float(v[0]) - 90, float(u[0]) + 20, float(v[0])))


def config(**options):
    return load_config(overrides={"obstacles": {"distance": {"height_fallback": False, "reference_scale": 1., **options}}})


def test_visible_side_clipped_contact_is_estimated_instead_of_dropped():
    cam = camera()
    ob = object_at(cam)
    ob.box = (0., 240., 60., ob.box[3])
    original = replace(ob)
    GroundContactRanger(config(), cam).update([original], 0.)
    ObstacleRanger(config(), cam).update([ob], 0.)
    assert not original.distance_valid
    assert ob.distance_valid and ob.distance_estimated and ob.distance_status == "low"
    assert "侧边" in ob.distance_note and "（" not in ob.distance_text


def test_depth_uses_optical_axis_and_camera_rotation_not_raw_z():
    cam = camera()
    cam.height_m = 1.5
    # Above the ground horizon: a ground-plane estimate must be rejected,
    # but a valid visible-surface depth may still support a metric estimate.
    ob = Obstacle(1, "car", .95, (720., 80., 800., 180.))
    depth = np.full((720, 1280), 15., np.float32)
    ranger = ObstacleRanger(config(), cam)
    ranger.update([ob], 0., depth)
    u, v = 759.5, 129.5  # Exact median pixel of the sampled ROI.
    z = 15.
    right = (u - cam.cx) / cam.fx * z
    forward = math.cos(cam.pitch) * z - math.sin(cam.pitch) * (v - cam.cy) / cam.fy * z
    assert ob.distance_source == "metric3d" and ob.distance_estimated
    assert ob.distance_m == pytest.approx(math.hypot(forward, right))
    assert ob.distance_m != pytest.approx(z, abs=.01)
    assert math.isnan(ob.x_m)


def test_consistent_ground_depth_fusion_preserves_known_position():
    cam = replace(camera(), pitch=0., yaw=0.)
    ob = object_at(cam, 12., 0.)
    ObstacleRanger(config(), cam).update([ob], 0., np.full((720, 1280), 12., np.float32))
    assert ob.distance_source == "ground_depth_fused"
    assert ob.distance_m == pytest.approx(12., abs=.01)
    assert ob.distance_lower_m < 12 < ob.distance_upper_m
    assert ob.distance_std_m >= .08 * 12


def test_contradictory_methods_have_visible_conflict_and_spanning_interval():
    cam = replace(camera(), pitch=0., yaw=0.)
    ob = object_at(cam, 8., 0.)
    ObstacleRanger(config(), cam).update([ob], 0., np.full((720, 1280), 28., np.float32))
    assert ob.distance_status == "conflict" and "分歧" in ob.distance_note
    assert "（" not in ob.distance_text
    assert ob.distance_confidence < .45
    assert ob.distance_lower_m < 8 and ob.distance_upper_m > 28
    assert ob.distance_ground_m == pytest.approx(8.) and ob.distance_depth_m > 27


def test_height_prior_recovers_horizon_failure_but_stays_low_confidence():
    cam = replace(camera(), pitch=0., yaw=0.)
    ob = Obstacle(1, "person", .95, (620., 330., 660., 360.))
    ObstacleRanger(config(height_fallback=True, height_priors_m={"person": [1.65, .3]}), cam).update([ob], 0.)
    assert ob.distance_source == "height_prior" and ob.distance_estimated
    assert ob.distance_m == pytest.approx(49.5)
    assert ob.distance_status == "low" and ob.distance_std_m >= .25 * ob.distance_m


def test_fully_hidden_object_never_uses_foreground_depth_or_height():
    cam = camera()
    hidden = Obstacle(1, "person", .9, (600., 200., 650., 400.))
    front = Obstacle(2, "car", .9, (560., 150., 720., 500.))
    ObstacleRanger(config(height_fallback=True), cam).update([hidden, front], 0., np.full((720, 1280), 8., np.float32))
    assert not hidden.distance_valid and "遮挡" in hidden.distance_note
    assert front.distance_valid


def test_truncated_base_keeps_current_surface_distance_with_depth():
    cam = camera()
    ob = Obstacle(1, "car", .9, (500., 200., 850., 719.))
    ObstacleRanger(config(), cam).update([ob], 0., np.full((720, 1280), 8., np.float32))
    assert ob.distance_valid and ob.distance_status == "partial"
    assert ob.distance_source == "metric3d" and ob.distance_target == "visible_surface"
    assert 7.5 < ob.distance_m < 8.5


def test_invalid_depth_and_missing_observation_never_reuse_old_values():
    cam = camera()
    ranger = ObstacleRanger(config(), cam)
    ob = object_at(cam)
    ranger.update([ob], 0.)
    assert ob.distance_valid
    ob.box = (600., 100., 640., 180.)
    ranger.update([ob], .0625, np.full((720, 1280), np.nan, np.float32))
    assert not ob.distance_valid and ob.track_id not in ranger.hist


def test_depth_can_supply_scale_without_ground_camera_height():
    cam = replace(camera(), calibrated=False, height_m=1.)
    ob = Obstacle(1, "car", .95, (620., 100., 660., 200.))
    ranger = ObstacleRanger(config(), cam)
    ranger.update([ob], 0., np.full((720, 1280), 20., np.float32))
    assert ob.distance_valid and ob.distance_source == "metric3d" and not cam.calibrated


def test_uncertainty_increases_near_horizon():
    cam = replace(camera(), pitch=0., yaw=0.)
    a, b = object_at(cam, 5., track_id=1), object_at(cam, 70., track_id=2)
    ObstacleRanger(config(), cam).update([a], 0.)
    ObstacleRanger(config(), cam).update([b], 0.)
    assert b.distance_std_m / b.distance_m > a.distance_std_m / a.distance_m


def test_homography_is_invariant_to_its_arbitrary_sign():
    cam = camera()
    x, y = np.meshgrid([4., 8., 15., 25.], [-2., 0., 2.])
    u, v = cam.ground_to_image(x.ravel(), y.ravel())
    h, _ = cv2.findHomography(np.c_[u, v], np.c_[x.ravel(), y.ravel()])
    for sign in [-1., 1.]:
        p = replace(cam, H=h * sign)
        xx, yy = p.image_to_ground(u, v)
        assert np.allclose(xx, x.ravel(), atol=1e-4)
        assert np.allclose(yy, y.ravel(), atol=1e-4)


@pytest.mark.parametrize("options", [{"method": "wrong"}, {"contact_sigma_px": 0},
                                     {"height_priors_m": {"person": [-1, .2]}}])
def test_invalid_fusion_configuration_is_rejected(options):
    with pytest.raises(ConfigError):
        ObstacleRanger(config(**options), camera())
