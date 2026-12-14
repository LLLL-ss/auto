"""Synthetic metric geometry and measurement provenance from the ranging fixes."""
from itertools import product
import math
from random import Random

import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger
from ruralav.types import Obstacle


def camera(**kwargs):
    return CameraModel(640, 360, 450., 450., 320., 180., 0., 0., 1.5, True, **kwargs)


def ranger(**options):
    return ObstacleRanger({'obstacles': {'distance': options}}, camera(), {'verified': True})


def test_signed_homographies_recover_the_same_ground_and_reject_sky():
    """ranging_optimization v0.5.0. A negative matrix scale used to hide valid contacts."""
    rng = Random(503)
    forward = np.array([rng.uniform(5, 70) for _ in range(64)])
    left = np.array([rng.uniform(-2, 2) for _ in forward])
    # Independent level pinhole projection, focal length 450 px and height 1.5 m.
    u, v = 320 - 450 * left / forward, 180 + 675 / forward
    matrix = np.array([[0, 0, 675], [-1.5, 0, 480], [0, 1, -180]])
    for scale in (-100., -.001, 1., 3.75):
        cam = camera(H=scale * matrix)
        np.testing.assert_allclose(cam.image_to_ground(u, v), (forward, left))
        assert np.isnan(cam.image_to_ground(u, 360 - v)).all()
        assert np.isnan(cam.image_to_ground([320], [180])).all()


@pytest.mark.parametrize('method', ['ground', 'hybrid'])
def test_display_scale_is_reversible_and_cannot_manufacture_a_missing_reading(method):
    """reference_distance_adjustment v0.5.3 and test_range_display_revision. No compounding."""
    rng = Random(53)
    for x, y in product((5., 7.8, 16.), (-1., 0., 1.)):
        r = ranger(method=method)
        u, v = 320 - 450 * y / x, 180 + 675 / x
        ob = Obstacle(1, 'person', .9, (u-10, v-50, u+10, v), x_m=x, y_m=y)
        r.update([ob], 0.)
        raw = math.hypot(x, y)
        assert ob.distance_valid and ob.distance_m == pytest.approx(raw)
        for scale in [.2, 2., .55, *[rng.uniform(.2, 2.) for _ in range(6)], 1.]:
            r.set_reference_scale(scale, [ob])
            assert (ob.distance_m, ob.distance_forward_m, ob.distance_lateral_m) == pytest.approx(
                (scale*raw, scale*x, scale*y))
            assert (ob.distance_unadjusted_m, ob.distance_ground_m) == pytest.approx((raw, raw))
            assert ob.distance_estimated == (scale != 1.)
            assert (ob.x_m, ob.y_m) == (x, y)
        ob.wiper_contact_occluded = True
        r.update([ob], .0625)
        r.set_reference_scale(.55, [ob])
        assert not ob.distance_valid and math.isnan(ob.distance_m) and math.isnan(ob.distance_ground_m)


def test_bottom_clipping_uses_current_surface_without_contact_or_noise():
    """near_vehicle_ranging v0.5.2 → close_distance_display v0.5.4. Exercise both edges."""
    for x, z, missing in product((0, 500), (.2, 3., 8.), (0., -1., np.nan, np.inf)):
        r = ranger(height_priors_m={'car': [1.5, .3]})
        ob = Obstacle(2, 'car', .95, (x, 170, x + 140, 360))
        depth = np.full((360, 640), z, np.float32)
        depth[230:232, x+60:x+62] = .1
        r.update([ob], 0., depth)
        assert ob.distance_valid and ob.distance_status == 'partial'
        assert ob.distance_target == 'visible_surface' and ob.distance_source == 'metric3d'
        # Optical-axis depth z bounds horizontal distance even at the outermost pixel.
        assert z <= ob.distance_m <= z * math.hypot(1, 320 / 450)
        assert math.isnan(ob.distance_ground_m) and math.isnan(ob.distance_height_m)
        depth.fill(missing)
        r.update([ob], .06, depth)
        assert not ob.distance_valid and math.isnan(ob.distance_unadjusted_m)


def test_flow_predictions_cannot_become_new_measurements_or_refresh_their_deadline():
    """occlusion_detection v0.5.5, range_consistency_v0220 and test_range_evidence."""
    for fps, lifetime in product((10, 16, 30), (.15, .28)):
        r = ranger(track_consistency={'enabled': True, 'flow_coast_s': lifetime})
        box = (270, 155, 370, 247.5)  # 10 m
        car = Obstacle(1, 'car', .94, box)
        r.update([car], 0.)
        assert car.distance_m == pytest.approx(10.)
        for step in range(1, math.ceil(lifetime * fps) + 3):
            flow = Obstacle(1, 'car', .94, box, detection_source='optical_flow')
            r.update([flow], step / fps, np.full((360, 640), 3., np.float32))
            assert math.isnan(flow.distance_observation_m) and math.isnan(flow.x_m)
            if step / fps < lifetime:
                assert flow.distance_source == 'track_predicted' and flow.distance_m == pytest.approx(10.)
            else:
                assert not flow.distance_valid


def test_rider_borrows_only_the_covered_contact_and_keeps_its_provenance():
    """range_consistency_v0220 and test_range_evidence. Borrowing must survive list reordering."""
    for cls, u, reverse in product(('motorcycle', 'bicycle'), (100, 320, 530), (True, False)):
        r = ranger(track_consistency={'enabled': True})
        cycle = Obstacle(2, cls, .84, (u-30, 180, u+30, 270))
        rider = Obstacle(3, 'person', .95, (u-15, 130, u+15, 240))
        r.update([cycle, rider] if reverse else [rider, cycle], 0.)
        assert cycle.distance_valid and rider.distance_m == pytest.approx(cycle.distance_m)
        assert rider.distance_borrowed and math.isnan(rider.distance_observation_m)
        assert not cycle.distance_borrowed and math.isfinite(cycle.distance_observation_m)
