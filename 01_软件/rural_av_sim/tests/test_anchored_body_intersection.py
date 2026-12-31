"""Contact with the vehicle body across a projected station, including between sample points."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.types import RoadGuidanceOutput
from test_marked_lane import CAM, VEH


def _sections(anchor, x):
    x = np.atleast_1d(x)
    return tuple(np.column_stack((x, np.full_like(x, sign*anchor.half, dtype=float))) for sign in (1, -1))


def _project_body(anchor, camera, x, fraction):
    y = (1.-2.*np.asarray(fraction))*anchor.body
    return np.column_stack(camera.ground_to_image(np.full_like(y, x, dtype=float), y))


def test_small_in_lane_box_cuts_current_guidance_and_prevents_coasting_on_the_old_one():
    anchor = VehicleAnchoredGuidance({}, [CAM], vehicle=VEH)
    x = np.arange(2.25, 7.01, .25)
    source = RoadGuidanceOutput(valid=True, source='painted_lane', target_x_m=7., target_y_m=0.,
                                center_ground=np.column_stack((x, x*0.)))
    mask = np.ones((240, 320), np.uint8)
    clear = anchor.update(source, None, 1., mask, 2.4)
    assert clear.valid and clear.restart_path_verified
    # Observed camera box on a straight path. Neither of the old adjacent
    # body samples at station index 4 falls inside its 32-pixel span.
    box = (353., 377., 385., 395.)
    anchor.boxes = [box]
    left, right = _sections(anchor, clear.center_ground[:, 0])
    assert anchor._blocked(left, right, CAM, 1.) == 4
    result = anchor.update(source, None, 1.2, mask, 2.4, boxes=[box])
    assert not result.valid and not result.restart_path_verified
    lost = anchor.update(replace(source, valid=False), None, 1.3, mask, 2.4, boxes=[box])
    assert not lost.valid


@pytest.mark.parametrize('side', [-1, 1])
def test_body_edge_touches_but_a_subpixel_gap_into_the_margin_does_not(side):
    anchor = VehicleAnchoredGuidance({}, [CAM], vehicle=VEH)
    left, right = _sections(anchor, 3.)
    (u, v), = _project_body(anchor, CAM, 3., float(side == 1))
    for gap, index in ((0., 0), (1e-6, 1), (.4, 1), (-.001, 0)):
        a, b = sorted((u+side*gap, u+side*8.))
        anchor.boxes = [(a, v-1., b, v+1.)]
        assert anchor._blocked(left, right, CAM, 1.) == index


@pytest.mark.parametrize('yaw', [-.32, .32])
def test_oblique_section_tests_the_segment_not_its_bounding_rectangle(yaw):
    camera = replace(CAM, yaw=yaw, pitch=.10)
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 3.2)
    start, (x, y), end = _project_body(anchor, camera, 3.2, [0., .413, 1.])
    # Only one corner meets the oblique line, at a nonintegral coordinate.
    side = np.sign(end[1]-start[1])
    for gap, expected in ((0., 0), (.01, 1), (-.01, 0)):
        a, b = sorted((y-side*gap, y-side*3.))
        anchor.boxes = [(x, a, x+4., b)]
        assert anchor._blocked(left, right, camera, 1.) == expected


def test_camera_crop_keeps_a_crossing_with_both_endpoints_outside_and_excludes_offscreen_boxes():
    camera = replace(CAM, fx=900.)
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 2.)
    (x0, y), (x1, _) = _project_body(anchor, camera, 2., [0., 1.])
    assert x0 < 0. and x1 > camera.width
    for a, b, expected in ((-2., .01, 0), (639., 648., 0), (-20., -1., 1), (641., 662., 1)):
        anchor.boxes = [(a, y-.01, b, y+.01)]
        assert anchor._blocked(left, right, camera, 1.) == expected


@pytest.mark.parametrize('sign', [-1., 1.])
def test_homography_pole_does_not_connect_disjoint_image_rays(sign):
    # At x=2 the section maps to v=300 and u=320+4.4/(y+.08).
    inv = np.array([[0., 320., 30.], [1., 300., 22.], [0., 1., .08]])
    camera = replace(CAM, H=sign*np.linalg.inv(inv))
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 2.)
    for x, expected in ((320., 1), (330., 0), (310., 0), (590., 0)):
        anchor.boxes = [(x-.125, 299., x+.125, 301.)]
        assert anchor._blocked(left, right, camera, 1.) == expected


def test_distorted_section_follows_the_camera_curve_instead_of_the_end_to_end_chord():
    camera = replace(CAM, dist=np.array([.32, 0., 0., 0., 0.]))
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 2.)
    (_, y0), (x, y) = _project_body(anchor, camera, 2., [0., .411])
    assert abs(y-y0) > 5.
    for row, expected in ((y, 0), (y0, 1)):
        anchor.boxes = [(x-.15, row-.15, x+.15, row+.15)]
        assert anchor._blocked(left, right, camera, 1.) == expected


@pytest.mark.parametrize('camera', [CAM, replace(CAM, yaw=.23, pitch=.17),
                                    replace(CAM, dist=np.array([.32, .02, 0., .002, 0.])),
                                    replace(CAM, H=np.linalg.inv([[320., -268., 0.],
                                                                  [240., 0., 362.], [1., .12, 0.]]))])
def test_every_visible_original_contact_is_preserved_even_on_the_box_boundary(camera):
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 3.)
    inset = .5*(1.-anchor.body/anchor.half)
    weights = np.linspace(inset, 1.-inset, 7)[:, None]
    points = anchor._project(camera, 1., left*(1.-weights)+right*weights)
    for x, y in points:
        assert 0. < x < camera.width and 0. < y < camera.height
        anchor.boxes = [(x, y, x+.001, y+.001)]
        assert anchor._blocked(left, right, camera, 1.) == 0


def test_a_section_crossing_the_camera_plane_keeps_its_visible_portion_only():
    camera = replace(CAM, fx=60., fy=40., yaw=1.)
    anchor = VehicleAnchoredGuidance({}, [camera], vehicle=VEH)
    left, right = _sections(anchor, 1.)
    start, (x, y), end = _project_body(anchor, camera, 1., [0., .443, 1.])
    assert np.isfinite(start).all() and 0. < x < camera.width and not np.isfinite(end).any()
    for u, expected in ((x, 0), (start[0]-10., 1)):
        anchor.boxes = [(u-.01, y-.01, u+.01, y+.01)]
        assert anchor._blocked(left, right, camera, 1.) == expected


def test_multiple_obstacles_choose_nearest_station_independently_of_detector_order_and_scale():
    anchor = VehicleAnchoredGuidance({}, [CAM], vehicle=VEH)
    left, right = _sections(anchor, [2., 3., 4., 5.])
    boxes = []
    for x in (5., 3.):
        (u, v), = _project_body(anchor, CAM, x, .38)
        boxes.append((u-.1, v-.1, u+.1, v+.1))
    for order in (boxes, boxes[::-1]):
        anchor.boxes = order
        for scale in (1., 1.35):
            assert anchor._blocked(left*scale, right*scale, CAM, scale) == 1
    anchor.boxes = []
    assert anchor._blocked(left, right, CAM, 1.) == len(left)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fault', ['none', 'mask', 'body', 'old', 'unverified', 'target', 'partial'])
def test_paint_reacquisition_uses_its_own_geometry_and_current_vetoes(side, fault):
    anchor = VehicleAnchoredGuidance({}, [CAM], vehicle=VEH)
    mask = np.ones((240, 320), np.uint8)
    x = np.arange(2.25, 14.01, .25)
    road = RoadGuidanceOutput(valid=True, source='visible_road_guidance', target_x_m=10.,
                              target_y_m=side*1.2, center_ground=np.column_stack((x, x*0.+side*1.2)))
    prior = anchor.update(road, None, 1., mask, .2)
    assert prior.valid and prior.center_ground[-1, 0] > 10.
    x = x[x <= 7.]
    paint = replace(road, source='painted_lane', target_x_m=7., target_y_m=.8 if fault == 'target' else 0.,
                    observation_age_s=.1 if fault == 'old' else 0., partially_visible=fault == 'partial',
                    pavement_unverified=fault == 'unverified', center_ground=np.column_stack((x, x*0.)))
    if fault == 'mask':
        mask[180, 160] = 0
    boxes = [(303., 377., 336., 395.)] if fault == 'body' else []
    result = anchor.update(paint, None, 1.16, mask, .2, boxes=boxes)
    assert bool(result.valid and result.restart_path_verified) == (fault == 'none')
    if fault == 'none':
        assert np.allclose(result.center_ground[:, 1], 0.)
        assert result.center_ground[-1, 0] <= 7.
        assert not result.temporally_smoothed
        next_paint = anchor.update(paint, None, 1.32, mask, .2)
        assert next_paint.temporally_smoothed and next_paint.restart_path_verified
