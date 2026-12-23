"""Frame-local geometry invariants for the CARLA map route overlay."""
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest

from ruralav.types import FrameResult, RoadGeometry, RoadGuidanceOutput, SteeringOutput


def packet(points, fov=100., width=2.):
    return memoryview(struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, fov, width)
                      + np.asarray(points, dtype='>f4').tobytes())


def shown(points):
    from ruralav.carla_path import apply_path, decode_path
    frame = NS(carla_path=decode_path(packet(points), 640, 480))
    visual = FrameResult(1, .02, RoadGeometry(), SteeringOutput(), road_guidance=RoadGuidanceOutput())
    display = apply_path(frame, visual)
    assert display is not visual and display.road is not visual.road
    assert display.advisory is visual.advisory and display.steer is visual.steer
    assert visual.road.display_center_px is None and not visual.road_guidance.valid
    assert display.displayed_corridor_source == 'carla_route'
    return display.road_guidance, display.road.display_center_px


@pytest.mark.parametrize('sign', (-1., 1.))
@pytest.mark.parametrize('radius', (7., 13., 27.))
def test_route_turn_has_fixed_width_continuous_edges_and_no_jump_when_first_waypoint_is_popped(sign, radius):
    arc = np.arange(2., min(47., radius * 2.3), 1.) / radius
    points = np.column_stack((radius * np.sin(arc), sign * radius * (1.-np.cos(arc)),
                              np.full(len(arc), -1.5)))
    baseline = None
    for skip in range(4):
        g, px = shown(points[skip:])
        n = len(px)
        assert g.valid and n > 20 and g.polygon_px.shape == (2*n, 2)
        assert px[0, 1] >= 479. and abs(px[0, 0]-320.) <= 2.
        # The packet uses the CARLA camera's right-positive Y axis. Both the
        # image's u coordinate and this input increase on a right turn.
        assert np.min(px[:, 1]) >= 240. and sign*(px[-1, 0]-320.) > 70.
        assert sign*g.center_ground[-1, 1] < 0.  # Ground output uses left-positive Y.
        assert np.isfinite(g.polygon_px).all()
        np.testing.assert_allclose(np.linalg.norm(g.polygon_ground[:n] - g.polygon_ground[:n-1:-1], axis=1), 2.)
        for path in (px, g.polygon_px[:n], g.polygon_px[:n-1:-1]):
            steps = np.diff(path, axis=0)
            headings = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
            assert np.max(np.abs(np.diff(headings))) < .20
        if baseline is not None:
            common = min(len(baseline), n)
            assert np.max(np.linalg.norm(baseline[:common] - px[:common], axis=1)) < 2.
        baseline = px


def test_alternating_lane_sample_noise_is_suppressed_and_straight_center_is_anchored():
    x = np.arange(2., 41.)
    points = np.column_stack((x, np.where(x % 2 == 0, .06, -.06), np.full_like(x, -1.4)))
    g, px = shown(points)
    assert np.max(np.abs(px[:, 0]-320.)) < 1.5
    assert np.all(np.diff(px[:, 1]) < 0.) and g.distance_m > 25.
    assert g.polygon_px[0, 0] < 160. and g.polygon_px[-1, 0] > 480.


def test_unrelated_invalid_or_disconnected_waypoints_preserve_the_visual_result():
    from ruralav.carla_path import apply_path, decode_path
    visual = FrameResult(1, .02, RoadGeometry(), SteeringOutput(), road_guidance=RoadGuidanceOutput(valid=True))
    assert apply_path(NS(), visual) is visual
    xyz = [[i, 0., -1.4] for i in range(2, 23)]
    valid = packet(xyz)
    assert decode_path(valid, 320, 240) is None
    for comment in (memoryview(b'CARLA-LAMP-1'), valid[:-1], valid[:24], packet(xyz, fov=0.),
                    packet(xyz, width=-1.), packet(np.full((10, 3), np.nan)),
                    packet([[-i, 0., -1.5] for i in range(2, 20)]), packet(xyz[:2] + xyz[12:]),
                    packet([[3., 0., -1.5]] * 8), packet([[i, 0., 3.] for i in range(2, 20)])):
        assert decode_path(comment, 640, 480) is None
        assert apply_path(NS(carla_path=None), visual) is visual


@pytest.mark.parametrize('grade', (-.023, .023))
def test_camera_pitch_does_not_make_the_route_breathe_when_near_samples_are_consumed(grade):
    # A pitched sensor sees different ground heights at successive map points.
    # The lateral edge of a 2 m wide straight corridor projects at +/- f/x.
    x = np.arange(1.38, 42., 1.)
    points = np.column_stack((x, np.zeros_like(x), -1.35 + grade*x))
    rows = np.arange(280., 461., 5.)
    focal = 320. / np.tan(np.radians(50.))
    half_span = (rows - 240. + focal*grade)/1.35
    for skipped in (0, 1, 3, 4):
        guidance, center = shown(points[skipped:])
        n = len(center)
        for sign, edge in ((-1., guidance.polygon_px[:n]), (1., guidance.polygon_px[n:][::-1])):
            xs = np.interp(rows, edge[::-1, 1], edge[::-1, 0])
            np.testing.assert_allclose(xs, 320. + sign * half_span, atol=.12)


def test_delayed_image_with_aligned_straight_plan_keeps_its_projection():
    # The first unconsumed waypoint in replay 232733, frame 2734, was 8.4 m away.
    x = np.arange(8.4, 42., 1.)
    points = np.column_stack((x, -.01 - .0046*x, -1.357 - .0079*x))
    guidance, center = shown(points)
    assert guidance.distance_m > 30.
    assert np.max(abs(center[:, 0]-320.)) < 2.
    from ruralav.carla_path import decode_path
    # A distant parallel lane or a plan starting beyond the junction is ambiguous.
    assert decode_path(packet(points + [0., 3., 0.]), 640, 480) is None
    assert decode_path(packet(points[5:]), 640, 480) is None


def test_truncate_at_vertical_discontinuity_before_projecting_the_next_level():
    points = [[i, 0., -1.35 if i < 12 else -4.35] for i in range(1, 25)]
    guidance, center = shown(points)
    assert np.all(np.diff(center[:, 1]) < 0.)
    assert 6. < guidance.distance_m < 11.


def test_pitched_road_projection_is_invariant_to_consuming_more_leading_waypoints():
    x = np.arange(2., 42.)
    points = np.column_stack((x, np.full_like(x, .03), -1.35 - .018*x))
    reference = None
    for consumed in (0, 1, 2, 3, 4):
        _, center = shown(points[consumed:])
        rows = np.linspace(455., 305., 12)
        sampled = np.interp(rows, center[::-1, 1], center[::-1, 0])
        if reference is not None:
            assert np.max(np.abs(reference-sampled)) < 1.5
        reference = sampled


def test_route_with_one_forward_waypoint_is_rejected_without_index_error():
    points = [(-.5, 0., -1.35), (.25, 0., -1.35), (1.25, 0., -1.35)]
    from ruralav.carla_path import decode_path
    assert decode_path(packet(points), 640, 480) is None
