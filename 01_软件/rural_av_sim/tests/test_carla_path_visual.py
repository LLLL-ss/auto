"""Frame-local regression cases for CARLA's projected navigation path."""
import struct

import numpy as np
import pytest

from ruralav.carla_path import decode_path


def _decode(xyz):
    header = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 1.836713)
    path = decode_path(header + np.asarray(xyz, dtype='>f4').tobytes(), 640, 480)
    assert path is not None
    return path


def _project(xyz):
    path = _decode(xyz)
    n = len(path.center_px)
    band = path.guidance.polygon_px
    return path.center_px, band[:n], band[n:][::-1]


def _bend(start, radius, spacing, count, height):
    angle = np.arange(count)*spacing/abs(radius)
    x = start + abs(radius)*np.sin(angle)
    y = radius*(1. - np.cos(angle))
    return np.column_stack((x, y, -height + .002*x))


@pytest.mark.parametrize('start,radius,spacing,height,travel', [
    (2.033, -12.88, 1.183, 1.563, .110),  # Town02_Opt 5989 -> 5993
    (1.842, 8.52, .845, 1.343, .139),     # Town07 6243 -> 6253
])
def test_popping_straight_to_bend_seam_keeps_midline_and_both_edges_stable(
        start, radius, spacing, height, travel):
    # A straight approach leads into a circular turn. The vehicle is still
    # upstream of the bend when the planner consumes the duplicated seam.
    points = _bend(start, radius, spacing, 17, height)
    before = _project(np.vstack((points[0], points)))
    after = _project(points[1:] - [travel, 0., 0.])
    for a, b in zip(before, after):
        assert np.max(np.linalg.norm(a[:60] - b[:60], axis=1)) < 5.


def _max_turn_deg(line):
    delta = np.diff(line, axis=0)
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    return np.degrees(np.max(np.abs(np.diff(heading))))


@pytest.mark.parametrize('sign', [-1., 1.])
def test_turn_exit_rounds_the_join_without_moving_the_hood_or_the_distant_straight(sign):
    # Town07 7354, the camera is still turning onto a sloping straight.
    s = np.arange(42.)
    points = np.column_stack((2.463 + .6744*s, sign*(1.4315 + .7374*s), -1.39 - .0375*s))
    center, left, right = _project(np.vstack(([2.106, sign*1.057, -1.3706], points)))
    assert abs(center[0, 0] - 320.) < .01
    assert min(center[0, 1], left[0, 1], right[0, 1]) > 479.
    assert max(map(_max_turn_deg, (center, left, right))) < 7.
    focal = 320. / np.tan(np.radians(50.))
    # Every distant point still lies on the projected 3D map segment.
    x, y, z = points[[10, 30]].T
    u, v = 320. + focal*y/x, 240. - focal*z/x
    np.testing.assert_allclose(center[110:, 0], u[0] + (center[110:, 1] - v[0]) *
                               (u[1] - u[0])/(v[1] - v[0]), atol=.03)


def test_distant_curve_entry_has_no_sharp_inner_edge_at_map_sample_boundaries():
    # Town02_Opt 9256, a sparse bend enters view just below the horizon.
    x = np.arange(3.399, 28., 1.)
    straight = np.column_stack((x, -.003*x + .020, -1.562 + .00266*x))
    turn = [(28.079, -.065, -1.487), (29.079, -.068, -1.485), (30.079, -.071, -1.482),
            (31.079, -.074, -1.479), (32.409, -.169, -1.476), (33.793, -.570, -1.472),
            (35.056, -1.266, -1.469), (36.134, -2.223, -1.466), (36.945, -3.333, -1.464),
            (37.525, -4.446, -1.462)]
    center, left, right = _project(np.vstack((straight, turn)))
    assert max(map(_max_turn_deg, (center, left, right))) < 8.
    assert center[-1, 0] < 313.


@pytest.mark.parametrize('radius', [6., 12., 20.])
def test_smoothing_keeps_the_map_radius_and_reprojects_the_elevated_3d_curve(radius):
    arc = np.arange(2., min(46., 2.5*radius))/radius
    points = np.column_stack((radius*np.sin(arc), radius*(1.-np.cos(arc)), -1.4+.12*np.sin(arc)))
    path = _decode(points)
    # Once past the hood transition, the map center remains within 8 cm.
    x, y = path.guidance.center_ground[65:].T
    assert len(x) > 15
    np.testing.assert_allclose(np.hypot(x, y+radius), radius, atol=.08)
    focal = 320. / np.tan(np.radians(50.))
    np.testing.assert_allclose(path.center_px[65:, 1], 240. + focal*(1.4-.12*x/radius)/x, atol=.01)
