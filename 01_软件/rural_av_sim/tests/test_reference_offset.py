import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.reference_offset import (
    reference_fraction_from_edge,
    reference_fraction_from_left,
)
from test_centerline import camera


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("mode,ratio", [("center", .25), ("keep_right", 0.),
                                        ("keep_right", .10), ("keep_right", .25),
                                        ("keep_right", .40)])
def test_paired_and_single_verge_placement_agree_for_both_bend_directions(sign, mode, ratio):
    cfg = load_config(overrides={"reference_path": {"mode": mode, "offset_ratio": ratio}})
    angle = np.linspace(.15, 1.2, 32)
    centre = np.c_[12. * np.sin(angle), sign * 12. * (1. - np.cos(angle))]
    tangent = np.c_[np.cos(angle), sign * np.sin(angle)]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    width = 4.
    left, right = centre + .5 * width * normal, centre - .5 * width * normal
    fraction = reference_fraction_from_left(cfg)
    paired = (1. - fraction) * left + fraction * right
    expected = centre - (ratio if mode == "keep_right" else 0.) * width * normal
    assert np.allclose(paired, expected)
    for edge_is_left, edge, inward in [(True, left, -normal), (False, right, normal)]:
        inferred = edge + reference_fraction_from_edge(cfg, edge_is_left=edge_is_left) * width * inward
        assert np.allclose(inferred, paired)


@pytest.mark.parametrize("mode,ratio", [("center", .4), ("keep_right", .1), ("keep_right", .25)])
def test_fraction_matches_existing_polynomial_centreline_offset(mode, ratio):
    cfg = load_config(overrides={"reference_path": {"mode": mode, "offset_ratio": ratio}})
    tracker = CenterlineTracker(cfg, camera())
    tracker.c = np.array([1., .01, 0., 0.])
    tracker.width = 4.
    tracker.x_near, tracker.x_far = 2., 10.
    road = tracker._geometry("ok", "", .9, {}, None, tracker.c)
    shift = reference_fraction_from_left(cfg) - .5
    assert np.allclose(road.ref_ground[:, 1], road.center_ground[:, 1] - shift * road.width)


def test_centre_mode_does_not_depend_on_an_unused_offset():
    cfg = {"reference_path": {"mode": "center", "offset_ratio": float("nan")}}
    assert reference_fraction_from_left(cfg) == .5
    assert reference_fraction_from_edge(cfg, edge_is_left=True) == .5
    assert reference_fraction_from_edge(cfg, edge_is_left=False) == .5


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), None, "bad"])
def test_invalid_keep_right_offset_is_rejected(ratio):
    with pytest.raises(ConfigError):
        reference_fraction_from_left({"reference_path": {"mode": "keep_right", "offset_ratio": ratio}})
