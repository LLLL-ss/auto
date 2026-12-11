"""Bend recovery must use current road and retain the complete vehicle width."""
from dataclasses import replace

import numpy as np
import pytest

import ruralav.perception.preview_verge as verge
from ruralav.config import load_config
from ruralav.planning.guidance_selection import GuidanceRangeFilter, RoadGuidanceSelector
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.types import RoadGeometry, VisualMotion
from test_preview_verge import curved_pavement
from test_road_guidance import assert_supported_polygon, scene, warm
from test_guidance_range_filter import subset


@pytest.mark.parametrize("sign", [-1., 1.])
def test_observed_local_bend_survives_rejected_global_fit(monkeypatch, sign):
    camera, paved = curved_pavement(sign)
    monkeypatch.setattr(verge, "_candidates", lambda *args, **kwargs: [])
    result = verge.preview_road(RoadGeometry(width=4.),
        VisualMotion(valid=True, yaw_rate_deg_s=-sign*10.), paved, paved, camera, load_config())
    assert result.usable and result.conf_parts["local_contour"] == 1.
    assert result.conf_parts["inferred_fraction"] == 1.
    assert np.median(np.gradient(result.ref_ground, axis=0)[:, 1])*sign > 0.
    assert verge.pixel_support(result.ref_ground, paved, camera)[0].all()


def test_local_fit_cannot_use_an_obstacle_box_as_a_road_edge(monkeypatch):
    camera, paved = curved_pavement(1.)
    road = RoadGeometry(width=4.)
    monkeypatch.setattr(verge, "_candidates", lambda *args, **kwargs: [])
    result = verge.preview_road(road, VisualMotion(), paved, paved, camera, load_config(),
                               excluded_boxes=[(0, 0, camera.width, camera.height)])
    assert result is road


def guidance_pair():
    cfg, camera, road = scene(0.)
    near = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    far = subset(near, 15., 25.)
    length = float(np.linalg.norm(np.diff(far.center_ground, axis=0), axis=1).sum())
    return cfg, camera, road, replace(near, confidence=.45), replace(far, confidence=.95, distance_m=length)


def test_confirmed_near_extension_is_preferred_to_detached_high_confidence_fit():
    _, _, _, near, far = guidance_pair()
    selector = RoadGuidanceSelector()
    selector.update(far, replace(near, valid=False), 0.)
    assert selector.update(far, near, 1./16.) is near
    assert selector.branch == "preview"


def test_disagreeing_or_occlusion_transported_near_band_cannot_replace_fresh_road():
    _, _, _, near, far = guidance_pair()
    different = replace(near, center_ground=near.center_ground+[0., 2.])
    for candidate in (different, replace(near, source="wiper_road_guidance")):
        assert RoadGuidanceSelector().update(far, candidate, 0.) is far


def test_recovered_extent_converges_despite_discrete_path_samples():
    cfg, camera, road, whole, far = guidance_pair()
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    ranges = GuidanceRangeFilter(cfg, camera.height)
    ranges.update(far, 0.)
    short = subset(whole, 15., 20.)
    ranges.update(short, 1./16.)
    for index in range(2, 42):
        out = ranges.update(whole, index/16.)
        assert out.valid
        assert out.center_ground[0, 0] >= whole.center_ground[0, 0]
        assert out.center_ground[-1, 0] <= whole.center_ground[-1, 0]
        n = len(out.center_ground)
        assert np.linalg.norm(out.polygon_ground[:n]-out.polygon_ground[n:][::-1], axis=1) == pytest.approx(2.3)
    assert out.center_ground[0, 0] == pytest.approx(whole.center_ground[0, 0])
    assert out.center_ground[-1, 0] == pytest.approx(whole.center_ground[-1, 0])
    assert_supported_polygon(out, road.support_mask)


@pytest.mark.parametrize("gap_start,valid", [(15., True), (6., False)])
def test_interior_gap_keeps_only_sufficient_near_prefix(gap_start, valid):
    cfg, camera, road = scene(0.)
    rows, columns = np.indices(road.support_mask.shape)
    x, _ = camera.image_to_ground(columns, rows)
    x = x.reshape(road.support_mask.shape)
    road.support_mask[(x >= gap_start) & (x <= gap_start+1.)] = 0
    tracker = VisibleRoadGuidance(cfg, camera, stabilize_extent=False)
    points = np.c_[np.linspace(5., 25., 101), np.zeros(101)]
    checked = tracker._supported_prefix(points, 1.15, camera, 1., road.support_mask)
    assert (checked is not None) == valid
    if checked is not None:
        current, (_, pixels) = checked
        assert current[-1, 0] <= gap_start
        assert_supported_polygon(replace(warm(VisibleRoadGuidance(cfg, camera), road), polygon_px=pixels), road.support_mask)
