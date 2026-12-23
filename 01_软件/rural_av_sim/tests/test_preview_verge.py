import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.preview_verge import preview_road
from ruralav.perception.visible_verge import pixel_support
from ruralav.types import RoadGeometry, VisualMotion


def curved_pavement(sign):
    cam = CameraModel(1280, 720, 1000., 1000., 640., 360., math.atan(.1), 0.)
    u, v = np.meshgrid(np.arange(640) * 2, np.arange(360) * 2)
    x, y = cam.image_to_ground(u, v)
    radius = 18.
    distance = np.hypot(x, y - sign * radius)
    paved = ((distance >= radius - 2) & (distance <= radius + 2)
             & (x >= 2) & (x <= 17.)).reshape(360, 640).astype(float)
    return cam, paved


@pytest.mark.parametrize('sign', [-1, 1])
def test_visible_bend_direction_comes_from_pavement_not_opposite_vehicle_motion(sign):
    cam, paved = curved_pavement(sign)
    road = RoadGeometry(width=4.)
    motion = VisualMotion(valid=True, yaw_rate_deg_s=-sign * 10., confidence=.9)
    result = preview_road(road, motion, paved, paved, cam, load_config())
    assert result is not road
    assert result.usable and result.path_model == 'polyline'
    assert result.confidence <= .5
    assert result.conf_parts['preview_only'] == 1
    assert result.conf_parts['inferred_fraction'] == 1
    tangent = np.gradient(result.ref_ground, axis=0)
    heading = np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0]))
    assert np.median(heading) * sign > 10.
    supported, _ = pixel_support(result.ref_ground, paved, cam)
    assert supported.all()
    assert motion.yaw_rate_deg_s == -sign * 10.
    assert road.ref_ground is None


@pytest.mark.parametrize('value', [0., 1.])
def test_absent_or_unbounded_pavement_has_no_observed_verge(value):
    cam, paved = curved_pavement(1)
    paved[:] = value
    road = RoadGeometry(width=4.)
    assert preview_road(road, VisualMotion(), paved, paved, cam, load_config()) is road


def test_mismatched_evidence_preserves_original_road():
    cam, paved = curved_pavement(1)
    road = RoadGeometry(width=4.)
    assert preview_road(road, VisualMotion(), paved, paved[:-1], cam, load_config()) is road


def test_obstacle_occlusion_cannot_supply_a_verge():
    cam, paved = curved_pavement(1)
    road = RoadGeometry(width=4.)
    assert preview_road(road, VisualMotion(), paved, paved, cam, load_config(),
                        excluded_boxes=[(0, 0, cam.width, cam.height)]) is road


@pytest.mark.parametrize('source', ['paired_visible', 'visible_verge'])
def test_existing_parametric_observed_path_has_priority(source):
    cam, paved = curved_pavement(1)
    road = RoadGeometry(status='low', width=4., path_model='polyline',
                        ref_ground=np.array([[3., 0.], [5., .2], [7., .5]]),
                        conf_parts={source: 1.})
    assert preview_road(road, VisualMotion(), paved, paved, cam, load_config()) is road


def test_ordinary_bilateral_road_skips_single_verge_fallback_search(monkeypatch):
    """A fully observed, nearby straight road already supplies the steering path."""
    cam, pavement = curved_pavement(1.)
    xs = np.linspace(3., 28., 100)
    reference = np.column_stack((xs, np.zeros_like(xs)))
    road = RoadGeometry(status="ok", confidence=.9, unit="m", width=4., coef=np.array([0., 0., 0.]),
                        ref_ground=reference, support_mask=np.ones_like(pavement, dtype=np.uint8),
                        conf_parts={"bilateral": .55, "inferred_fraction": 0.})

    def unexpected_search(*args, **kwargs):
        raise AssertionError("single-verge fallback should not run on a clear straight road")

    monkeypatch.setattr("ruralav.perception.preview_verge._candidates", unexpected_search)
    assert preview_road(road, VisualMotion(), pavement, pavement, cam, load_config()) is road


@pytest.mark.parametrize(("heading_deg", "search_expected"), [(14.5, False), (15.5, True)])
def test_bilateral_path_fast_path_has_an_observable_heading_boundary(monkeypatch, heading_deg,
                                                                      search_expected):
    cam, pavement = curved_pavement(1.)
    xs = np.linspace(3., 28., 100)
    reference = np.column_stack((xs, np.tan(np.radians(heading_deg))*xs))
    road = RoadGeometry(status="ok", confidence=.9, unit="m", width=4., coef=np.zeros(3),
                        ref_ground=reference,
                        support_mask=np.ones_like(pavement, dtype=np.uint8),
                        conf_parts={"bilateral": .55, "inferred_fraction": 0.})
    searched = []

    def scan_contour(*args, **kwargs):
        searched.append(True)
        return []

    monkeypatch.setattr("ruralav.perception.preview_verge._candidates", scan_contour)
    monkeypatch.setattr("ruralav.perception.preview_verge._local_candidates", scan_contour)
    result = preview_road(road, VisualMotion(), pavement, pavement, cam, load_config())
    assert result is road
    assert bool(searched) is search_expected
