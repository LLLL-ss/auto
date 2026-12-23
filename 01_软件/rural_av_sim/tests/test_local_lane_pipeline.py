"""Pipeline contract for the no-navigation, camera-derived display centerline."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav import pipeline as pipeline_module
from ruralav.perception.local_lane import LaneCamera
from ruralav.planning import local_cruise
from ruralav.types import Advisory, RoadGuidanceOutput
from ruralav.viz.render import C_CENTER, DEFAULT_LAYERS, Renderer
from ruralav.config import load_config


def road_image(curvature=0.):
    image = np.full((480, 640, 3), 45, dtype=np.uint8)
    for row in range(258, 430):
        forward = 1.35 * 268.511 / (row - 240.)
        for side in (-1., 1.):
            center = 320. + 268.511 * (1.75 * side + curvature * forward**2) / forward
            radius = max(1, round(268.511 * .06 / forward))
            cv2.line(image, (round(center) - radius, row), (round(center) + radius, row), (225, 225, 225))
    return image


class _Speed:
    def observed_at(self, _timestamp):
        return 0., "carla_telemetry"


class _Ranger:
    offset = 0.

    def update(self, _obstacles, _timestamp):
        pass


class _Advice:
    moving = .2

    def update(self, *_args, **_kwargs):
        return Advisory()


def pipeline_for(lane_camera=None):
    pipe = pipeline_module.Pipeline.__new__(pipeline_module.Pipeline)
    pipe.local_camera = lane_camera or LaneCamera()
    pipe.speed = _Speed()
    pipe.cfg = {"segmentation": {"prob_threshold": .5}}
    pipe.W, pipe.H = 640, 480
    pipe.horizon_v = 240.
    pipe.zone_mid, pipe.zone_near = .4, .7
    pipe.cam = SimpleNamespace(calibrated=False)
    pipe.ranger = _Ranger()
    pipe.fsm = _Advice()
    pipe.vehicle_cls = set()
    pipe.last_t = None
    return pipe


def analyze(pipe, image):
    return pipe._lane_frame(7, .4, image, np.zeros((120, 160), np.float32), [], None,
                            SimpleNamespace(active=False), None, {"detect": 0., "segment": 0.})


def test_pipeline_projects_this_frames_lane_center_for_display_and_respects_layer_toggle():
    image = road_image(.017)
    result = analyze(pipeline_for(), image)
    assert result.lane_estimate.valid and result.road_guidance.valid
    ground = result.road_guidance.center_ground
    assert result.road_guidance.source == "carla_local_lane"
    assert result.road_guidance.target_y_m == pytest.approx(-result.lane_estimate.center(7.))

    expected = np.column_stack((320. - 268.511 * ground[:, 1] / ground[:, 0],
                                240. + 268.511 * 1.35 / ground[:, 0]))
    visible = (np.isfinite(ground).all(axis=1) & np.isfinite(expected).all(axis=1)
               & (ground[:, 0] > 0.) & (expected[:, 0] >= 0.) & (expected[:, 0] < 640.)
               & (expected[:, 1] >= 0.) & (expected[:, 1] < 480.))
    assert visible.sum() >= 2
    np.testing.assert_allclose(result.road.center_px, expected[visible], atol=1e-9)
    np.testing.assert_array_equal(result.road_guidance.center_ground, ground)

    layers = dict.fromkeys(DEFAULT_LAYERS, False)
    renderer = Renderer(load_config())
    hidden = renderer.draw(image, result, layers)
    shown = renderer.draw(image, result, dict(layers, centerline=True))
    assert not np.any(np.all(hidden == C_CENTER, axis=2))
    assert np.count_nonzero(np.all(shown == C_CENTER, axis=2)) > 20
    assert result.steer.direction == "unknown"
    assert result.steer.command_status == "unavailable"


def test_invalid_lane_and_short_or_nonfinite_guidance_have_no_display_centerline(monkeypatch):
    invalid = analyze(pipeline_for(), np.full((480, 640, 3), 45, np.uint8))
    assert not invalid.lane_estimate.valid and invalid.road_guidance is None
    assert invalid.road.center_px is None

    short = RoadGuidanceOutput(
        valid=True, source="carla_local_lane",
        center_ground=np.asarray([[7., .1], [np.nan, 0.], [0., .2]], dtype=float))
    monkeypatch.setattr(local_cruise, "guidance_for", lambda *_args: short)
    malformed = analyze(pipeline_for(), road_image())
    assert malformed.lane_estimate.valid and malformed.road_guidance is short
    assert malformed.road.center_px is None

