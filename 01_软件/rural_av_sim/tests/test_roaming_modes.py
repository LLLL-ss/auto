"""Replay the same camera observations through the real planner in each source mode."""
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav import config, live, pipeline
from ruralav.carla_session import CAMERA_URL
from ruralav.types import Obstacle, TrafficSignal
from test_local_cruise import road_image
from test_shared_camera_modes import CARLA, _live_profile
from test_side_opening import OPENING


PROFILES = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
            CARLA / "client_vision.yaml", CARLA / "client_carla.yaml")
PERSON = (4, "person", .96, (301., 198., 339., 364.))


def _side_road():
    # Shift the recorded low camera's horizon from 0.4 to 0.5 for this calibration.
    mask = cv2.resize(np.roll(OPENING, 48, axis=0), (320, 240), interpolation=cv2.INTER_NEAREST)
    mask[:24] = 0
    return mask.astype(np.float32)


def _fork():
    # Two 4.4 m wide roads share their near pavement and separate at about 8 m.
    v, u = np.indices((240, 320), dtype=float)
    x = 1.35 * 268.511 / np.maximum(2 * v - 240., 1.)
    y = (320. - 2 * u) * x / 268.511
    return ((x <= 18.) & (np.abs(np.abs(y) - .035 * x**2) <= 2.2)).astype(np.float32)


@pytest.fixture
def replay(monkeypatch):
    scene = SimpleNamespace()
    monkeypatch.setattr(pipeline, "resolve_device", lambda cfg: "cpu")
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_turn_specialist", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_refiner", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *args: SimpleNamespace(
        work_size=(320, 240), predict=lambda img: scene.mask.copy()))
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *args: SimpleNamespace(
        detect=lambda *args, **kwargs: [Obstacle(*spec) for spec in scene.boxes]))
    reference = _live_profile(CARLA / "client_vision.yaml")

    def run(path, mask, exposures, *, speed_kmh, seed=None):
        cfg = config.load_config(path)
        if path is None:
            cfg["prediction"]["speed_source"] = "constant"
            cfg["camera"]["auto_horizon"] = False
        else:
            cfg = live.live_config(cfg, {"speed_kmh": speed_kmh, "pipelined": False})
        for key in ("calibration", "road"):
            cfg[key] = deepcopy(reference[key])
        cfg["obstacles"]["hazards"]["enabled"] = False
        cfg["parallel_motion"] = False
        scene.mask = mask
        pipe = pipeline.Pipeline(cfg, live.session_name(cfg["live"], CAMERA_URL), 640, 480)
        try:
            if seed is not None:
                pipe.roaming.rng.seed(seed)
            pipe.lights.update = lambda *args: TrafficSignal(
                state=scene.color, raw_state=scene.color,
                light_distance_m=15. if scene.color != "none" else np.nan)
            trace = []
            for i, (image, boxes, color) in enumerate(exposures):
                scene.boxes, scene.color = boxes, color
                if path is None:
                    pipe.speed.const = speed_kmh / 3.6
                elif config.carla_live_vehicle(cfg["vehicle"]):
                    pipe.speed.set_carla_speed(speed_kmh, i)
                else:
                    pipe.speed.set_live_kmh(speed_kmh)
                result = pipe.process(i, i * .228, image)
                trace.append(result)
            return trace
        finally:
            pipe.close()

    return run


def _decisions(trace):
    for r in trace:
        g, turn = r.road_guidance, r.steering_wheel_turn
        values = tuple(round(x, 5) if np.isfinite(x) else None
                       for x in (g.target_x_m, g.target_y_m, turn.filter_target_deg))
        yield r.advisory.state, r.advisory.blocker_index, g.valid, g.source, turn.valid, turn.status, values


@pytest.mark.parametrize("paint", [225, 150])
def test_confirmed_straight_lane_recovers_a_wait_while_the_side_road_remains_visible(replay, paint):
    # Bright synthetic white lines can also trigger crosswalk caution. Include a
    # second exposure that still has strong paint but no independent speed cap.
    blank, straight = road_image(sides=()), np.minimum(road_image(), paint)
    exposures = [(blank, (), "none")] * 4 + [(straight, (), "none")] * 14
    reference = None
    for path in PROFILES:
        trace = replay(path, _side_road(), exposures, speed_kmh=0.)
        assert trace[3].steering_wheel_turn.status == "side_opening"
        assert all(r.advisory.state == "WAIT" for r in trace[3:7])
        lane = trace[-1].lane_estimate
        assert lane.valid and lane.extent_m >= 10.
        if paint == 150:
            assert not trace[-1].advisory.crosswalk
        for r in trace[-2:]:
            g, turn = r.road_guidance, r.steering_wheel_turn
            assert r.advisory.state == "SLOW", (path, r.advisory.reason, g.reason)
            assert g.valid and g.vehicle_anchored and g.observation_age_s == 0.
            assert not g.pavement_unverified and abs(g.target_y_m) < .2
            assert turn.valid and turn.source == "steering_wheel_corridor"
        decisions = list(_decisions(trace))
        if reference is None:
            reference = decisions
        assert decisions == reference, path


@pytest.mark.parametrize("color,boxes", [("red", ()), ("yellow", ()), ("none", (PERSON,))])
def test_a_visible_lane_never_overrides_stop_lights_or_a_pedestrian(replay, color, boxes):
    exposures = [(road_image(sides=()), (), "none")] * 4 + [(road_image(), boxes, color)] * 14
    for path in PROFILES:
        trace = replay(path, _side_road(), exposures, speed_kmh=0.)
        assert trace[3].steering_wheel_turn.status == "side_opening"
        assert all(r.advisory.state in ("WAIT", "STOP") for r in trace[4:]), path
        if boxes:
            assert trace[-1].advisory.state == "STOP" and trace[-1].advisory.blocker_index == 0
        else:
            assert trace[-1].advisory.state == "WAIT" and trace[-1].signal.state == color


def test_both_fork_exits_are_reachable_with_the_same_seeded_choices_in_all_modes(replay):
    exposures = [(road_image(sides=()), (), "none")] * 10
    directions = set()
    for seed in (0, 1):
        reference = None
        for path in PROFILES:
            trace = replay(path, _fork(), exposures, speed_kmh=7.2, seed=seed)
            decisions = list(_decisions(trace))
            assert trace[-1].road_guidance.source == "visual_fork", (path, seed, decisions[-3:])
            direction = np.sign(trace[-1].road_guidance.target_y_m)
            for r in trace[-3:]:
                g, turn = r.road_guidance, r.steering_wheel_turn
                assert g.valid and g.source == "visual_fork" and g.target_y_m * direction > 0.
                assert g.vehicle_anchored and not g.pavement_unverified and g.observation_age_s == 0.
                assert turn.valid and turn.source == "steering_wheel_corridor"
                assert turn.filter_target_deg * direction > 0.
                assert r.advisory.state in ("SLOW", "CRUISE")
            if reference is None:
                reference = decisions
            assert decisions == reference, (path, seed)
            directions.add(direction)
    assert directions == {-1, 1}
