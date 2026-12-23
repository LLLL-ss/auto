"""The real camera and all CARLA camera profiles share visual decisions."""
from pathlib import Path

from ruralav import config, live
from ruralav.config import camera_vision_active
from ruralav.carla_session import CAMERA_URL
from ruralav.planning.advisory import AdvisoryFSM
from yaml import safe_load

CARLA = Path(__file__).resolve().parents[3] / "CARLA"
CORE = ("camera", "wiper", "road", "segmentation", "obstacles", "motion_tracking",
        "prediction", "advisory", "reference_path", "road_guidance", "steering_wheel")


def _live_profile(path):
    options = config.load_config(path)
    options = live.live_config(options, {"speed_kmh": 12., "pipelined": False})
    return config.apply_camera_profile(options, live.session_name(options["live"], CAMERA_URL))[0]


def test_no_navigation_carla_modes_use_the_same_visual_pipeline_and_drive_rules():
    lane = _live_profile(CARLA / "client_lane.yaml")
    vision = _live_profile(CARLA / "client_vision.yaml")
    assert all(lane[key] == vision[key] for key in CORE)
    assert not config.carla_lane_detector(lane)
    assert not config.carla_lane_detector(vision)
    assert lane["vehicle"]["carla_local_lane"] and vision["vehicle"]["carla_local_lane"]
    assert lane["vehicle"]["advisory_map"] == vision["vehicle"]["advisory_map"]
    assert AdvisoryFSM(lane).emergency_enabled and AdvisoryFSM(vision).emergency_enabled
    assert lane["vehicle"].get("carla_live_vision", False)
    assert vision["vehicle"].get("carla_live_vision", False)
    assert not config.carla_special_perception(lane["vehicle"])
    assert not config.carla_special_perception(vision["vehicle"])
    assert lane["vehicle"]["transport"] == vision["vehicle"]["transport"]
    assert lane["vehicle"]["timing"]["steer_timeout_s"] == vision["vehicle"]["timing"]["steer_timeout_s"] == 1.0
    assert lane["vehicle"]["throttle"] == vision["vehicle"]["throttle"]


def test_route_carla_mode_keeps_navigation_while_sharing_live_camera_safety_core():
    lane = _live_profile(CARLA / "client_lane.yaml")
    vision = _live_profile(CARLA / "client_vision.yaml")
    route = _live_profile(CARLA / "client_carla.yaml")
    live_cam = _live_profile(config.LIVE_VEHICLE_CONFIG)
    assert all(camera_vision_active(mode) for mode in (lane, vision, route, live_cam))
    assert all(not mode["frontend_process"] for mode in (lane, vision, route, live_cam))
    assert all(lane[key] == vision[key] == route[key] for key in CORE)
    assert all(AdvisoryFSM(mode).emergency_enabled for mode in (lane, vision, route, live_cam))
    assert route["vehicle"]["carla_navigation"]
    assert not route["vehicle"]["carla_local_lane"]
    assert route["vehicle"]["advisory_map"]["LOST"] == lane["vehicle"]["advisory_map"]["LOST"] == "hold"
    assert route["road"]["horizon_margin_ratio"] == lane["road"]["horizon_margin_ratio"]
    assert route["segmentation"] == lane["segmentation"] == vision["segmentation"] == live_cam["segmentation"]
    assert all(mode["vehicle"]["timing"]["steer_timeout_s"] == 1.0 for mode in (lane, vision, route, live_cam))
    # Compare actual AT steering conversion after the simulator's TL14 divisor.
    for mode in (lane, vision, route):
        steering = mode["vehicle"]["steering"]
        assert steering == route["vehicle"]["steering"]
        assert abs(steering["units_per_front_wheel_deg"] / 5.25 - 30. / 49.) < 1e-6
        for key in ("step_units", "max_units", "interval_s", "angle", "accept"):
            assert steering[key] == live_cam["vehicle"]["steering"][key]
        assert mode["vehicle"]["throttle"] == route["vehicle"]["throttle"]
    real_throttle = safe_load(Path(config.DEFAULT_CONFIG).read_text(encoding="utf-8"))["vehicle"]["throttle"]
    for mode in (lane, vision, route):
        for key in ("floor", "cruise", "slow", "step", "interval_s"):
            assert mode["vehicle"]["throttle"][key] == real_throttle[key], key
        assert mode["vehicle"]["brake"] == live_cam["vehicle"]["brake"]
        assert mode["vehicle"]["advisory_map"] == live_cam["vehicle"]["advisory_map"]
        assert mode["camera"]["detect_side_opening"] == live_cam["camera"]["detect_side_opening"]
        for key in set(CORE) - {"camera", "road"}:
            assert mode[key] == live_cam[key], key
    assert all(mode["steering_wheel"]["corridor_control"]["low_speed"]["window_s"] == .7
               for mode in (lane, vision, route, live_cam))


def test_same_exposures_produce_the_same_decisions_in_live_and_replay_profiles(monkeypatch):
    """Replay the same network observations through each real planning pipeline, offline."""
    from copy import deepcopy
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from ruralav import pipeline
    from ruralav.types import Obstacle, TrafficSignal
    from test_local_cruise import road_image
    from test_side_opening import OPENING

    reference = _live_profile(CARLA / "client_carla.yaml")
    profiles = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
                CARLA / "client_vision.yaml", CARLA / "client_carla.yaml")
    pavement = np.zeros((240, 320), np.float32)
    cv2.fillPoly(pavement, [np.array([[0, 239], [0, 175], [150, 124], [170, 124],
                                     [319, 175], [319, 239]])], 1.)
    # Move the synthetic transverse edge from a 0.4 to a 0.5 horizon.
    junction = cv2.resize(np.roll(OPENING, 48, axis=0), (320, 240), interpolation=cv2.INTER_NEAREST)
    junction[:24] = 0
    no_paint = road_image(sides=())
    straight = road_image()
    bend = road_image(-.012)
    left = (1, "car", .92, (8., 210., 111., 340.))
    right = (2, "car", .92, (529., 210., 632., 340.))
    lead = (3, "car", .92, (265., 202., 375., 360.))
    entering = (2, "car", .92, (335., 207., 460., 360.))
    person = (4, "person", .96, (301., 198., 339., 364.))
    exposures = ([("start", straight, (), "none")] * 5 +
                 [("left", straight, (left,), "none"), ("right", straight, (right,), "none"),
                  ("meeting", straight, (left, right), "none"), ("cut-in", straight, (left, entering), "none"),
                  ("lead", straight, (lead,), "none"), ("person", straight, (person,), "none")] +
                 [("empty", straight, (), "none")] * 6 + [("red", straight, (), "red")] * 36 +
                 [("green", straight, (), "green")] * 10 + [("bend", bend, (), "none")] * 6 +
                 [("opening", no_paint, (), "none")] * 5)
    monkeypatch.setattr(pipeline, "resolve_device", lambda cfg: "cpu")
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *args: SimpleNamespace(
        detect=lambda *args, **kwargs: [Obstacle(*spec) for spec in boxes]))
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_turn_specialist", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *args: SimpleNamespace(
        work_size=(320, 240), predict=lambda img: mask.copy()))
    baseline = None
    cases = [(p, True) for p in profiles] + [(p, False) for p in
             (None, "configs/cloud_ascend.yaml", "configs/vehicle_ascend.yaml", "configs/carla_cuda.yaml")]
    for path, streaming in cases:
        cfg = config.load_config(path)
        if streaming:
            cfg = live.live_config(cfg, {"speed_kmh": 10., "pipelined": False})
        else:
            cfg["prediction"]["speed_source"] = "constant"
            cfg["camera"]["auto_horizon"] = False
            cfg["camera"]["detect_side_opening"] = True
        # Only normalize camera intrinsics, vehicle dimensions and the road scan ROI.
        cfg["calibration"] = deepcopy(reference["calibration"])
        cfg["road"] = deepcopy(reference["road"])
        cfg["obstacles"]["hazards"]["enabled"] = False
        cfg["parallel_motion"] = False
        pipe = pipeline.Pipeline(cfg, live.session_name(cfg["live"], CAMERA_URL), 640, 480)
        pipe.lights.update = lambda *args: TrafficSignal(state=color, raw_state=color, light_distance_m=15.)
        trace = []
        try:
            for i, (case, image, boxes, color) in enumerate(exposures):
                mask = junction.astype(np.float32) if case == "opening" else pavement
                speed_kmh = 0. if case in ("red", "green") else 10.
                if not streaming:
                    assert not pipe.speed.live
                    pipe.speed.const = speed_kmh / 3.6
                elif config.carla_live_vehicle(cfg["vehicle"]):
                    pipe.speed.set_carla_speed(speed_kmh, i)
                else:
                    pipe.speed.set_live_kmh(speed_kmh)
                result = pipe.process(i, i*.228, image)
                g, adv, turn = result.road_guidance, result.advisory, result.steering_wheel_turn
                values = tuple(round(x, 5) if np.isfinite(x) else None for x in
                               (g.distance_m, g.target_x_m, g.target_y_m, turn.angle_deg, turn.filter_target_deg))
                trace.append((case, adv.state, adv.blocker_index, g.valid, g.vehicle_anchored,
                              turn.valid, turn.status, g.source, values,
                              tuple(o.in_corridor for o in result.obstacles)))
        finally:
            pipe.close()
        if baseline is None:
            baseline = trace
        else:
            assert trace == baseline, (path, streaming)
    print(*baseline, sep="\n")
    by_case = {}
    for item in baseline:
        by_case.setdefault(item[0], []).append(item)
    assert any(item[1] in ("CRUISE", "SLOW") and item[3] and item[5] for item in by_case["start"])
    assert any(item[1] == "STOP" and item[2] == 1 for item in by_case["cut-in"])
    assert all(any(item[1] == "STOP" and item[2] == 0 for item in by_case[name])
               for name in ("lead", "person"))
    assert by_case["red"][-1][1] == "WAIT"
    # Caution for a crosswalk may remain as SLOW after departure. A confirmed
    # green must still clear the preceding red-light WAIT.
    assert by_case["green"][-1][1] in ("CRUISE", "SLOW")
    assert by_case["green"][-1][3] and by_case["green"][-1][5]
    assert by_case["bend"][-1][1] == "CRUISE"
    assert by_case["bend"][-1][5] and abs(by_case["bend"][-1][8][3]) >= 5.


def test_same_measured_side_road_forces_safe_wait_and_clears_after_visible_straight():
    """The actual low-mounted-camera opening sample reaches the same common FSM in every profile."""
    from ruralav.perception.side_opening import SideOpening
    from ruralav.types import RoadGeometry, RoadGuidanceOutput
    from test_side_opening import OPENING, STRAIGHT

    profiles = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
                CARLA / "client_vision.yaml", CARLA / "client_carla.yaml")
    traces = []
    for path in profiles:
        mode = _live_profile(path)
        detector, fsm, decisions = SideOpening(), AdvisoryFSM(mode), []
        guidance = RoadGuidanceOutput(valid=True, source="motion_trend_guidance")
        for t in (0., .1, .2):
            side = detector.update(OPENING, .4, t, guidance, width=OPENING.shape[1], height=OPENING.shape[0])
            if side:
                decisions.append((side, fsm.update(RoadGeometry(status="ok"), [], t, True, opening=side).state))
        assert decisions == [("左", "WAIT")]
        visible = RoadGuidanceOutput(valid=True, source="visible_road_guidance")
        clear = [detector.update(STRAIGHT, .4, t, visible,
                                 width=STRAIGHT.shape[1], height=STRAIGHT.shape[0])
                 for t in (.7, .8, .9)]
        assert clear == ["左", "左", ""]
        traces.append((decisions, clear))
    assert all(trace == traces[0] for trace in traces[1:])


def test_route_metadata_is_not_used_when_deciding_from_camera_frames(monkeypatch):
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from ruralav import pipeline
    from ruralav.carla_camera import _CarlaFrame
    from ruralav.types import Obstacle, StopTarget, TrafficSignal
    from test_local_cruise import road_image

    cfg = _live_profile(CARLA / "client_carla.yaml")
    cfg["obstacles"]["hazards"]["enabled"] = False
    cfg["parallel_motion"] = False
    mask = np.zeros((240, 320), np.float32)
    cv2.fillPoly(mask, [np.array([[0, 239], [0, 175], [150, 124], [170, 124],
                                 [319, 175], [319, 239]])], 1.)
    monkeypatch.setattr(pipeline, "resolve_device", lambda options: "cpu")
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *args: SimpleNamespace(
        detect=lambda *args, **kwargs: []))
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_turn_specialist", lambda *args: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *args: SimpleNamespace(
        work_size=(320, 240), predict=lambda image: mask.copy()))
    pipe = pipeline.Pipeline(cfg, live.session_name(cfg["live"], CAMERA_URL), 640, 480)
    reference = pipeline.Pipeline(cfg, live.session_name(cfg["live"], CAMERA_URL), 640, 480)
    signal_update = lambda *args: TrafficSignal(
        state="yellow", raw_state="yellow", stop=StopTarget("stop_line", 1.))
    pipe.lights.update = reference.lights.update = signal_update
    try:
        image = road_image()
        pipe.speed.set_carla_speed(10., 0)
        waiting = pipe.process(0, 0., image)
        reference.speed.set_carla_speed(10., 0)
        clean_waiting = reference.process(0, 0., image)
        assert waiting.signal.state == "yellow" and waiting.advisory.state == "WAIT"
        assert (waiting.signal.state, waiting.advisory.state, waiting.advisory.reason) == (
            clean_waiting.signal.state, clean_waiting.advisory.state, clean_waiting.advisory.reason)

        annotated = image.copy().view(_CarlaFrame)
        annotated.carla_signal = ("green", 12.89)
        pipe.speed.set_carla_speed(10., 1)
        held = pipe.process(1, .2, annotated)
        reference.speed.set_carla_speed(10., 1)
        clean_held = reference.process(1, .2, image)
        assert held.signal.state == "yellow" and held.advisory.state == "WAIT"
        assert (held.signal.state, held.advisory.state, held.advisory.reason) == (
            clean_held.signal.state, clean_held.advisory.state, clean_held.advisory.reason)

        # A lane hint must not clear a positively observed stop colour
        # or a pending red when the lamp is briefly occluded.
        from ruralav.types import TrafficLamp
        for i, (color, raw) in enumerate((("red", "red"), ("red", "none"),
                                          ("unknown", "none"), ("yellow", "yellow")), 2):
            annotated.carla_signal = ("green" if i % 2 else "none", 8.)
            lamps = ([TrafficLamp((307., 205., 311., 216.), .9, raw, "round", True)]
                     if raw != "none" else [])
            signal_update = lambda *args: TrafficSignal(
                state=color, raw_state=raw, lamps=lamps, observation_age_s=.1 if not lamps else 0.,
                stop=StopTarget("stop_line", 1.))
            pipe.lights.update = reference.lights.update = signal_update
            pipe.speed.set_carla_speed(0., i)
            stopped = pipe.process(i, i*.2, annotated)
            reference.speed.set_carla_speed(0., i)
            clean_stopped = reference.process(i, i*.2, image)
            assert stopped.signal.state == color and stopped.advisory.state == "WAIT"
            assert (stopped.signal.state, stopped.advisory.state, stopped.advisory.reason) == (
                clean_stopped.signal.state, clean_stopped.advisory.state, clean_stopped.advisory.reason)
        # Inject a contradictory red into a clear green exposure.
        annotated.carla_signal = ("red", 1.2, True)
        signal_update = lambda *args: TrafficSignal(state="green", raw_state="green")
        pipe.lights.update = reference.lights.update = signal_update
        for i in range(6, 14):
            pipe.speed.set_carla_speed(10., i)
            restricted = pipe.process(i, i*.2, annotated)
            reference.speed.set_carla_speed(10., i)
            clean = reference.process(i, i*.2, image)
            assert restricted.signal.state == "green"
            assert clean.signal.state == "green"
        assert (restricted.advisory.state, restricted.advisory.reason) == (clean.advisory.state, clean.advisory.reason)
    finally:
        pipe.close()
        reference.close()
