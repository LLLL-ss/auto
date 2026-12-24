"""A vehicle beside a continuous stripe loses its outer edge in the camera."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav import config, live
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle, TrafficSignal
from test_marked_lane import CAM, VEH


CARLA = Path(__file__).resolve().parents[3] / "CARLA"
PROFILES = [None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
            CARLA / "client_vision.yaml", CARLA / "client_carla.yaml"]


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("color", ["red", "yellow"])
@pytest.mark.parametrize("case", ["side", "cut_in", "unverified", "stale", "missed_lead"])
def test_side_vehicle_during_colour_vote_cannot_replace_queue(profile, color, case):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 9., "pipelined": False})
    reader = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    image = lane_image(1)
    side = Obstacle(1, "car", .91, (519., 277., 640., 388.), distance_m=1.18,
                    distance_forward_m=.56, distance_lateral_m=-1.04,
                    lane_outside=case != "unverified", in_corridor=case == "cut_in",
                    observation_age_s=.2 if case == "stale" else 0.)
    lead = Obstacle(2, "car", .9, (290., 220., 355., 327.), in_corridor=True,
                    distance_m=4., distance_forward_m=4., distance_lateral_m=.1)
    for i in range(3):
        pending = TrafficSignal(state="none", raw_state=color)
        objects = [lead] if case == "missed_lead" and i == 0 else [side]
        reader.locate_stop(pending, image, CAM, objects, .15*i, ("car",))
        assert pending.stop is None
    signal = TrafficSignal(state=color, raw_state=color)
    reader.locate_stop(signal, image, CAM, [], .45, ("car",))
    if case == "side":
        assert signal.stop.kind == "none"
    else:
        assert signal.stop.kind == "lead_vehicle"
        assert ("#2" if case == "missed_lead" else "#1") in signal.stop.note


def lane_image(side, offset=.13, end=430):
    image = np.full((480, 640, 3), 122, np.uint8)
    for row in range(258, end):
        for stripe in (-1.75, 1.75):
            u = round(320 + (stripe + side*offset)*(row-240)/1.35)
            radius = max(1, round(.06*(row-240)/1.35))
            cv2.line(image, (u-radius, row), (u+radius, row), (220, 220, 220))
    return image


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('issue', ['none', 'missing', 'tyre', 'person', 'wiper', 'crossing'])
@pytest.mark.parametrize('offset,inner,bottom', [(.32, 436., 418.), (.14, 428., 432.)])
def test_offset_lane_requires_clear_asphalt_and_a_continuous_divider(side, issue, offset, inner, bottom):
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = lane_image(side, offset, 445)
    road = np.ones((240, 320), np.float32)
    for i in range(4):
        assert model.update(image, road, i*.15, 2., False) is not None
    a, b = (inner, 639.) if side > 0 else (1., 640.-inner)
    car = Obstacle(7, 'car', .92, (a, 209., b, bottom), distance_m=1.2)
    if issue == 'missing':
        road[205] = 0.
    if issue == 'tyre':
        image[406:416, 320+side*np.arange(120, 148)] = 12
    if issue == 'person':
        car.cls = 'person'
    if issue == 'wiper':
        car.wiper_contact_occluded = True
    if issue == 'crossing':
        model.crossing = True
    span = model._near_contact(car, image, road, model.detector.candidates(image))
    assert (span is not None) == (issue == 'none')
    if span is not None:
        assert span[1] > span[0] and span[1]-span[0] > .55*(b-a)


def observe(model, detector, side, i, box, case):
    image = lane_image(side)
    a, y, b, d = box
    if side < 0:
        a, b = 640-b, 640-a
    car = Obstacle(5, "car", .95, (a, y, b, d), distance_m=1.15, distance_forward_m=.6,
                   distance_lateral_m=-side, in_corridor=case == "occupied",
                   observation_age_s=.2 if case == "stale" else 0.)
    obs = [car]
    if case == "lead":
        obs.append(Obstacle(8, "car", .96, (280, 210, 360, 355), in_corridor=True,
                            distance_m=3., distance_forward_m=3., distance_lateral_m=0.))
    road = np.ones((480, 640), np.float32)
    if case == "cut-in":
        image[330:362, a:b] = 25
    if case == "unverified":
        road[360:370, a:b] = 0.
    masked = road.copy()
    masked[y:d+1, a:b] = 0.
    guide = model.update(image, masked, i*.15, 1., False, road_pixels=road, obstacles=[car])
    outside = model.beside_approach(image, road, obs) if guide and guide.valid else set()
    red = TrafficSignal(state="red", raw_state="red")
    detector.locate_stop(red, image, None, obs, i*.15, ("car",), outside_lane=outside)
    return red.stop


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "cut-in", "occupied", "stale", "unverified", "lead"])
def test_clipped_car_requires_current_separation_and_never_hides_lead(profile, side, case):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 4., "pipelined": False})
    m = MarkedLane(cfg, CAM, VEH)
    detector = TrafficLightRecognizer(cfg, 640, 480)
    for i in range(3):
        m.update(lane_image(side), np.ones((480, 640)), i*.15, 1., False)
    # Measured detector boxes as the camera passes the car. Its centre
    # shifts within 2 m even though the same paint is still visible.
    assert observe(m, detector, side, 3, (418, 231, 640, 370), "clear").kind == "none"
    for i, box in enumerate([(423, 231, 640, 381), (425, 230, 639, 390), (427, 230, 640, 393)], 4):
        target = observe(m, detector, side, i, box, case)
        if case == "clear":
            assert target.kind == "none"
        else:
            assert target.kind == "lead_vehicle"
            assert target.distance_m == (1. if case == "lead" else 0.)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "tyre", "break", "on_path", "stale", "masked", "untracked"])
def test_near_clipped_car_below_first_station_still_checks_actual_contact(side, case):
    from ruralav.pipeline import _anchor_obstacles
    m = MarkedLane(config.load_config(), CAM, VEH)
    image = lane_image(side, .168)
    road = np.ones((480, 640), np.float32)
    a, b = (424, 639) if side == 1 else (1, 216)
    for i in range(3):
        m.update(image, road, i*.15, 2., False)
    car = Obstacle(None if case == "untracked" else 1, "car", .9, (a, 209, b, 413),
                   distance_m=1., distance_forward_m=.98, distance_lateral_m=-side*.88,
                   in_corridor=True, observation_age_s=.1 if case == "stale" else 0.)
    if case == "tyre":
        start = 460 if side == 1 else 165
        image[391:413, start:start+15] = 20
    elif case == "break":
        image[406:410] = 122
    elif case == "masked":
        road[393:400] = 0.
    masked = road.copy()
    masked[209:414, a:b+1] = 0.
    marked = m.update(image, masked, .45, 2., False, road_pixels=road, obstacles=[car])
    limit = 575 if case == "on_path" else 493
    path = np.array([[220, 430], [265, 300], [388, 300], [limit, 430]], float)
    if side == -1:
        path[:, 0] = 640-path[:, 0]
    _anchor_obstacles([car], marked, path, m, marked, image, road, set())
    if case == "clear":
        assert marked.valid and not car.in_corridor
        assert id(car) in m.beside_approach(image, road, [car])
    else:
        assert car.in_corridor
        assert id(car) not in m.beside_approach(image, road, [car])


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("side", [-1, 1])
def test_edge_of_bend_blocks_motion_fallback_until_reconfirmed(monkeypatch, profile, side):
    from ruralav.perception.local_lane import LaneEstimate
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 9.})
    model = MarkedLane(cfg, CAM, VEH)
    image, road = lane_image(side), np.ones((240, 320), np.float32)

    def sample(i, pavement=road, wiper=False):
        return model.update(image, pavement, i*.15, 2. if i <= 3 else 0., wiper,
                            crossing_signal=TrafficSignal(state="green", raw_state="green"))

    assert [sample(i).valid for i in range(3)] == [False, False, True]
    with monkeypatch.context() as patch:
        near_edge = LaneEstimate(True, "tracking", side*.678, side*.049, side*.014,
                                 32, 9, .065, 10.)
        patch.setattr(model.detector, "estimate", lambda *args, **kwargs: near_edge)
        assert not sample(3).valid
        assert model.boundary_hold
    assert not sample(4, wiper=True).valid
    assert not sample(5).valid
    assert not sample(6, road*0).valid
    assert not sample(8).valid and not sample(9).valid
    assert model.boundary_hold
    assert sample(10).valid and not model.boundary_hold


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "hidden", "no_road", "cut_in", "too_close", "no_line"])
def test_a_longer_clipped_corner_needs_paint_every_row_to_its_foot(side, case):
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = lane_image(side, .03, 460)
    road = np.ones((480, 640), np.float32)
    for i in range(3):
        model.update(image, road, i*.15, 2., False)
    inner = 404 if case == "cut_in" else 433
    a, b = (inner, 639) if side == 1 else (1, 640-inner)
    bottom = 470 if case == "too_close" else 431
    if case == "hidden":
        image[429:432] = 75
    if case == "no_line":
        image[399:421] = 122
    if case == "no_road":
        road[424:427] = 0.
    car = Obstacle(1, "car", .9, (a, 229, b, bottom), distance_m=1.2)
    contact = model._near_contact(car, image, road, model.detector.candidates(image))
    assert (contact is not None) == (case == "clear")


@pytest.mark.parametrize("profile", PROFILES)
def test_bend_boundary_vetoes_clear_road_even_on_green(monkeypatch, profile):
    from ruralav import pipeline
    from ruralav.perception.local_lane import LaneEstimate
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 8., "pipelined": False})
    cfg["calibration"] = config.load_config(PROFILES[3])["calibration"]
    cfg["obstacles"]["hazards"]["enabled"] = False
    cfg["parallel_motion"] = False
    road = np.zeros((240, 320), np.float32)
    road[124:211] = 1.
    monkeypatch.setattr(pipeline, "resolve_device", lambda *_: "cpu")
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *_: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *_: SimpleNamespace(
        work_size=(320, 240), predict=lambda *_: road.copy()))
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *_: SimpleNamespace(
        detect=lambda *args, **kwargs: []))
    pipe = pipeline.Pipeline(cfg, "live:fixture", 640, 480)
    monkeypatch.setattr(pipe.lights, "update", lambda *_: TrafficSignal(state="green", raw_state="green"))
    try:
        for i in range(8):
            if i == 4:
                monkeypatch.setattr(pipe.marked_lane.detector, "estimate", lambda *a, **k: measurement)
                measurement = LaneEstimate(True, "tracking", .678, .049, .014, 32, 9, .065, 10.)
            if i == 5:
                measurement = LaneEstimate()
            if config.carla_live_vehicle(cfg["vehicle"]):
                pipe.speed.set_carla_speed(8., i)
            else:
                pipe.speed.set_live_kmh(8.)
            result = pipe.process(i, i*.15, lane_image(1))
            if i == 3:
                assert result.road_guidance.valid
            if i >= 4:
                assert not result.road_guidance.valid
                assert result.road_guidance.source == "painted_lane"
                assert result.advisory.state in ("WAIT", "STOP")
                assert not result.steering_wheel_turn.valid
    finally:
        pipe.close()


def test_reconfirming_lane_while_stopped_does_not_create_a_queue(monkeypatch):
    """Replay a long capture interval. Never resume driving on unconfirmed paint."""
    from ruralav import pipeline

    cfg = live.live_config(config.load_config(PROFILES[3]), {"speed_kmh": 0., "pipelined": False})
    cfg["obstacles"]["hazards"]["enabled"] = False
    cfg["parallel_motion"] = False
    road = np.zeros((240, 320), np.float32)
    road[124:211] = 1.
    monkeypatch.setattr(pipeline, "resolve_device", lambda *_: "cpu")
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *_: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *_: SimpleNamespace(
        work_size=(320, 240), predict=lambda *_: road.copy()))
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *_: SimpleNamespace(
        detect=lambda *args, **kwargs: [Obstacle(5, "car", .95, (427, 230, 640, 393),
                                                distance_m=1.18, distance_forward_m=.6,
                                                distance_lateral_m=-1.)]))
    pipe = pipeline.Pipeline(cfg, "live:fixture", 640, 480)
    # Use the measured range and light colour, exercise the actual lane, stop and FSM code.
    monkeypatch.setattr(pipe.ranger, "update", lambda *_: None)
    monkeypatch.setattr(pipe.lights, "update", lambda *_: TrafficSignal(state=color, raw_state=color))
    try:
        for i, t in enumerate((0., .14, .28, .42, .56, .94, 1.09, 1.25)):
            color = "red" if i >= 3 else "none"
            pipe.speed.set_carla_speed(0., i)
            result = pipe.process(i, t, lane_image(1))
            if i >= 4:
                assert result.advisory.state == "WAIT"
                assert not result.obstacles[0].in_corridor
                assert result.signal.stop.kind == "none", t
        # The same track now masks the marking. Previous paint is not evidence.
        image = lane_image(1)
        image[310:368, 427:] = 20
        pipe.speed.set_carla_speed(0., 8)
        result = pipe.process(8, 1.42, image)
        assert result.signal.stop.kind == "lead_vehicle"
        assert result.advisory.state in ("WAIT", "STOP")
    finally:
        pipe.close()


@pytest.mark.parametrize("profile", PROFILES)
def test_shortened_corridor_cannot_release_a_close_central_lead_on_green(profile):
    from ruralav.planning.advisory import AdvisoryFSM
    from ruralav.types import RoadGeometry
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 9.})
    fsm = AdvisoryFSM(cfg)
    side = Obstacle(2, "car", .96, (415., 220., 639., 385.), distance_m=1.17,
                    distance_forward_m=.6, distance_lateral_m=-1., lane_outside=True)
    green = TrafficSignal(state="green", raw_state="green")
    road = RoadGeometry(status="ok")
    # Ground-only projection is 10 m. The current, fused estimate puts this
    # queue within stopping distance even as the visible path ends at its bumper.
    for i, inside in enumerate((True, False, False, True)):
        lead = Obstacle(1, "car", .92, (297., 235., 347., 275.), zone="far", x_m=10.,
                        distance_m=4.91, distance_forward_m=4.91, distance_lateral_m=-.03,
                        distance_source="ground_depth_fused", distance_status="estimated",
                        in_corridor=inside)
        advice = fsm.update(road, [side, lead], i*.22, True, speed_mps=2.7 if i < 2 else 0.,
                            signal=green, corridor_available=True, corridor_verified=True)
        assert advice.state in ("WAIT", "STOP") and advice.blocker_index == 1
    # Green never clears a queue on the first missed detection.
    for i in range(7):
        assert fsm.update(road, [side], 1.+i*.15, True, speed_mps=0., signal=green).state == 'WAIT'
    released = fsm.update(road, [side], 2.05, True, speed_mps=0., signal=green)
    assert released.state == "CRUISE" and released.blocker_index is None


def test_shifted_road_fit_cannot_label_an_on_axis_car_as_a_flank():
    from ruralav.pipeline import _side_vehicle_outside_guidance
    from ruralav.types import RoadGeometry
    # The fitted drivable area can jump to the empty lane beside a queue.
    road = RoadGeometry(status="ok", unit="m", ref_ground=np.array([[2., 3.5], [10., 3.5], [20., 3.5]]))
    lead = Obstacle(1, "car", .92, (297., 235., 347., 275.))
    assert not _side_vehicle_outside_guidance(lead, road, CAM, VEH)


@pytest.mark.parametrize("profile", PROFILES)
def test_crossing_person_is_a_blocker_before_the_preview_is_lost(profile):
    from ruralav.planning.advisory import AdvisoryFSM
    from ruralav.types import RoadGeometry
    fsm = AdvisoryFSM(live.live_config(config.load_config(profile), {"speed_kmh": 7.}))
    person = Obstacle(6, "person", .96, (267., 225., 288., 282.), zone="far",
                      distance_m=4.41, distance_forward_m=4.34, distance_lateral_m=.77,
                      distance_source="ground_depth_fused", distance_status="estimated")
    adv = fsm.update(RoadGeometry(status="ok"), [person], .15, True, speed_mps=1.9,
                     corridor_available=True, corridor_verified=True)
    assert (adv.state, adv.blocker_index, adv.blocker_kind) == ("WAIT", 0, "ahead")


def dim_pair(color):
    # Two small housings have two dim rim strokes separated by dark apertures.
    # The lower green is as bright as in the full-size street-camera capture.
    image = np.full((480, 640, 3), 45, np.uint8)
    for x in (288, 317):
        image[207, x-1:x+1] = (4, 121, 150)
        image[212, x-1:x+1] = (5, 119, 159)
        image[208, x-1:x+1] = (15, 15, 18)
        image[211, x-1:x+1] = (6, 19, 18)
        if color == "red":
            image[208, x-1:x+1] = (73, 174, 253)
        elif color == "green":
            image[213, x-1:x+1] = (166, 255, 209)
            image[214, x] = (160, 254, 200)
    return image


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("case", ["clear", "one", "blank", "amber", "red", "no_rim", "shifted"])
def test_dim_housing_requires_both_current_lenses_for_green(profile, case):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 0.})
    rec = TrafficLightRecognizer(cfg, 640, 480)
    lamp = Obstacle(None, "traffic light", .84, (286., 207., 290., 217.))
    for i in range(6):
        signal = rec.update(dim_pair("red"), [lamp], i*.18)
    assert signal.state == "red"
    for i in range(6, 23):
        signal = rec.update(dim_pair("red"), [], i*.18)
        assert signal.state == "red"
    image = dim_pair("green")
    if case == "one":
        image[213:215, 316:319] = 35
    elif case == "blank":
        image = dim_pair("off")
    elif case == "amber":
        image[210:212, 286:290] = (48, 230, 251)
    elif case == "red":
        image[208, 286:290] = (70, 170, 253)
    elif case == "no_rim":
        image[207] = image[212] = 50
    elif case == "shifted":
        image = np.roll(image, 12, axis=1)
    states = [rec.update(image, [], i*.18).state for i in range(23, 31)]
    assert "green" not in states[:3]
    assert (states[-1] == "green") == (case == "clear")


@pytest.mark.parametrize("size", [(640, 480), (960, 540)])
def test_dim_pair_refreshes_only_from_current_upper_and_lower_lenses(size):
    cfg = live.live_config(config.load_config(), {"speed_kmh": 0.})
    width, height = size
    left = (width-640)//2
    def exposure(color):
        return cv2.copyMakeBorder(dim_pair(color), 0, height-480, left, left, cv2.BORDER_REPLICATE)
    lamp = Obstacle(None, "traffic light", .84, (286.+left, 207., 290.+left, 217.))
    rec = TrafficLightRecognizer(cfg, width, height)
    for i in range(8):
        sig = rec.update(exposure("red"), [lamp], i*.2)
    assert sig.state == "red"
    for i in range(8, 32):
        sig = rec.update(exposure("green"), [], i*.2)
        if i >= 13:
            assert sig.raw_state == sig.state == "green"
    for i in range(32, 47):
        sig = rec.update(exposure("off"), [], i*.2)
    assert sig.state != "green"
    for i in range(47, 57):
        sig = rec.update(exposure("green"), [], i*.2)
    assert sig.state != "green"


@pytest.mark.parametrize("change", [
    {"observation_age_s": .1}, {"distance_conflict": True}, {"lane_outside": True},
    {"distance_borrowed": True}, {"distance_status": "low"}, {"distance_forward_m": 5.5},
    {"distance_lateral_m": 1.1}, {"edge_flank": True}, {"distance_source": "track_predicted"},
    {"wiper_contact_occluded": True}, {"detection_source": "optical_flow"}])
def test_supplemental_close_range_needs_a_fresh_supported_blocker(change):
    from dataclasses import replace
    from ruralav.planning.advisory import AdvisoryFSM
    from ruralav.types import RoadGeometry
    fsm = AdvisoryFSM(live.live_config(config.load_config(), {"speed_kmh": 8.}))
    car = Obstacle(1, "car", .85, (289., 235., 355., 286.), distance_m=4., distance_forward_m=4.,
                   distance_lateral_m=.1, distance_source="ground_depth_fused", distance_status="estimated")
    road = RoadGeometry(status="ok")
    assert fsm.update(road, [replace(car, **change)], 0., True, speed_mps=2.).state == "CRUISE"
    near = replace(car, track_id=2, distance_forward_m=3., distance_m=3.)
    close = fsm.update(road, [car, near], .1, True, speed_mps=2.)
    assert (close.state, close.blocker_index) == ("WAIT", 1)
    urgent = replace(car, in_corridor=True, ttc_s=.3, edge_flank=True)
    stop = fsm.update(road, [near, urgent], .2, True, speed_mps=2.)
    assert (stop.state, stop.blocker_index) == ("STOP", 1)


@pytest.mark.parametrize("profile", PROFILES)
def test_near_motorcycle_outside_the_path_is_not_a_central_blocker(profile):
    from dataclasses import replace
    from ruralav.planning.advisory import AdvisoryFSM
    from ruralav.types import RoadGeometry
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 9.})
    road = RoadGeometry(status="ok")
    bike = Obstacle(7, "motorcycle", .85, (461., 246., 513., 329.), x_m=4.07, y_m=-2.53,
                    distance_m=2.1, distance_forward_m=1.67, distance_lateral_m=-1.28,
                    distance_source="ground_depth_fused", distance_status="estimated")
    def decide(thing):
        return AdvisoryFSM(cfg).update(road, [thing], 0., True, speed_mps=2., corridor_verified=True)
    assert decide(bike).state == "CRUISE"
    assert decide(replace(bike, in_corridor=True)).state == "STOP"
    assert decide(replace(bike, distance_lateral_m=-.4, y_m=-.7)).state == "WAIT"
    assert decide(replace(bike, cls="person")).state == "WAIT"


@pytest.mark.parametrize("profile", PROFILES)
def test_side_vehicle_outside_the_path_is_not_a_no_corridor_blocker(profile):
    """A clipped adjacent vehicle must not freeze the start while the lane is reacquiring."""
    from ruralav.planning.advisory import AdvisoryFSM
    from ruralav.types import RoadGeometry
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 0.})
    road = RoadGeometry(status="ok")
    car = Obstacle(8, "car", .85, (472., 216., 639., 407.), x_m=.45, y_m=-.93,
                   distance_m=1.03, distance_forward_m=.45, distance_lateral_m=-.93,
                   distance_source="metric3d", distance_status="partial")
    advice = AdvisoryFSM(cfg).update(road, [car], 0., True, speed_mps=0.,
                                      corridor_available=False)
    assert advice.state == "CRUISE"


@pytest.mark.parametrize("case", ["both", "one", "no_rim", "no_history", "lit_middle", "lit_lower"])
def test_red_pair_with_only_the_upper_rims_requires_a_current_dark_lower_stack(case):
    from ruralav.perception.traffic_light import _simulator_heads
    image = np.full((480, 640, 3), 100, np.uint8)
    previous = ((296., 212.5), (321., 212.5))
    for col in (296, 321):
        image[211:214, col-1:col+1] = (3, 120, 154)
        image[212, col-1:col+1] = (74, 175, 254)
        image[214:218, col-1:col+1] = 20
    if case == "one":
        image[212, 320:322] = 12
    elif case == "no_rim":
        image[213, 320:322] = 12
    elif case == "no_history":
        previous = None
    elif case == "lit_middle":
        image[214, 320:322] = (45, 220, 255)
    elif case == "lit_lower":
        image[217, 320:322] = (170, 255, 201)
    lamps = []
    _simulator_heads(image, lamps, previous)
    assert sum(l.color == "red" for l in lamps) == (2 if case == "both" else 0)
    assert all(l.color != "green" for l in lamps)


@pytest.mark.parametrize("case", ["motion", "missing", "single", "red", "amber", "no_rims", "shift"])
def test_departure_tracks_current_lamp_positions_without_carrying_colour(case):
    rec = TrafficLightRecognizer(live.live_config(config.load_config(), {"speed_kmh": 8.}), 640, 480)
    detector = Obstacle(None, "traffic light", .84, (286., 207., 290., 217.))
    for i in range(6):
        rec.update(dim_pair("red"), [detector], i*.2)
    for i in range(6, 12):
        signal = rec.update(dim_pair("green"), [], i*.2)
    assert signal.state == "green"
    for i in range(12, 24):
        image = np.full((480, 640, 3), 102, np.uint8)
        for initial in (288, 317):
            x = initial + (9 if case == "shift" else (i-12)//2)
            image[207:214, x-1:x+1] = 20
            if case != "no_rims":
                image[[209, 212], x-1:x+1] = (7, 120, 154)
            if case != "missing" and not (case == "single" and initial == 317):
                image[213, x-1:x+1] = (164, 253, 208)
            if case == "red":
                image[208, x] = (81, 171, 254)
            if case == "amber":
                image[210, x] = (55, 225, 255)
        signal = rec.update(image, [], i*.2)
        assert (signal.raw_state == "green") == (case == "motion")
    assert (signal.state == "green") == (case == "motion")


@pytest.mark.parametrize("case", ["both", "glint", "raised", "one", "amber", "another_red",
                                  "missing_cap", "missing_base", "drift", "blank"])
def test_paired_vertical_cores_must_replace_both_observed_red_lenses(case):
    rec = TrafficLightRecognizer(live.live_config(config.load_config(), {"speed_kmh": 0.}), 640, 480)
    lamp = Obstacle(None, "traffic light", .4, (295., 213., 300., 221.))
    image = np.full((480, 640, 3), 110, np.uint8)
    for x in (297, 320):
        image[213, x] = (45, 122, 148)
        image[214:216, x] = (79, 172, 252)
        image[216:220, x] = 15
        image[218, x-1] = (6, 119, 153)
    for i in range(7):
        red = rec.update(image, [lamp], i*.2)
    assert red.state == "red" and rec.sim_red_pending
    image[213:221] = 110
    for x in (297, 320):
        image[213, x] = (53, 124, 143)
        image[214:218, x] = 20
        image[218:220, x] = (165, 252, 207)
        image[220, x] = (50, 102, 133)
    if case == "glint":
        image[218, 320] = 30
    elif case == "raised":
        image[216:218, 320] = image[218:220, 320]
        image[218:220, 320] = 30
    elif case == "one":
        image[218:220, 297] = 30
    elif case == "amber":
        image[216, 297] = (62, 226, 255)
    elif case == "another_red":
        image[214, 319] = (80, 172, 254)
    elif case == "missing_cap":
        image[213, 297] = 25
    elif case == "missing_base":
        image[220, 320] = 25
    elif case == "drift":
        image = np.roll(image, 3, axis=1)
    elif case == "blank":
        image[:] = 110
    states = [rec.update(image, [], i*.2).state for i in range(7, 15)]
    assert "green" not in states[:3]
    assert (states[-1] == "green") == (case == "both")


@pytest.mark.parametrize("next_color", ["red", "green", "off"])
def test_initial_pair_can_only_reacquire_current_red_without_detector(next_color):
    cfg = live.live_config(config.load_config(), {"speed_kmh": 0.})
    rec = TrafficLightRecognizer(cfg, 640, 480)
    lamp = Obstacle(None, "traffic light", .84, (286., 207., 290., 217.))
    first = rec.update(dim_pair("red"), [lamp], 0.)
    assert first.raw_state == "red" and first.state != "red"
    for i in range(1, 8):
        signal = rec.update(dim_pair(next_color), [], i*.23)
        assert signal.state != "green"
    assert (signal.state == "red") == (next_color == "red")


@pytest.mark.parametrize("case", ["clear", "single", "untracked", "amber", "red", "no_base",
                                  "no_divider", "misaligned", "blank"])
def test_small_stacked_apertures_still_need_both_lamps_in_the_same_frame(case):
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    im = np.full((480, 640, 3), 105, np.uint8)
    for x in (295, 320):
        im[212:216, x] = (14, 19, 15)
        im[[214, 216, 218], x-1:x+1] = (5, 121, 156)
        im[217, x] = (163, 255, 209)
    prior = ((295.5, 213.), (320.5, 213.))
    if case == "untracked":
        prior = None
    elif case == "amber":
        im[215, 320] = (90, 236, 255)
    elif case == "red":
        im[212, 295] = (83, 177, 251)
    elif case == "single":
        im[217, 295] = 18
    elif case == "no_base":
        im[218] = 12
    elif case == "no_divider":
        im[214] = 12
    elif case == "misaligned":
        im = np.roll(im, 6, axis=1)
    elif case == "blank":
        im[217] = 12
    lamps = [TrafficLamp((293., 211., 297., 219.), .41, "yellow", relevant=True)]
    _simulator_heads(im, lamps, prior)
    assert sum(l.color == "green" for l in lamps) == (2 if case == "clear" else 0)


@pytest.mark.parametrize("case", ["clear", "one_box", "glint", "missing", "amber", "red", "no_case",
                                  "misplaced", "pending"])
def test_two_independent_housings_show_green_before_any_red_was_seen(case):
    rec = TrafficLightRecognizer(live.live_config(config.load_config(), {"speed_kmh": 0.}), 640, 480)
    im = np.full((480, 640, 3), 95, np.uint8)
    for col in (290, 317):
        im[208:216, col-1] = (6, 119, 154)
        im[209:214, col] = 17
        im[211, col] = (3, 118, 146)
        im[214:216, col] = (163, 250, 209)
    obs = [Obstacle(None, "traffic light", .4, box)
           for box in ((288., 208., 292., 217.), (314., 207., 320., 217.))]
    if case == "one_box":
        obs.pop()
    elif case == "pending":
        rec.sim_red_pending = True
    elif case == "glint":
        im[215, 317] = 15
    elif case == "missing":
        im[214:216, 317] = 18
    elif case == "amber":
        im[212, 290] = (135, 245, 253)
    elif case == "red":
        im[209, 290] = (73, 175, 253)
    elif case == "no_case":
        im[:, 316] = 50
    elif case == "misplaced":
        im = np.roll(im, -3, axis=0)
    states = [rec.update(im, obs, i*.19).state for i in range(7)]
    assert "green" not in states[:3]
    assert (states[-1] == "green") == (case == "clear")
