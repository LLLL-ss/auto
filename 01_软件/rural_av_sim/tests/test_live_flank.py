"""Live camera and default simulator must make the same stripe decision."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ruralav import config, live
from ruralav.planning.marked_lane import MarkedLane
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import Obstacle
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH

VISION = Path(__file__).resolve().parents[3] / "CARLA" / "client_vision.yaml"


@pytest.mark.parametrize("profile", [VISION, config.LIVE_VEHICLE_CONFIG])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "cut_in", "no_road", "center", "person", "stale", "second", "off_bottom"])
def test_side_rectangle_requires_visible_stripe_and_pavement(profile, side, case):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 10.})
    model = MarkedLane(cfg, CAM, VEH)
    image = road_image()
    for t in (0., .1, .2):
        guide = model.update(image, np.ones((480, 640)), t, 2.8, False)
    assert guide.valid
    raw = np.ones((480, 640), np.float32)
    masked = raw.copy()
    x, end = (415, 639) if side == 1 else (0, 225)
    obs = Obstacle(1, "car", .9, (x, 229, end, 354))
    other = []
    masked[226:358, max(x-3, 0):end+4] = 0.
    if case == "cut_in":
        image[312:338, x:end] = 20
    elif case == "no_road":
        raw[353, 320+side*96] = 0.
    elif case == "center":
        obs.box = (200, 229, 440, 354)
    elif case == "person":
        obs.cls = "person"
    elif case == "stale":
        obs.observation_age_s = .1
    elif case == "second":
        other.append(replace(obs, cls="bicycle"))
    elif case == "off_bottom":
        obs.box = (x, 229, end, 479)
    result = model.update(image, masked, .3, 2.8, False, road_pixels=raw, obstacles=[obs, *other])
    assert bool(result.valid) == (case == "clear")


@pytest.mark.parametrize("case", ["banner", "bright", "dim", "core"])
def test_simulator_red_panel_preserves_luminous_or_compact_red(case):
    cfg = live.live_config(config.load_config(VISION), {"speed_kmh": 10.})
    rec = TrafficLightRecognizer(cfg, 640, 480)
    image = np.full((480, 640, 3), 90, np.uint8)
    if case != "dim":
        image[151:171, 301:313] = (70, 75, 114)
    cv2.circle(image, (307, 157), 3, (15, 20, 250 if case == "bright" else 150), -1)
    if case == "core":
        cv2.circle(image, (307, 157), 1, (255, 255, 255), -1)
    lamp = Obstacle(None, "traffic light", .85, (300, 150, 314, 184))
    for t in (0., .1, .2, .3, .4):
        result = rec.update(image, [lamp], t)
    assert result.state == ("none" if case == "banner" else "red")


@pytest.mark.parametrize("profile", [VISION, config.LIVE_VEHICLE_CONFIG])
def test_partial_vehicle_at_edge_still_needs_visible_lane(profile):
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 10.})
    m = MarkedLane(cfg, CAM, VEH)
    image = road_image()
    pixels = np.ones((480, 640), np.float32)
    masked = pixels.copy()
    masked[204:446, 421:] = 0.
    ob = Obstacle(1, "car", .9, (425, 207, 640, 442))
    for t in (0., .1, .2):
        g = m.update(image, masked, t, 2.8, False, road_pixels=pixels, obstacles=[ob])
    assert g.valid and id(ob) in m.separated
    image[320:362, 420:] = 20
    assert not m.update(image, masked, .3, 2.8, False, road_pixels=pixels, obstacles=[ob]).valid
    assert not m.separated


def test_small_simulated_signal_housing_needs_a_distinct_lens():
    from ruralav.perception.traffic_light import _yellow_housing
    image = np.full((480, 640, 3), 45, np.uint8)
    box = (300, 180, 306, 194)
    image[180:194, 300:306] = (50, 190, 215)
    assert _yellow_housing(image, box)
    image[186:188, 302:304] = 255
    assert not _yellow_housing(image, box)
    image[:] = 45
    cv2.circle(image, (303, 187), 2, (0, 190, 255), -1)
    assert not _yellow_housing(image, box)


def test_dashed_edge_requires_projected_clearance_and_current_road():
    from ruralav.perception.local_lane import LaneEstimate
    cfg = live.live_config(config.load_config(VISION), {"speed_kmh": 10.})
    model = MarkedLane(cfg, CAM, VEH)
    lane = LaneEstimate(True, "tracking", -.173, -.080, -.0135, 24, 8, .022, 8.)
    ob = Obstacle(1, "car", .9, (407, 224, 640, 418))
    samples = model.detector.candidates(road_image(sides=(-1,)))
    assert model._outside_stripe(ob, lane, samples)
    ob.box = (390, 224, 640, 418)
    assert not model._outside_stripe(ob, lane, samples)


@pytest.mark.parametrize("lit,color", [(0, "red"), (1, "yellow"), (2, "green")])
def test_paired_sim_lenses_require_agreement(lit, color):
    from ruralav.types import TrafficLamp
    from ruralav.perception.traffic_light import _paired_lenses
    image = np.zeros((480, 640, 3), np.uint8)
    lamps = [TrafficLamp((x, 180, x+6, 195), .6, relevant=True) for x in (300, 340)]
    for x in (300, 340):
        image[180:195, x:x+6] = (30, 100, 145)
        image[180+5*lit:185+5*lit, x:x+6] = (130, 250, 240)
    _paired_lenses(image, lamps[:1])
    assert lamps[0].color == "off"
    _paired_lenses(image, lamps)
    assert [l.color for l in lamps] == [color]*2


@pytest.mark.parametrize("case", ["go", "red", "stale", "single", "turn", "unseen", "person", "yellow", "no_signal"])
def test_sim_through_lane_requires_current_road_and_confirmed_signal(case):
    from ruralav.types import TrafficSignal, TrafficLamp
    from ruralav.perception.local_lane import LaneEstimate
    cfg = live.live_config(config.load_config(VISION), {"speed_kmh": 10.})
    m = MarkedLane(cfg, CAM, VEH)
    image = road_image()
    pixels = np.ones((480, 640), np.float32)
    for t in (0., .1, .2):
        assert m.update(image, pixels, t, 2.8, False) is not None
    lamps = [TrafficLamp((x, 180, x+6, 195), .6, relevant=True, color="green") for x in (300, 340)]
    signal = TrafficSignal(state="green", raw_state="green", lamps=lamps)
    if case == "red":
        signal.state = "red"
    if case == "yellow":
        signal.raw_state = "yellow"
    if case == "turn":
        signal.turning = True
    if case == "single":
        lamps.pop()
    if case == "stale":
        signal.observation_age_s = .6
    if case == "no_signal":
        signal = None
    if case == "unseen":
        pixels[340, 320] = 0.
    if case == "person":
        pixels[260:360, 315:350] = 0.
    m.detector.estimate = lambda *a, **k: LaneEstimate(False, "one_side", left_rows=24, extent_m=8.)
    for t in (.3, .4, .5):
        result = m.update(image, pixels, t, 2.8, False, crossing_signal=signal)
    assert bool(result.valid) == (case == "go")
    if result.valid:
        signal.state = signal.raw_state = "red"
        assert not m.update(image, pixels, .6, 2.8, False, crossing_signal=signal).valid


@pytest.mark.parametrize("case", ["lid", "box", "person", "flow", "blind", "dark_patch"])
def test_oversized_sim_cover_needs_clear_trailing_asphalt(case):
    from test_carla_road_cover import _scene
    from ruralav.carla_road_cover import vision_cover
    cam, image, ob = _scene("rectangle" if case == "box" else "circle")
    x, y, right, bottom = ob.box
    ob.box = (x, y, right, bottom+17)
    ob.score = .48
    if case == "person":
        ob.cls = "person"
    if case == "flow":
        ob.detection_source = "optical_flow"
    if case == "dark_patch":
        image[bottom+3:bottom+10, x+12:x+31] = 10
    assert vision_cover(image, ob, replace(cam, calibrated=case != "blind")) == (case == "lid")


@pytest.mark.parametrize("case", ["aligned", "jump", "old", "no_paint", "two_bad", "short"])
def test_faint_divider_has_to_be_visible_now(case):
    from ruralav.perception.local_lane import LaneEstimate
    model = MarkedLane(config.load_config(), CAM, VEH)
    model.locked = True
    model.previous = LaneEstimate(True, "faint_stripes" if case == "two_bad" else "tracking")
    if case == "old":
        model.previous = None
    lane = LaneEstimate(False, "weak_anchor", .3 if case == "jump" else 0.,
                        left_rows=28, right_rows=8, residual_m=.09, extent_m=6. if case == "short" else 10.)
    img = road_image(sides=()) if case == "no_paint" else road_image()
    assert bool(model._faint_stripes(img, lane)) == (case == "aligned")


@pytest.mark.parametrize("case", ["clear", "closer", "missing", "broken"])
def test_stationary_clipped_car_at_dash_gap(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate(True, "tracking", .10, .01, 0., 32, 9, .03, 10.)
    i = np.arange(10, 19)
    if case == "missing":
        i = np.array([], dtype=int)
    if case == "broken":
        i = i[i != 14]
    samples = (i, lane.center(m.detector.forward[i])+1.75, np.full(len(i), 40.))
    ob = Obstacle(1, "car", .9, (422 if case == "closer" else 440, 212, 640, 391))
    assert bool(m._outside_stripe(ob, lane, samples)) == (case == "clear")


def test_paired_green_keeps_red_and_central_amber():
    from ruralav.types import TrafficLamp
    from ruralav.perception.traffic_light import _paired_lenses, frame_state
    image = np.zeros((480, 640, 3), np.uint8)
    lamps = [TrafficLamp((x, 180, x+6, 195), .6, relevant=True) for x in (300, 340)]
    for x in (300, 340):
        image[180:195, x:x+6] = (30, 100, 145)
        image[190:195, x:x+6] = (130, 250, 240)
    lamps.extend(TrafficLamp((x, 182, x+6, 196), .6, color, "round", True)
                 for x, color in [(415, "yellow"), (460, "red"), (320, "yellow")])
    _paired_lenses(image, lamps)
    assert [l.relevant for l in lamps] == [True, True, False, True, True]
    assert frame_state(lamps)[0] != "green"


@pytest.mark.parametrize("case", ["scrap", "solid", "shadow", "dark", "high_score", "stale", "real_object"])
def test_flat_paper_does_not_dismiss_solid_or_confident_objects(case):
    from ruralav.carla_road_cover import flat_scrap
    img = np.full((480, 640, 3), 125, np.uint8)
    corners = np.array([[309, 340], [300, 343], [316, 349], [322, 346]])
    cv2.fillPoly(img, [corners], (230,)*3)
    ob = Obstacle(1, "rock", .27, (300, 340, 323, 350))
    if case == "solid":
        img[340:350, 300:323] = 220
    if case == "shadow":
        img[350:352, 307:318] = 40
    if case == "dark":
        img[340:350, 300:323] = 80
    if case == "high_score":
        ob.score = .55
    if case == "stale":
        ob.observation_age_s = .3
    if case == "real_object":
        ob.cls = "debris"
    assert flat_scrap(img, ob) == (case == "scrap")


@pytest.mark.parametrize("case", ["green", "amber", "red", "paint", "off_axis", "glint", "two_lit"])
def test_tiny_sim_lens_needs_a_distinct_lower_light(case):
    from ruralav.perception.traffic_light import _small_lens
    img = np.full((480, 640, 3), 65, np.uint8)
    x = 425 if case == "off_axis" else 313
    img[207:216, x+4] = (60, 185, 210)
    if case != "paint":
        y = {"red": 208, "amber": 211}.get(case, 213)
        img[y:y+(1 if case == "glint" else 2), x+3] = (155, 234, 241)
    if case == "two_lit":
        img[208:210, x+3] = (60, 235, 255)
    assert (_small_lens(img, (x, 207, x+6, 216)) == "green") == (case == "green")


@pytest.mark.parametrize("case", ["green", "red", "one", "no_support", "uneven", "red_veto", "missing"])
def test_high_fidelity_sim_heads_need_paired_cores_and_support(case):
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    img = np.full((480, 640, 3), 50, np.uint8)
    lamps = [TrafficLamp((308, 190, 314, 204), .6, relevant=True, color="red" if case=="red_veto" else "yellow")]
    for x in [311, 350]:
        y = 190 + (6 if case == "uneven" and x==350 else 0)
        if case == "one" and x == 350:
            continue
        if case != "no_support":
            img[y:y+14, x-2] = (40, 190, 235)
        if case == "red":
            img[y+1:y+3, x:x+2] = (90, 173, 251)
        else:
            img[y+10:y+12, x:x+2] = (170, 252, 207)
    if case == "missing":
        lamps.clear()
    assert bool(_simulator_heads(img, lamps)) == (case in ("green","red"))
    if case in ("green","red"):
        assert [lamp.color for lamp in lamps] == [case]*2


@pytest.mark.parametrize("case", ["paired", "blank", "jump", "one_side", "masked"])
def test_retry_wide_bend_needs_two_current_edges_and_full_pavement(case):
    from ruralav.perception.local_lane import LaneEstimate
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image(.012)
    pavement = np.ones((480,640), np.float32)
    for t in (0., .1, .2):
        g = model.update(image, pavement, t, 2.8, False)
    assert g.valid
    model.detector.estimate = lambda *a, **k: LaneEstimate(reason="weak_anchor")
    if case == "one_side":
        image = road_image(.012, sides=(1,))
    if case == "blank":
        image[:] = 0
    if case == "jump":
        image = road_image(-.012)
    if case == "masked":
        pavement[340,320] = 0
    g = model.update(image, pavement, .3, 2.8, False)
    assert bool(g.valid) == (case=="paired")


def test_green_crossing_ignores_transverse_paint_and_reacquires_bilateral_lane():
    from ruralav.types import TrafficSignal, TrafficLamp
    from ruralav.perception.local_lane import LaneEstimate
    model = MarkedLane(config.load_config(), CAM, VEH)
    lamps = [TrafficLamp((x, 180, x+6, 195), .6, relevant=True, color="green") for x in (300, 340)]
    signal = TrafficSignal(state="green", raw_state="green", lamps=lamps)
    image = road_image()
    pavement = np.ones((480, 640), np.float32)
    def measure(t, observation):
        model.detector.estimate = lambda *a, **k: observation
        return model.update(image, pavement, t, 2.8, False, crossing_signal=signal)
    good = LaneEstimate(True, "tracking", left_rows=30, right_rows=10, extent_m=10.)
    for t in (0., .1, .2):
        measure(t, good)
    assert measure(.3, LaneEstimate(False, "one_side", left_rows=25, extent_m=8.)).valid
    zebra = LaneEstimate(True, "tracking", -.15, .08, -.018, 16, 5, .05, 7.75)
    assert measure(.4, zebra).target_y_m == 0.
    assert measure(.45, replace(zebra, left_rows=20, right_rows=7, extent_m=9.25)).target_y_m == 0.
    assert measure(.5, LaneEstimate()).valid
    signal.state = signal.raw_state = "red"
    assert not measure(.6, zebra).valid
    signal.state = signal.raw_state = "green"
    for t in (.7, .8, .9):
        g = measure(t, LaneEstimate())
    assert g.valid and model.crossing
    assert measure(1., good).valid and not model.crossing


def test_white_decal_with_printed_corner_needs_full_white_face_and_clean_surround():
    from ruralav.carla_road_cover import flat_scrap
    im = np.full((480,640,3), 120, np.uint8)
    cv2.fillPoly(im,[np.array([[359,376],[349,383],[373,392],[378,386]])],(230,)*3)
    ob = Obstacle(3, "object", .83, (348,375,380,393))
    assert not flat_scrap(im,ob)
    im[377:380,358:362] = (240,170,170)
    assert flat_scrap(im,ob)
    im[385:388,350:360] = 30
    assert not flat_scrap(im,ob)


def test_red_pair_must_not_release_on_missing_observations_or_isolated_green():
    rec = TrafficLightRecognizer({"vehicle": {"carla_live_vision": True}}, 640, 480)
    lamps = [Obstacle(1, "traffic light", .8, (308, 190, 314, 204))]
    img = np.full((480,640,3), 60, np.uint8)
    for x in [311,350]:
        img[190:204, x-2] = (45,190,235)
        img[191:193, x:x+2] = (95,170,254)
    for t in range(6):
        result = rec.update(img,lamps,t*.1)
    assert result.state == "red"
    for t in range(14,33):
        result = rec.update(img,[],t*.1)
    assert result.state == "unknown"
    img[:] = 60
    cv2.circle(img, (311,197), 3, (0,255,0), -1)
    for t in range(33,43):
        assert rec.update(img,lamps,t*.1).state != "green"
    img[:] = 60
    for x in [311,350]:
        img[190:204, x-2] = (45,190,235)
        img[200:202, x:x+2] = (170,252,205)
    # The gap erased the tracked positions. A fresh pair cannot release
    # an unresolved red until the two upper lenses have been reacquired.
    for t in range(43,50):
        assert rec.update(img, lamps, t*.1).state != "green"
    assert rec.sim_red_pending
    red = img.copy()
    for x in [311, 350]:
        red[200:202, x:x+2] = 60
        red[191:193, x:x+2] = (95, 170, 254)
    for t in range(50, 58):
        result = rec.update(red, lamps, t*.1)
    assert result.state == "red" and rec.sim_red_heads
    # Once reacquired, both lower cores must be visible on the current
    # exposure, even during a short gap in the detector's boxes.
    for t in range(58, 66):
        result = rec.update(img, [], t*.1)
    assert result.state == "green" and not rec.sim_red_pending


@pytest.mark.parametrize("case", ["clear", "no_entry", "no_overhead", "obstacle", "red", "expired", "unknown"])
def test_clearing_the_junction_requires_prior_green_overhead_and_fresh_pavement(case):
    from ruralav.types import TrafficSignal, TrafficLamp
    from ruralav.perception.local_lane import LaneEstimate
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image()
    pavement = np.ones((480, 640), np.float32)
    obs = LaneEstimate(True, "tracking", left_rows=30, right_rows=10, extent_m=10.)
    model.detector.estimate = lambda *a, **k: obs
    for t in (0., .1, .2):
        assert model.update(image, pavement, t, 2.8, False) is not None
    heads = [TrafficLamp((x, 180, x+6, 195), .6, relevant=True, color="green") for x in (300, 340)]
    signal = TrafficSignal(state="green", raw_state="green", lamps=heads)
    obs = LaneEstimate(False, "one_side", left_rows=25, extent_m=8.)
    if case != "no_entry":
        assert model.update(image, pavement, .3, 2.8, False, crossing_signal=signal).valid
    obs = LaneEstimate()
    if case != "no_overhead":
        heads[0].box, heads[1].box = (280,102,292,138), (398,101,410,139)
    model.update(image, pavement, .4, 2.8, False, crossing_signal=signal)
    signal.state = signal.raw_state = case if case in ("red","unknown") else "none"
    signal.lamps = []
    if case == "obstacle":
        pavement[340,320] = 0
    start = 15. if case == "expired" else .5
    for t in (start, start+.1, start+.2):
        result = model.update(image, pavement, t, 2.8, False, crossing_signal=signal)
    assert bool(result.valid) == (case == "clear")


@pytest.mark.parametrize("case", ["outside", "dark_tyre", "body", "no_dash", "no_road", "near_center"])
def test_passing_on_bend_needs_a_visible_paved_strip_to_the_dash(case):
    from ruralav.perception.local_lane import LaneEstimate
    model = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate(True, "tracking", -.47, .005, -.0182, 32, 10, .085, 10.)
    model.lane = lane
    car = Obstacle(281, "car", .9, (379,237,639,404))
    im = np.full((480,640,3), 125, np.uint8)
    if case == "dark_tyre":
        im[350:392, 378:440] = 30
    if case == "body":
        im[350:392, 378:440] = (65,65,184)
    if case == "near_center":
        car.box = (325,237,639,404)
    ids = np.arange(15,24 if case != "no_dash" else 18)
    samples = (ids,lane.center(model.detector.forward[ids])+1.75,np.full(len(ids),40.))
    model.detector.candidates = lambda frame:samples
    road = np.ones((480,640),np.float32)
    masked = road.copy()
    masked[237:405,379:] = 0.
    if case == "no_road":
        road[381,390] = 0.
    zone = np.zeros_like(road)
    zone[375:385,370:394] = 1.
    assert model._visible_pavement(im,zone,masked,road,[car]) == (case == "outside")


@pytest.mark.parametrize("case", ["pair", "no_prior", "one_core", "amber", "shifted", "red_veto"])
def test_dim_green_pair_must_match_both_bottom_apertures_after_red(case):
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    img = np.full((480,640,3), 50, np.uint8)
    lamps = [TrafficLamp((338,204,344,217), .6, relevant=True,
                         color="red" if case == "red_veto" else "yellow")]
    for x in (314,341):
        img[208:216,x-2] = (45,190,236)
        if x == 314 and case == "one_core":
            continue
        y = 212 if case == "shifted" else 214
        img[y,x] = (160,234,211)
        if case == "amber":
            img[211:213,x-1:x+2] = (100,245,255)
    heads = None if case == "no_prior" else ((314.5,209.5), (341.5,209.5))
    assert bool(_simulator_heads(img, lamps, heads)) == (case == "pair")
    if case == "pair":
        assert [lamp.color for lamp in lamps] == ["green","green"]


@pytest.mark.parametrize("case", ["passed", "no_entry", "no_zebra", "red", "distant", "late", "unconfirmed", "shifted_pair", "old_pair"])
def test_amber_after_entering_on_green_needs_near_zebra_and_high_pair(case):
    from ruralav.types import TrafficLamp, TrafficSignal
    model = MarkedLane(config.load_config(), CAM, VEH)
    model.crossing = case != "no_entry"
    image = np.full((480,640,3), 120, np.uint8)
    if case != "no_zebra":
        for row in range(340,410):
            image[row, (np.arange(640)*130/(row-240)) % 96 < 48] = 200
    if model._near_zebra(image):
        model.zebra_at = 0.
    y = 190 if case == "distant" else 130
    heads = [TrafficLamp((x,y,x+10,y+30), .7, color="yellow", relevant=True) for x in (290,385)]
    model.green_pair = (1. if case == "old_pair" else 1.9,
                        [(270 if case == "shifted_pair" else 295,164,28),(389,164,28)])
    state = "yellow" if case == "unconfirmed" else "green"
    signal = TrafficSignal(state=state, raw_state="red" if case == "red" else "yellow", lamps=heads)
    assert model._departing_on_yellow(signal, 8. if case == "late" else 2.) == (case == "passed")
    if case == "passed":
        signal.state = "yellow"
        signal.lamps = heads[:1]
        assert model._departing_on_yellow(signal, 2.05)
        signal.lamps[0].box = (290,210,298,228)
        assert not model._departing_on_yellow(signal, 2.06)
        signal.lamps = []
        assert not model._departing_on_yellow(signal, 6.2)
    signal.state = signal.raw_state = "red"
    assert not model._departing_on_yellow(signal, 2.1)


def test_distant_dull_print_keeps_illuminated_amber():
    from ruralav.perception.traffic_light import _small_amber_print
    img = np.full((480,640,3), 35, np.uint8)
    box = (285,217,290,230)
    img[218:229,286:289] = (44,119,155)
    assert _small_amber_print(img,box)
    img[222:225,286:289] = (62,233,255)
    assert not _small_amber_print(img,box)
    img[217:230,285:290] = (95, 132, 170)
    img[228, 287] = (120, 172, 225)
    assert _small_amber_print(img, box)
    img[223, 287] = (62, 233, 255)
    assert not _small_amber_print(img, box)


@pytest.mark.parametrize("case", ["padding", "lens", "white_center", "bright_edge", "small"])
def test_unlit_box_requires_dark_interior_and_no_bright_rim(case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    img = np.full((480, 640, 3), 32, np.uint8)
    box = (177, 194, 183 if case == "small" else 189, 211)
    img[194:211, 175:177] = (12, 156, 215)
    img[194:211, 188] = (61, 93, 140)
    if case == "lens":
        img[202, 183] = (25, 100, 128)
    elif case == "white_center":
        img[202, 183] = 241
    elif case == "bright_edge":
        img[202, 188] = (20, 180, 229)
    assert _unlit_amber_box(img, box) == (case == "padding")


@pytest.mark.parametrize("case", ["empty", "speckle", "edge", "wheel", "masked", "not_separated", "cut_in", "bike", "stale"])
def test_clipped_contact_still_checks_motion_path(case):
    from ruralav.perception.local_lane import LaneEstimate
    from ruralav.perception.obstacles import _box_in_parametric_corridor
    m = MarkedLane(config.load_config(), CAM, VEH)
    m.lane = LaneEstimate(True, "tracking", -.123, -.052, -.0144, 26, 8, .015, 8.5)
    image = np.full((480,640,3), 125, np.uint8)
    road = np.ones((240,320), np.float32)
    ob = Obstacle(40, "bicycle" if case == "bike" else "car", .95, (391,222,639,402))
    if case != "not_separated":
        m.separated.add(id(ob))
    if case == "wheel":
        image[384:392,448:457] = 25
    if case in ("speckle", "edge"):
        size = 2 if case == "speckle" else 4
        image[403-size:403, 471-size:471] = 25
    if case == "masked":
        road[196,225] = 0.
    if case == "stale":
        ob.observation_age_s = .2
    span = m.contact_span(ob, image, road)
    edge = 560 if case == "cut_in" else 465
    polygon = np.array([[210,420],[260,310],[390,310],[edge,420]])
    assert _box_in_parametric_corridor(polygon,391,639,402)
    assert _box_in_parametric_corridor(polygon,*span,402) == (case not in ("empty", "speckle"))
    assert ob.box == (391,222,639,402)


def test_clipped_horizontal_overhead_fragment_is_not_a_new_light():
    rec = TrafficLightRecognizer({"vehicle": {"carla_live_vision": True}}, 640, 480)
    img = np.full((480,640,3), 60, np.uint8)
    img[4:12,488:496] = (20,240,252)
    obs = Obstacle(1, "traffic light", .9, (479,1.35,514,16))
    assert not rec.update(img,[obs],.1).lamps[0].relevant


def test_overhead_glitch_requires_continuous_departure_and_vetoes_repeat():
    from ruralav.types import TrafficSignal
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate()
    signal = TrafficSignal(state="green", raw_state="red")
    m.overhead_at = 0.
    assert not m._through_lane(lane, signal, .1)
    m.crossing = True
    assert not m._through_lane(lane, signal, .1)
    m.previous = lane
    m.times = [.8, .9, 1.]
    assert m._through_lane(lane, signal, 1.1)
    assert not m._through_lane(lane, signal, 1.2)
    signal.state = "red"
    assert not m._through_lane(lane, signal, 1.3)


@pytest.mark.parametrize("case", ["rising", "level", "no_zebra", "single", "amber"])
def test_departure_can_track_pair_before_last_overhead_box_is_lost(case):
    from ruralav.types import TrafficLamp, TrafficSignal
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    m.crossing = m.straight_entry = m.locked = True
    m.times = [0., .1, .2]
    m.detector.estimate = lambda *a, **k: LaneEstimate()
    if case != "no_zebra":
        m.zebra_at = 0.
    for t, x, y in [(.3, 299, 168), (.4, 295, 168 if case == "level" else 161)]:
        heads = [TrafficLamp((u,y-27,u+9,y), .85, color="green", relevant=True)
                 for u in (x, 680-x)]
        color = "yellow" if t == .4 and case == "amber" else "green"
        for head in heads:
            head.color = color
        signal = TrafficSignal(state="green", raw_state=color,
                               lamps=heads[:1] if case == "single" else heads)
        m.update(road_image(),np.ones((480,640),np.float32),t,2.8,False,crossing_signal=signal)
    assert (m.overhead_at is not None) == (case in ("rising","amber"))


@pytest.mark.parametrize("case", ["pair", "lost", "gap", "shift", "usb"])
def test_slow_pair_needs_four_consecutive_current_observations(case):
    rec = TrafficLightRecognizer({"vehicle":{"carla_live_vision":case!="usb"}},640,480)
    for frame,t in enumerate((0.,.28,.56,1. if case=="gap" else .84)):
        img = np.full((480,640,3),60,np.uint8)
        dx = 12 if case == "shift" and frame == 2 else 0
        obs = [Obstacle(1,"traffic light",.8,(308+dx,190,314+dx,204))]
        for x in (311+dx,350+dx):
            img[190:204,x-2] = (45,190,235)
            img[200:202,x:x+2] = (170,252,205)
        result = rec.update(img, [] if case=="lost" and frame==2 else obs,t)
    assert (result.state == "green") == (case in ("pair", "usb"))


@pytest.mark.parametrize("case", ["established", "first", "late", "lost", "shifted"])
def test_current_dual_green_tolerates_jitter_only_after_confirmation(case):
    rec = TrafficLightRecognizer({"vehicle": {"carla_live_vision": True}}, 640, 480)
    image = np.full((480, 640, 3), 60, np.uint8)
    for x in (311, 350):
        image[190:204, x-2] = (45, 190, 235)
        image[200:202, x:x+2] = (170, 252, 205)
    obs = [Obstacle(1, "traffic light", .8, (308, 190, 314, 204))]
    for t in (0., .28, .56, .84):
        if case == "first" and t == 0.:
            continue
        rec.update(image, obs, t)
    if case == "shifted":
        image = np.roll(image, 11, axis=1)
        obs = [Obstacle(1, "traffic light", .8, (319, 190, 325, 204))]
    result = rec.update(image, [] if case == "lost" else obs, 1.26 if case == "late" else 1.207)
    assert (result.state == "green" and result.observation_age_s == 0.) == (case == "established")


@pytest.mark.parametrize("case", ["clean", "far_missing", "low_contrast", "jump", "curve", "crossing", "repeat"])
def test_two_distinct_dashes_are_required_for_short_near_measurement(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(),CAM,VEH)
    m.locked = m.straight_entry = True
    m.crossing = case == "crossing"
    m.previous = LaneEstimate(True, "split_dash" if case == "repeat" else "tracking",
                              offset_m=.2 if case == "jump" else 0.)
    indices = np.array([19,20,46,47])
    lateral = np.full(4,1.75)
    if case == "far_missing":
        lateral[-1] = 2.1
    m.detector.candidates = lambda frame: (indices,lateral,np.full(4,15. if case=="low_contrast" else 35.))
    lane = LaneEstimate(False,"one_side",quadratic=.003 if case=="curve" else 0.,
                        left_rows=32,right_rows=2,extent_m=10.,residual_m=.01)
    assert m._split_dash(road_image(),lane) == (case == "clean")


@pytest.mark.parametrize("case", ["empty", "tyre", "near_only", "encroaching", "body"])
def test_side_clearance_with_center_cover_requires_both_dashes(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate(True, "tracking", .13, .009, 0., 32, 12, .006, 10.)
    rows = np.arange(8) if case == "near_only" else np.r_[0:8,28:39]
    samples = (rows, lane.center(m.detector.forward[rows])+1.75, np.full(len(rows),40.))
    img = np.full((480,640,3),120,np.uint8)
    img[324:350,290:369] = 205
    if case in ("body","tyre"):
        img[357:384,430:477] = 20 if case=="tyre" else (104,30,65)
    ob = Obstacle(241,"car",.91,(390 if case=="encroaching" else 447,212,640,399))
    assert m._outside_stripe(ob,lane,samples,img) == (case=="empty")


@pytest.mark.parametrize("profile", [VISION, config.LIVE_VEHICLE_CONFIG])
@pytest.mark.parametrize("extent", [6.5, 6.75])
@pytest.mark.parametrize("case", ["confirmed", "unlocked", "fast", "jump", "one_side",
                                  "short", "noisy", "insufficient", "obscured"])
def test_short_bend_uses_only_measured_stations(profile, extent, case):
    from ruralav.perception.local_lane import LaneEstimate
    cfg = live.live_config(config.load_config(profile), {"speed_kmh": 10.})
    m = MarkedLane(cfg, CAM, VEH)
    m.locked = case != "unlocked"
    m.times = [0., .1]
    m.previous = LaneEstimate(True, "tracking", quadratic=.022, extent_m=8.)
    lane = LaneEstimate(False, "short_support", offset_m=.25 if case == "jump" else 0.,
                        quadratic=.022, left_rows=17 if case == "insufficient" else 18,
                        right_rows=6 if case == "one_side" else 7,
                        residual_m=.05 if case == "noisy" else .02,
                        extent_m=6.25 if case == "short" else extent)
    m.detector.estimate = lambda *a, **kw: lane
    road = np.ones((480, 640), np.float32)
    if case == "obscured":
        road[340, 320] = 0.
    g = m.update(road_image(), road, .2, 3.1 if case == "fast" else 2.8, False)
    if case == "confirmed":
        assert g.valid and m.lane.reason == "short_bend"
        assert g.target_x_m == g.lookahead_m == g.center_ground[:, 0].max() == extent
        assert g.target_y_m == pytest.approx(-lane.center(extent))
    else:
        assert g is None or not g.valid


@pytest.mark.parametrize("left,right,error,extent,accepted", [
    (18, 8, .024, 8., True), (8, 18, .024, 8., True),
    (17, 8, .024, 8., False), (18, 7, .024, 8., False),
    (18, 8, .025, 8., False), (18, 8, .024, 7.75, False)])
def test_paired_retry_evidence_thresholds(left, right, error, extent, accepted):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    m.locked = True
    m.times = [0., .1]
    m.previous = LaneEstimate(True, "tracking", quadratic=-.017, extent_m=8.)
    m.detector.estimate = lambda *a, **kw: LaneEstimate(reason="weak_anchor")
    m.detector._fit = lambda *a: LaneEstimate(True, "tracking", 0., 0., -.017,
                                              left, right, error, extent)
    g = m.update(road_image(), np.ones((480, 640)), .2, 2.8, False)
    assert bool(g.valid) == accepted
    assert (m.lane.reason == "paired_retry") == accepted


@pytest.mark.parametrize("case", ["clear", "tyre", "colour", "lost_road", "single", "stale",
                                  "pedestrian", "untracked", "cut_in", "entry", "red",
                                  "exit", "exit_expired", "exit_yellow", "exit_red", "exit_tyre"])
def test_crossing_rechecks_only_empty_car_corners(case):
    from ruralav.types import TrafficSignal, TrafficLamp
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(VISION), CAM, VEH)
    m.crossing = case != "entry"
    m.locked = m.straight_entry = True
    m.previous = LaneEstimate(True, "green_crossing" if m.crossing else "tracking", extent_m=7.)
    m.times = [0., .1]
    m.detector.estimate = lambda *a, **kw: LaneEstimate(False, "one_side", left_rows=24, extent_m=8.)
    lamps = [TrafficLamp((x, 180, x+6, 195), .7, relevant=True, color="green") for x in (300, 340)]
    signal = TrafficSignal(state="green", raw_state="green", lamps=lamps)
    if case == "single":
        lamps.pop()
    if case == "red":
        signal.state = signal.raw_state = "red"
    if case.startswith("exit"):
        signal.state = signal.raw_state = "red" if case == "exit_red" else "none"
        lamps.clear()
        m.overhead_at = -4.
        m.green_pair = (-3. if case == "exit_expired" else -2., [(288,126,42), (425,125,45)])
        if case == "exit_yellow":
            m.yellow_at = -.5
    ob = Obstacle(None if case == "untracked" else 7, "person" if case == "pedestrian" else "car",
                  .9, (380 if case == "cut_in" else 442, 210, 640, 404))
    if case == "stale":
        ob.observation_age_s = .12
    im = np.full((480, 640, 3), 120, np.uint8)
    raw = np.ones((480, 640), np.float32)
    if case in ("tyre", "colour", "exit_tyre"):
        im[381:388, 443:454] = 40 if case.endswith("tyre") else (130, 90, 100)
    if case == "lost_road":
        raw[394, 449] = 0.
    masked = raw.copy()
    masked[207:408, ob.box[0]-3:] = 0.
    g = m.update(im, masked, .2, 2.8, False, obstacles=[ob], road_pixels=raw, crossing_signal=signal)
    assert bool(g.valid) == (case in ("clear", "exit"))
    assert m.contact_span(ob, im, raw) == (ob.box[0], ob.box[2])


@pytest.mark.parametrize("case", ["rust", "wall", "core", "bright", "dim", "high_score", "arrow"])
def test_weak_simulator_texture_never_vetoes_compact_lenses(case):
    from ruralav.perception.traffic_light import _sim_red_texture
    im = np.full((480, 640, 3), 80, np.uint8)
    if case in ("wall", "arrow"):
        box = (242, 170, 256, 208)
        im[170:208:2, 242:256] = 50
    else:
        box = (125, 211, 132, 228)
        im[211:228, 125:132] = (99, 115, 164)
        if case == "core":
            im[215, 128] = 255
        if case == "bright":
            im[215, 128] = (60, 100, 239)
        if case == "dim":
            im[211:228, 125:132] = 70
            cv2.circle(im, (128, 215), 2, (20, 20, 142), -1)
    shape = "arrow" if case == "arrow" else "unknown"
    score = .62 if case == "high_score" else .31
    assert _sim_red_texture(im, box, shape, score) == (case in ("rust", "wall"))


@pytest.mark.parametrize("case", ["clear", "tyre", "one_dash", "no_road", "bike", "cut_in"])
def test_clipped_bend_requires_full_contact_clearance(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate(True, "tracking", -.133, -.073, -.0087, 30, 12, .011, 10.)
    im = np.full((480, 640, 3), 124, np.uint8)
    ob = Obstacle(3, "bicycle" if case == "bike" else "car", .9,
                  (348 if case == "cut_in" else 396, 205, 639, 440))
    road = np.ones((480, 640), np.float32)
    if case == "tyre":
        im[419:434, 437:460] = 32
    if case == "no_road":
        road[430, 416] = 0.
    rows = np.arange(6) if case == "one_dash" else np.r_[0:6, 26:35]
    samples = (rows, lane.center(m.detector.forward[rows])+1.75, np.full(len(rows), 40.))
    assert m._outside_stripe(ob, lane, samples, im, road) == (case == "clear")


@pytest.mark.parametrize("case", ["clear", "tyre", "short", "stale", "center", "no_road"])
def test_forward_flank_needs_two_independent_visible_dashes(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    lane = LaneEstimate(True, "tracking", .053, -.036, -.0144, 31, 8, .012, 9.75)
    ob = Obstacle(321, "car", .8, (342 if case == "center" else 388, 228, 640, 368))
    if case == "stale":
        ob.observation_age_s = .1
    im = np.full((480,640,3), 125, np.uint8)
    if case == "tyre":
        im[340:365, 388:420] = 20
    rows = np.arange(5,14) if case == "short" else np.r_[5:14,35:42]
    samples = (rows, lane.center(m.detector.forward[rows])+1.75, np.full(len(rows), 40.))
    road = None if case == "no_road" else np.ones((480,640))
    assert m._outside_stripe(ob, lane, samples, im, road) == (case == "clear")


def _approach_fixture(distance=4., color="red"):
    from ruralav.types import TrafficLamp, TrafficSignal
    from ruralav.perception.local_lane import LaneEstimate
    image = np.full((480, 640, 3), 122, np.uint8)
    for depth in (distance+.84, distance+2.84):
        row = round(CAM.cy+CAM.fy*CAM.height_m/depth)
        image[row-2:row+1] = 202
    lamps = [TrafficLamp((x, 185, x+6, 201), .8, color=color, relevant=True) for x in (300, 340)]
    signal = TrafficSignal(state=color, raw_state=color, lamps=lamps)
    lane = LaneEstimate(True, "tracking", left_rows=29, right_rows=9, residual_m=.013, extent_m=10.)
    return image, lane, signal


@pytest.mark.parametrize("distance", [1.9, 2.35, 3.5, 4., 6.5, 7.6])
def test_projected_distance_is_measured_from_bumper(distance):
    from ruralav.planning.visual_stop import transverse_bar
    image, _, _ = _approach_fixture(distance)
    stop = transverse_bar(image, CAM)
    assert stop.kind == "stop_line"
    assert stop.distance_m == pytest.approx(distance, abs=.12)
    assert stop.segment_px[1] == stop.row_v


@pytest.mark.parametrize("case", ["straight", "only_one_light", "old", "no_pair", "turn",
                                  "unknown", "gap", "reversed", "fast", "raw_conflict", "near"])
def test_red_needs_a_fresh_pair_and_continuous_bar(case):
    from ruralav.planning.visual_stop import VisualApproach
    from ruralav.planning.advisory import AdvisoryFSM
    image, lane, signal = _approach_fixture(2.1 if case == "near" else 4.)
    approach = VisualApproach()
    if case == "only_one_light":
        signal.lamps.pop()
    if case == "no_pair":
        signal.lamps.clear()
    if case == "raw_conflict":
        signal.raw_state = "green"
    if case == "unknown":
        signal.state = "unknown"
    signal.observation_age_s = .8 if case == "old" else 0.
    signal.turning = case == "turn"
    for t in (0., .7 if case == "gap" else -.1 if case == "reversed" else .15):
        approach.update(image, CAM, lane, signal, t, 3.5 if case == "fast" else 2.8, True, False)
        if t == 0.:
            assert not (approach.current and approach.current.approach)
    assert bool(approach.current and approach.current.approach) == (case == "straight")
    if approach.current:
        signal.stop = approach.current
        for profile in (VISION, config.LIVE_VEHICLE_CONFIG):
            fsm = AdvisoryFSM(config.load_config(profile))
            state, _ = fsm._signal(signal, 1.2, True, True, verified_path=True)
            # The painted-lane visual stop rule is shared by the real camera
            # and CARLA camera profiles. Sensor-specific image filtering may
            # differ, but a confirmed stop approach must map to the same advice.
            assert state == ("SLOW" if case == "straight" else "WAIT")


def test_stopped_bar_cannot_be_replaced_by_zebra_or_distant_stripe():
    from ruralav.planning.visual_stop import VisualApproach
    tracker = VisualApproach()
    for i, dist in enumerate((3.3, 3., 2.4, 1.9, 4., 4., 9., 9.)):
        image, lane, signal = _approach_fixture(dist)
        tracker.update(image, CAM, lane, signal, i*.2, 2.8, True, False)
        assert bool(tracker.current and tracker.current.approach) == (i == 1)
    tracker.update(np.zeros_like(image), CAM, lane, signal, 1.6, 2.8, True, False)
    assert tracker.current is None and tracker.stopped


@pytest.mark.parametrize("case", ["clear", "occlusion", "green_stale", "red", "single", "no_bar", "turn"])
def test_green_after_stopping_needs_current_road_and_lights(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(VISION), CAM, VEH)
    image, lane, red = _approach_fixture(2.)
    green = _approach_fixture(2., "green")[2]
    road = np.ones((480, 640), np.float32)
    m.detector.estimate = lambda *a, **kw: lane
    for i in range(7):
        g = m.update(image, road, .15*i, 2.8, False, crossing_signal=red)
    assert g.valid and m.approach.stopped and not m.crossing
    m.detector.estimate = lambda *a, **kw: LaneEstimate(reason="short_support")
    if case == "occlusion":
        road[340, 320] = 0
    if case == "green_stale":
        green.observation_age_s = .75
    if case == "single":
        green.lamps.pop()
    if case == "turn":
        green.turning = True
    if case == "no_bar":
        image.fill(115)
    for i in range(7, 11):
        g = m.update(image, road, .15*i, 2.8, False, crossing_signal=red if case == "red" else green)
    assert m.crossing == (case == "clear")
    if case == "occlusion":
        assert not g.valid
        road[:] = 1.
        for i in range(11, 17):
            g = m.update(image, road, .15*i, 2.8, False, crossing_signal=green)
        assert m.crossing and g.valid


@pytest.mark.parametrize("case", ["clear", "blocked", "missing", "changed", "expired", "none"])
def test_unknown_red_at_stop_does_not_turn_zebra_into_bend(case):
    from ruralav.perception.local_lane import LaneEstimate
    from ruralav.planning.advisory import AdvisoryFSM
    cfg = config.load_config(VISION)
    m = MarkedLane(cfg, CAM, VEH)
    image, lane, red = _approach_fixture(2.2)
    road = np.ones((480, 640), np.float32)
    m.detector.estimate = lambda *a, **kw: lane
    for i in range(7):
        m.update(image, road, .15*i, 2.8, False, crossing_signal=red)
    assert m.approach.stopped and m.straight_entry
    lane = LaneEstimate(True, "tracking", quadratic=-.011, extent_m=7., left_rows=13, right_rows=5)
    red.state = "none" if case == "none" else "unknown"
    if case == "missing":
        image.fill(120)
    if case == "changed":
        image = _approach_fixture(4.)[0]
    if case == "blocked":
        road[340, 320] = 0.
    t = 1.6 if case == "expired" else 1.445
    for i in range(3):
        g = m.update(image, road, t+i*.18, 2.8, False, crossing_signal=red)
        assert not m.crossing
        if case in ("none", "expired", "missing", "changed"):
            assert m.approach.current is None
            continue
        assert m.straight_entry and not m.approach.current.approach
        red.stop = m.approach.current
        assert AdvisoryFSM(cfg)._signal(red, 2.8, True, True)[0] == "WAIT"
        if case == "blocked":
            assert not g.valid
    if case == "clear":
        red.state = "red"
        m.update(image, road, t+.54, 2.8, False, crossing_signal=red)
        green = _approach_fixture(2.2, "green")[2]
        g = m.update(image, road, t+.72, 2.8, False, crossing_signal=green)
        assert g.valid and m.crossing


@pytest.mark.parametrize("case", ["white", "housing", "rim", "core", "strong", "round"])
def test_white_placard_requires_no_red_lens_or_dark_housing(case):
    from ruralav.perception.traffic_light import _sim_red_texture
    im = np.full((480, 640, 3), 55, np.uint8)
    im[181:192, 337:346] = (223, 231, 235)
    if case == "housing":
        im[183:189, 339:341] = 50
    if case in ("rim", "core"):
        im[183, 337 if case == "rim" else 341] = (90, 170, 251)
    assert _sim_red_texture(im, (337, 181, 346, 192), "round" if case == "round" else "unknown",
                            .5 if case == "strong" else .22) == (case == "white")


@pytest.mark.parametrize("case", ["white_board", "red", "housing", "strong"])
def test_weak_pale_banner_has_no_emitting_red_aperture(case):
    from ruralav.perception.traffic_light import _sim_red_texture
    image = np.full((480, 640, 3), (171, 181, 202), np.uint8)
    if case == "red":
        image[192:195, 249:252] = (60, 70, 240)
    if case == "housing":
        image[202:206, 249:252] = 60
    excluded = _sim_red_texture(image, (246, 191, 255, 211), "arrow", .65 if case == "strong" else .23)
    assert excluded == (case == "white_board")


@pytest.mark.parametrize("case", ["side", "live", "in_path", "both", "lead", "lost_evidence", "stale"])
def test_stop_target_never_skips_a_real_lead_for_the_neighbour(case):
    from ruralav.planning.visual_stop import VisualStop
    image, lane, red = _approach_fixture()
    profile = config.LIVE_VEHICLE_CONFIG if case == "live" else VISION
    cfg = config.load_config(profile)
    m = MarkedLane(cfg, CAM, VEH)
    m.locked = m.straight_entry = True
    m.lane = lane
    m.approach.current = VisualStop("none", approach=True)
    side = Obstacle(7, "car", .9, (495, 260, 639, 370),
                    distance_forward_m=.7, distance_lateral_m=-1.2, distance_m=1.39,
                    in_corridor=case == "in_path", observation_age_s=.2 if case == "stale" else 0.)
    lead = Obstacle(8, "car", .9, (280, 218, 360, 338),
                    distance_forward_m=3., distance_lateral_m=0., distance_m=3.)
    obs = [lead] if case == "lead" else [side, lead] if case == "both" else [side]
    road = None if case == "lost_evidence" else np.ones((480, 640))
    outside = m.beside_approach(image, road, obs)
    detector = TrafficLightRecognizer(cfg, 640, 480)
    detector.locate_stop(red, image, None, obs, 1., ("car",), outside_lane=outside)
    assert red.stop.kind == ("none" if case in ("side", "live") else "lead_vehicle")
    if case in ("both", "lead"):
        assert "#8" in red.stop.note


@pytest.mark.parametrize("case", ["red", "green", "missing", "shifted", "one", "blank", "housing", "amber"])
def test_simulator_missing_boxes_recheck_both_lenses_in_current_image(case):
    from ruralav.perception.traffic_light import _simulator_heads
    im = np.full((480, 640, 3), 50, np.uint8)
    lamps = []
    old = None if case == "missing" else ((314.5, 209.5), (341.5, 209.5))
    for x in (314, 341):
        if case == "shifted":
            x += 7
        if case != "housing":
            im[208:216, x-2] = (45, 190, 236)
        if case == "blank" or (x == 314 and case == "one"):
            continue
        if case == "red":
            im[209, x] = (90, 173, 251)
        else:
            im[214, x] = (170, 252, 207)
        if case == "amber":
            im[211:213, x-1:x+2] = (80, 238, 255)
    assert bool(_simulator_heads(im, lamps, old)) == (case in ("red", "green"))
    if case in ("red", "green"):
        assert [lamp.color for lamp in lamps] == [case]*2


@pytest.mark.parametrize("case", ["dark", "amber", "missing", "red"])
def test_green_pair_checks_middle_aperture_between_observed_cores(case):
    from ruralav.perception.traffic_light import _simulator_heads
    image = np.full((480, 640, 3), 55, np.uint8)
    for x in (312, 338):
        image[210:218, x-2] = (10, 201, 241)
        image[215, x-1:x+2] = (10, 201, 241)
        image[216, x-1:x+1] = (170, 253, 210)
    if case == "amber":
        image[214, 337:340] = (50, 228, 251)
    if case == "missing":
        image[216, 337:340] = 50
    if case == "red":
        image[211:214, 337:340] = (90, 175, 252)
    lamps = []
    _simulator_heads(image, lamps, ((312., 211.5), (338., 212.)))
    assert sum(l.color == "green" for l in lamps) == (2 if case == "dark" else 0)


@pytest.mark.parametrize("case", ["stable", "gap", "near", "single", "old", "one_side"])
def test_first_distant_bar_keeps_only_a_continuous_confirmed_approach(case):
    from ruralav.planning.visual_stop import VisualApproach
    image, lane, signal = _approach_fixture(2.2 if case == "near" else 9.)
    observe = VisualApproach()
    observe.update(np.zeros_like(image), CAM, lane, signal, .1, 2.8, True, False)
    assert observe.current.kind == "none" and observe.current.approach
    if case == "single":
        signal.lamps.pop()
    if case == "old":
        signal.observation_age_s = .6
    if case == "one_side":
        lane = replace(lane, right_rows=2)
    observe.update(image, CAM, lane, signal, .9 if case == "gap" else .3, 2.8, True, False)
    assert observe.current.kind == "stop_line"
    assert observe.current.approach == (case == "stable")


@pytest.mark.parametrize("distance,approach,keep_bar", [
    (13.8, False, True), (0., False, False), (3., False, False),
    (np.nan, False, False), (13.8, True, False)])
def test_hold_displays_nearer_line_without_allowing_queue_approach(distance, approach, keep_bar):
    from ruralav.planning.visual_stop import VisualStop
    from ruralav.types import StopTarget
    bar = VisualStop("stop_line", 2.3, approach=approach)
    lead = StopTarget("lead_vehicle", distance)
    assert bar.reconcile(lead, CAM) is (bar if keep_bar else lead)


@pytest.mark.parametrize("kind,row,reached", [
    ("stop_line", 275., False), ("stop_line", 275., True),
    ("crosswalk", 275., False), ("lead_vehicle", 275., False),
    ("stop_line", 335., False), ("stop_line", np.nan, False)])
def test_known_stop_evidence_cannot_be_displaced_by_a_far_approach(kind, row, reached):
    from ruralav.planning.visual_stop import VisualStop
    from ruralav.types import StopTarget
    pending = VisualStop("none", approach=True)
    other = StopTarget(kind, 5.2, row_v=row, reached=reached)
    # The lamp pair cannot turn a possibly cached 5.2 m target into a 9.5 m one.
    assert pending.reconcile(other, CAM) is other


@pytest.mark.parametrize("case", ["yellow_side", "red_side", "central_yellow", "no_pair"])
def test_side_cabinet_cannot_override_a_verified_red_pair(case):
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    image = np.full((480, 640, 3), 50, np.uint8)
    for x in (310, 345):
        image[201:203, x] = (91, 168, 250)
        image[208, x-2] = (10, 201, 241)
        image[211, x-2] = (10, 201, 241)
    off = 325 if case == "central_yellow" else 475
    other = TrafficLamp((off, 181, off+9, 204), .54, relevant=True,
                        color="red" if case=="red_side" else "yellow")
    lamps = [TrafficLamp((307, 200, 313, 211), .55, relevant=True, color="red"), other]
    if case == "no_pair":
        image[:, 342:349] = 50
    _simulator_heads(image, lamps)
    assert other.relevant == (case != "yellow_side")


@pytest.mark.parametrize("case", ["dark", "lit", "edge", "strong", "arrow"])
def test_tiny_dark_panel_excludes_only_a_weak_box_with_no_red(case):
    from ruralav.perception.traffic_light import _sim_red_texture
    image = np.full((480, 640, 3), 55, np.uint8)
    if case == "lit":
        image[204, 311] = (40, 60, 201)
    if case == "edge":
        image[203, 310] = (41, 50, 130)
    image[204, 308] = (40, 50, 200)
    assert _sim_red_texture(image, (310, 202, 315, 213),
                            "arrow" if case == "arrow" else "unknown",
                            .65 if case == "strong" else .24) == (case == "dark")


@pytest.mark.parametrize("case", ["tracked", "no_pair", "no_anchor", "lost", "weak_both",
                                  "pale", "casing", "dark_red", "glint", "white"])
def test_dim_upper_lens_requires_the_other_red_core(case):
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    image = np.full((480, 640, 3), 50, np.uint8)
    for col in (312, 338):
        image[210:218, col-1] = (9, 207, 240)
    if case != "lost":
        image[211, 312] = (129, 191, 245)
    if case == "pale":
        image[211, 312] = (170, 201, 255)
    if case == "casing":
        image[211, 312] = (10, 201, 245)
    if case == "dark_red":
        image[211, 312] = (87, 173, 243)
    if case == "glint":
        image[211, 312] = (189, 212, 255)
    if case == "white":
        image[211, 312] = (211, 223, 255)
    image[211, 338] = (129, 191, 245) if case == "weak_both" else (93, 175, 247)
    prior = None if case == "no_pair" else [(312.5, 211.5), (337.5, 211.5)]
    lamps = [] if case == "no_anchor" else [TrafficLamp((310, 210, 314, 217), .5, relevant=True)]
    assert bool(_simulator_heads(image, lamps, prior)) == (
        case in ("tracked", "no_anchor", "pale", "dark_red", "glint"))


@pytest.mark.parametrize("color,shape,score,ok", [
    ("red", "unknown", .3, True), ("green", "unknown", .3, False),
    ("red", "unknown", .5, False), ("red", "round", .3, False),
    ("red", "arrow_up", .3, False)])
def test_extra_red_patch_never_grants_green_release(color, shape, score, ok):
    from ruralav.planning.visual_stop import front_pair
    from ruralav.types import TrafficLamp
    _, _, signal = _approach_fixture(color=color)
    for lamp in signal.lamps:
        lamp.shape = "round"
    signal.lamps.append(TrafficLamp((333, 204, 338, 215), score, color=color, shape=shape, relevant=True))
    assert front_pair(signal, CAM, color) == ok


def test_adjacent_red_cannot_steal_a_tracked_head():
    from ruralav.perception.traffic_light import _simulator_heads
    from ruralav.types import TrafficLamp
    image = np.full((480, 640, 3), 55, np.uint8)
    lamps = []
    for x in [250, 310, 350]:
        image[194:211, x-2] = (10, 201, 241)
        image[195:197, x] = (95, 171, 255)
        lamps.append(TrafficLamp((x-3, 193, x+3, 209), .5, relevant=True, color="yellow"))
    pair = _simulator_heads(image, lamps, [(309.5, 196.), (350.5, 196.)])
    assert sorted(int(u) for u, v in pair) == [310, 350]


@pytest.mark.parametrize("case", ["edge", "bright", "amber", "strong", "center"])
def test_dark_simulator_box_with_bright_background_edge(case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    img = np.full((480, 640, 3), 55, np.uint8)
    img[215:228, 228] = 210
    if case == "bright":
        img[215, 228] = 250
    if case == "amber":
        img[221, 228] = (5, 174, 222)
    if case == "center":
        img[221, 225] = 139
    assert _unlit_amber_box(img, (222, 215, 229, 228), .6 if case == "strong" else .24) == (case == "edge")


@pytest.mark.parametrize("case", ["clear", "tyre", "miss", "short", "cut_in", "no_road", "untracked"])
def test_shifted_dashes_need_corrected_pavement_and_full_clearance(case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(VISION), CAM, VEH)
    lane = LaneEstimate(True, "tracking", -.202, -.053, -.01446, 25, 9, .011, 8.25)
    ob = Obstacle(None if case == "untracked" else 291, "car", .94,
                  (335 if case == "cut_in" else 398, 226, 640, 432))
    image = np.full((480, 640, 3), 128, np.uint8)
    road = np.ones((480, 640), np.float32)
    if case == "tyre":
        image[410:430, 420:430] = 25
    if case == "no_road":
        road[420, 420] = 0.
    idx = np.r_[5:14,35:42]
    if case == "miss":
        idx = idx[:9]
    if case == "short":
        idx = idx[:-1]
    samples = idx, lane.center(m.detector.forward[idx])+1.75, np.full(len(idx), 40.)
    assert m._outside_stripe(ob, lane, samples, image, road) == (case == "clear")


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("case", ["clear", "missing", "tyre", "short", "low", "cut_in",
                                  "untracked", "stale", "weak", "held", "edge", "unlocked"])
def test_clipped_car_at_nearest_station_needs_full_visible_clearance(side, trailing, case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    m.locked = case != "unlocked"
    m.straight_entry = True
    m.boundary_hold = case == "held"
    m.times = [.1, .2]
    lane = LaneEstimate(True, "tracking", side*.13, side*.01, 0., 32, 9, .01, 10.,
                        left_continuous_m=7.75, right_continuous_m=2.)
    if case == "weak":
        lane = replace(lane, right_continuous_m=.75)
    if side < 0:
        lane = replace(lane, left_rows=9, right_rows=32,
                       left_continuous_m=lane.right_continuous_m, right_continuous_m=7.75)
    delta = 96 if case == "cut_in" else 128
    x, u = (320+delta, 640) if side == 1 else (0, 320-delta)
    ob = Obstacle(None if case == "untracked" else 81, "car", .6 if case == "low" else .94,
                  (x, 227, u, 407 if case == "edge" else 392))
    if case == "stale":
        ob.observation_age_s = .1
    image = np.full((480, 640, 3), 130, np.uint8)
    road = np.ones((480, 640), np.float32)
    col = 320+side*162
    if case == "missing":
        road[385, col] = 0.
    if case == "tyre":
        image[370:390, col-8:col+8] = 35
    idx = np.arange(15, 22 if case == "short" else 24)
    if trailing:
        idx = np.r_[0, idx]
    samples = idx, lane.center(m.detector.forward[idx])+side*1.75, np.full(len(idx), 45.)
    assert bool(m._outside_stripe(ob, lane, samples, image, road)) == (case == "clear")


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "tyre", "missing", "overlap", "crosswalk", "closing",
                                  "stale", "cut_in", "intervening", "short", "weak", "in_lane"])
def test_dashed_corner_rechecks_exact_pavement_without_narrowing_the_car(monkeypatch, side, case):
    from ruralav.perception.local_lane import LaneEstimate
    m = MarkedLane(config.load_config(), CAM, VEH)
    m.locked = m.straight_entry = True
    m.crosswalk = case == "crosswalk"
    m.times = [.1, .2]
    near, far = (2.25, 7.75) if side < 0 else (7.75, 2.25)
    nl, nr = (11, 32) if side < 0 else (32, 11)
    lane = m.lane = LaneEstimate(True, "tracking", .12*side, 0., 0., nl, nr, .03, 10., near, far)
    rows = np.r_[0, 22:29] if case == "short" else np.r_[0, 22:31]
    if case == "intervening":
        rows = np.r_[0, 2, rows[1:]]
    samples = rows, lane.center(m.detector.forward[rows])+side*1.75, np.full(len(rows), 45.)
    monkeypatch.setattr(m.detector, "candidates", lambda image: samples)
    edge = 96 if case == "cut_in" else 128
    left, right = (320+edge, 640) if side > 0 else (0, 320-edge)
    ob = Obstacle(19, "car", .72 if case == "weak" else .95, (left, 209, right, 388))
    ob.ttc_s = 1. if case == "closing" else float("inf")
    ob.in_corridor = case == "in_lane"
    ob.observation_age_s = .12 if case == "stale" else 0.
    image = np.full((480, 640, 3), 130, np.uint8)
    # White cover in the centre, far outside the actual box overlap.
    image[380:430, 258:382] = 222
    road = np.ones(image.shape[:2], np.float32)
    x = 320+side*130
    if case == "tyre":
        image[377:389, x-6:x+7] = 24
    if case == "missing":
        road[386, x] = 0.
    m.separated = {id(ob)}
    m.separated_band = np.zeros_like(road, bool)
    m.separated_band[378:392, 178:463] = True
    obs = [ob]
    if case == "overlap":
        obs.append(Obstacle(45, "person", .95, (x-6, 322, x+5, 391)))
    contacts, mask = m.verified_corners(image, road, obs)
    assert contacts[id(ob)] == (left, right)
    assert bool(mask is not None and mask[386, x]) == (case == "clear")
    if mask is not None:
        assert not mask[~m.separated_band].any()
