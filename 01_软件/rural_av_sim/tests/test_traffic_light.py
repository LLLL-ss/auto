"""信号灯识别、停车位置、停车等待与紧急停车建议。图像为合成图，只检验规则本身。"""
import math

import cv2
import pytest
import numpy as np

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.traffic_light import (TrafficLightRecognizer, classify_lamp, find_stop_marking, frame_state,
                                              split_lights)
from ruralav.planning.advisory import AdvisoryFSM, stop_place_text
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficLamp, TrafficSignal

W, H = 1280, 720
RED, GREEN, YELLOW = (40, 40, 255), (80, 255, 60), (40, 220, 255)


def housing(color, shape="round", at=(600, 150)):
    """Dark frame with a horizontal three-lamp housing whose first lamp is lit."""
    img = np.full((H, W, 3), 90, np.uint8)
    x, y = at
    cv2.rectangle(img, (x, y), (x+96, y+32), (20, 20, 20), -1)
    cx, cy = x+16, y+16
    if shape == "round":
        cv2.circle(img, (cx, cy), 12, color, -1)
    else:                                              # left arrow: head on the left, thin shaft to the right
        head = np.array([[cx-12, cy], [cx-1, cy-11], [cx-1, cy+11]])
        cv2.fillPoly(img, [head], color)
        cv2.rectangle(img, (cx-1, cy-3), (cx+12, cy+3), color, -1)
    return img, (x, y, x+96, y+32)


def light(box, score=.6):
    return Obstacle(None, "traffic light", score, tuple(float(v) for v in box))


def camera():
    return CameraModel(W, H, 1000., 1000., W/2, H/2, pitch=0., yaw=0., height_m=1.4, calibrated=True)


def road_image(cam, stop_line_m=None, crossing_m=None, lane_lines=False, strips_m=None):
    """Grey road below the horizon with markings painted through the camera model."""
    img = np.full((H, W, 3), 95, np.uint8)

    def paint(x0, x1, y0, y1):
        u, v = cam.ground_to_image([x0, x0, x1, x1], [y0, y1, y1, y0])
        cv2.fillPoly(img, [np.rint(np.stack([u, v], 1)).astype(np.int32)], (235, 235, 235))

    if lane_lines:
        for y in (-1.6, 1.6):
            paint(3., 40., y-.075, y+.075)
        paint(6., 12., -.1, .1)                         # arrow shaft in the lane
    if stop_line_m is not None:
        paint(stop_line_m, stop_line_m+.3, -4., 4.)
    if crossing_m is not None:
        for k in range(-5, 5):
            paint(crossing_m, crossing_m+4., k*1.0, k*1.0+.42)
    if strips_m is not None:
        for k in range(4):
            paint(strips_m+k*.6, strips_m+k*.6+.15, -4., 4.)
    return img


def test_lamp_colour_and_shape():
    for color, name in ((RED, "red"), (GREEN, "green"), (YELLOW, "yellow")):
        img, box = housing(color)
        got, shape, size = classify_lamp(img, box)
        assert (got, shape) == (name, "round") and size >= 20
    img, box = housing(RED, "arrow")
    color, shape, _ = classify_lamp(img, box)
    assert color == "red" and shape.startswith("arrow")        # not a disc: never decides going straight on its own
    img, box = housing((30, 30, 30))
    assert classify_lamp(img, box)[0] == "off"
    # A yellow warning sign reported by the detector as a light: the whole box is yellow, no lamp.
    sign = np.full((H, W, 3), 90, np.uint8)
    cv2.rectangle(sign, (500, 60), (525, 110), (40, 200, 230), -1)
    cv2.putText(sign, "!", (506, 95), 0, .8, (0, 0, 0), 2)
    assert classify_lamp(sign, (500, 60, 525, 110))[0] == "off"


def test_small_bright_red_orange_core_overrules_yellow_housing_chroma():
    image = np.full((H, W, 3), 75, np.uint8)
    box = (299., 215., 302., 223.)
    x1, y1, x2, y2 = map(int, box)
    image[y1:y2, x1:x2] = (30, 110, 140)
    image[218, 300] = (89, 169, 252)

    assert classify_lamp(image, box)[0] == "red"

    image[218, 300] = (40, 182, 225)
    assert classify_lamp(image, box)[0] == "yellow"


def test_straight_lamp_decides_when_arrows_differ():
    lamp = lambda color, shape: TrafficLamp((0, 0, 1, 1), .9, color, shape, True, 20.)
    assert frame_state([lamp("green", "round"), lamp("red", "arrow_left")])[0] == "green"
    assert frame_state([lamp("red", "arrow_left"), lamp("red", "arrow_right")])[0] == "red"
    # This junction's arrows are known to be separate turn signals: they say nothing about going straight.
    assert frame_state([lamp("red", "arrow_left")], arrows_separate=True)[0] == "unknown"
    assert frame_state([lamp("red", "digits")])[0] == "unknown"
    assert frame_state([])[0] == "none"


def test_light_boxes_are_not_obstacles():
    car = Obstacle(1, "car", .9, (0, 0, 10, 10))
    rest, lights = split_lights([car, light((1, 1, 5, 5))])
    assert rest == [car] and len(lights) == 1


def test_red_needs_several_frames_then_holds_and_turning_ignores():
    cfg = load_config(None)
    rec = TrafficLightRecognizer(cfg, W, H)
    img, box = housing(RED)
    states = [rec.update(img, [light(box)], i/16., 0., 1000.).state for i in range(6)]
    assert states[0] == "none" and states[-1] == "red"
    blank = np.full((H, W, 3), 90, np.uint8)
    assert rec.update(blank, [], 6/16., 0., 1000.).state == "red"            # short dropout: held
    for i in range(7, 7+40):
        last = rec.update(blank, [], i/16., 0., 1000.)
    assert last.state == "none"
    rec.reset()
    turning = [rec.update(img, [light(box)], i/16., 25., 1000.) for i in range(8)]
    assert turning[-1].state == "none" and turning[-1].turning
    # Low detector score or a housing at the side of the image is not this vehicle's signal.
    rec.reset()
    assert all(rec.update(img, [light(box, .1)], i/16., 0., 1000.).state == "none" for i in range(8))
    side, side_box = housing(RED, at=(30, 150))
    rec.reset()
    assert all(rec.update(side, [light(side_box)], i/16., 0., 1000.).state == "none" for i in range(8))


@pytest.mark.parametrize("crossing_m", [14., 8., 5.])
def test_red_light_stop_target_follows_the_visible_near_edge_of_a_zebra(crossing_m):
    camera = CameraModel(W, H, 1000., 1000., W/2, H/2, 0., 0., 1.4, True)
    recognizer = TrafficLightRecognizer(load_config(), W, H)
    image = road_image(camera, crossing_m=crossing_m)
    for frame in range(2):
        signal = TrafficSignal(state="red", raw_state="red")
        recognizer.locate_stop(signal, image, camera, [], frame*.2)
    assert signal.stop.kind == "crosswalk"
    assert signal.stop.distance_m == pytest.approx(crossing_m, abs=.6)


def test_stop_line_and_crosswalk_positions():
    cam = camera()
    target = find_stop_marking(road_image(cam, stop_line_m=12.), cam, [])
    assert target.kind == "stop_line" and abs(target.distance_m-12.) < .4
    target = find_stop_marking(road_image(cam, crossing_m=14.), cam, [])
    assert target.kind == "crosswalk" and abs(target.distance_m-14.) < .6
    target = find_stop_marking(road_image(cam, stop_line_m=10., crossing_m=12.5), cam, [])
    assert target.kind == "stop_line" and abs(target.distance_m-10.) < .4


def test_lane_lines_arrows_and_speed_strips_are_not_stop_markings():
    cam = camera()
    assert find_stop_marking(road_image(cam), cam, []) is None
    assert find_stop_marking(road_image(cam, lane_lines=True), cam, []) is None
    assert find_stop_marking(road_image(cam, strips_m=10.), cam, []) is None


def test_marking_outside_the_road_is_ignored_and_reached_is_flagged():
    cam = camera()
    img = road_image(cam, crossing_m=14.)
    mask = np.zeros((H//4, W//4), np.uint8)
    _, v = cam.ground_to_image([9.], [0.])
    mask[int(v[0])//4:] = 1                                  # road ends 9 m ahead
    assert find_stop_marking(img, cam, [], road_mask=mask) is None
    mask[:] = 1
    assert find_stop_marking(img, cam, [], road_mask=mask).kind == "crosswalk"
    near, _ = cam.image_to_ground([cam.cx], [H-1.])
    target = find_stop_marking(road_image(cam, crossing_m=float(near[0])-1.), cam, [])
    assert target.kind == "crosswalk" and target.reached
    assert "已到人行横道" in stop_place_text(target)


def test_stop_position_prefers_near_lead_vehicle_and_ignores_far_one():
    cfg = load_config(None)
    cam = camera()
    rec = TrafficLightRecognizer(cfg, W, H)
    img = road_image(cam)
    signal = TrafficSignal(state="red")
    lead = Obstacle(7, "car", .9, (560, 380, 720, 520), in_corridor=True,
                    distance_m=8., distance_forward_m=8., distance_lateral_m=.2)
    rec.locate_stop(signal, img, cam, [lead], 0., ("car",))
    assert signal.stop.kind == "lead_vehicle" and abs(signal.stop.distance_m-6.) < 1e-6
    rec.reset()
    far = Obstacle(8, "car", .9, (620, 365, 660, 395), distance_m=50., distance_forward_m=50., distance_lateral_m=0.)
    signal = TrafficSignal(state="red")
    rec.locate_stop(signal, img, cam, [far], 0., ("car",))
    assert signal.stop.kind == "none"
    signal = TrafficSignal(state="green")
    rec.locate_stop(signal, img, cam, [lead], 1., ("car",))
    assert signal.stop is None


def test_signal_queue_uses_current_lane_lead_and_ignores_side_vehicle():
    cfg = load_config(None)
    cam = camera()
    rec = TrafficLightRecognizer(cfg, W, H)
    img = road_image(cam)
    side = Obstacle(2, "car", .9, (740, 365, 790, 410), distance_m=.4,
                    distance_forward_m=.4, distance_lateral_m=1.2,
                    distance_source="metric3d", distance_status="partial", distance_confidence=.14)
    lead = Obstacle(1, "car", .9, (560, 380, 720, 520), in_corridor=True,
                    distance_m=8., distance_forward_m=8., distance_lateral_m=.2,
                    distance_source="ground_depth_fused", distance_status="measured", distance_confidence=.9)
    signal = TrafficSignal(state="red")

    rec.locate_stop(signal, img, cam, [side, lead], 0., ("car",))

    assert signal.stop.kind == "lead_vehicle"
    assert signal.stop.note.startswith("前车#1约 8.0 m")
    assert signal.stop.distance_m == pytest.approx(6.)


def fsm():
    return AdvisoryFSM(load_config(None))


def ok_road():
    return RoadGeometry(status="ok", confidence=.9)


def test_red_light_gives_wait_and_green_releases_at_once():
    f = fsm()
    red = TrafficSignal(state="red", raw_state="red", stop=StopTarget("stop_line", 9., note="横向白线"))
    adv = f.update(ok_road(), [], 0., True, signal=red, speed_mps=0.)
    assert adv.state == "WAIT" and "停车等待" in adv.reason and "停止线前" in adv.reason
    # A cached vote without a matching observation is not a green release.
    assert f.update(ok_road(), [], .03, True, signal=TrafficSignal(state="green"), speed_mps=0.).state == 'WAIT'
    adv = f.update(ok_road(), [], .06, True, signal=TrafficSignal(state="green", raw_state="green"), speed_mps=0.)
    assert adv.state == "CRUISE"


def test_red_far_ahead_slows_and_near_asks_to_stop_at_the_place():
    f = fsm()
    far = TrafficSignal(state="red", light_distance_m=120., stop=StopTarget("none"))
    adv = f.update(ok_road(), [], 0., True, signal=far, speed_mps=10.)
    assert adv.state == "SLOW" and "红灯" in adv.reason and "路口以外" in adv.reason
    near = TrafficSignal(state="red", stop=StopTarget("crosswalk", 12., note=""))
    adv = f.update(ok_road(), [], .06, True, signal=near, speed_mps=10.)
    assert adv.state == "WAIT" and "人行横道前" in adv.reason and "12.0 m" in adv.reason
    # A low road confidence does not hide the red light at equal severity.
    f = fsm()
    adv = f.update(RoadGeometry(status="low", confidence=.4), [], 0., True, signal=far, speed_mps=10.)
    assert adv.state == "SLOW" and "红灯" in adv.reason


def test_yellow_is_treated_as_stop_before_the_line():
    adv = fsm().update(ok_road(), [], 0., True, signal=TrafficSignal(state="yellow", stop=StopTarget("stop_line", 8.)),
                       speed_mps=5.)
    assert adv.state == "WAIT" and "未越过停止线应停车" in adv.reason


def test_rock_in_corridor_is_an_impassable_road():
    rock = Obstacle(3, "rock", .5, (500, 400, 700, 520), in_corridor=True, zone="near", distance_m=7.,
                    distance_forward_m=7., distance_lateral_m=0.)
    adv = fsm().update(ok_road(), [rock], 0., False, speed_mps=5.)
    assert adv.state == "STOP" and "无法直接通行" in adv.reason


def ahead(ttc=math.inf, lateral=0.):
    return Obstacle(5, "car", .9, (500, 300, 780, 600), distance_m=4., distance_forward_m=4.,
                    distance_lateral_m=lateral, ttc_s=ttc)


def test_object_ahead_without_corridor_waits_and_closing_stops():
    f = fsm()
    adv = f.update(ok_road(), [ahead()], 0., False, speed_mps=0., corridor_available=False)
    assert adv.state == "WAIT" and "前方让出后再起步" in adv.reason
    assert fsm().update(ok_road(), [ahead()], 0., False, speed_mps=0., corridor_available=True).state == "CRUISE"
    f = fsm()
    for i in range(12):
        adv = f.update(ok_road(), [ahead(ttc=1.5)], i/16., False, speed_mps=4., corridor_available=False)
    assert adv.state == "STOP" and "正在接近" in adv.reason


def test_crossing_vehicle_or_standing_ego_does_not_raise_stop():
    f = fsm()
    for i in range(12):                                # moves 0.3 m sideways per frame: crossing traffic
        adv = f.update(ok_road(), [ahead(ttc=1.5, lateral=-1.2+.3*i)], i/16., False, speed_mps=4.,
                       corridor_available=False)
        assert adv.state != "STOP"
    f = fsm()
    for i in range(40):                                # ego has been standing: a growing box is not ego closing in
        adv = f.update(ok_road(), [ahead(ttc=1.5)], i/16., False, speed_mps=0., corridor_available=False)
    assert adv.state == "WAIT"


def test_confirmed_flank_is_ignored_by_no_corridor_fallback_but_lead_is_not():
    flank = ahead(lateral=1.0)
    flank.lane_outside = True
    f = fsm()
    for i in range(8):
        adv = f.update(ok_road(), [flank], i / 16., False, speed_mps=0., corridor_available=False)
    assert adv.state == "CRUISE"

    lead = ahead(lateral=0.)
    lead.in_corridor = True
    lead.x_m = 1.0
    f = fsm()
    adv = f.update(ok_road(), [lead, flank], 0., True, speed_mps=0., corridor_available=False)
    assert adv.state == "STOP" and "汽车#5" in adv.reason


def test_edge_flank_is_ignored_without_lane_lock_but_central_box_still_waits():
    # A 640px live camera can deliver sparse analysis frames while the lane
    # detector is still confirming. A clipped side car must not become the
    # no-corridor startup blocker, while the same-size central car remains a
    # valid safety target.
    flank = Obstacle(74, "car", .9, (0., 300., 155., 600.),
                     distance_m=4., distance_forward_m=4., distance_lateral_m=1.0,
                     ttc_s=math.inf, edge_flank=True)
    f = fsm()
    adv = f.update(ok_road(), [flank], 0., False, speed_mps=0., corridor_available=False)
    assert adv.state == "CRUISE"

    lead = Obstacle(75, "car", .9, (245., 300., 395., 600.),
                    distance_m=4., distance_forward_m=4., distance_lateral_m=0.0,
                    ttc_s=math.inf)
    f = fsm()
    adv = f.update(ok_road(), [lead], 0., False, speed_mps=0., corridor_available=False)
    assert adv.state == "WAIT" and "前方让出后再起步" in adv.reason


def test_driving_blind_stops_but_standing_blind_does_not():
    bad = RoadGeometry(status="fail", reason="有效扫描行过少")
    f = fsm()
    for i in range(16*4):
        adv = f.update(bad, [], i/16., False, speed_mps=5., corridor_available=False)
    assert adv.state == "STOP" and "没有可用行驶走廊" in adv.reason
    f = fsm()
    for i in range(16*4):
        adv = f.update(bad, [], i/16., False, speed_mps=0., corridor_available=False)
    assert adv.state != "STOP"

# ---------------------------------------------------------------- v0.26.0: 红灯右转、前车旁可绕行
from ruralav.perception.passing import BypassFinder, HazardAssessor, object_size, side_clearance  # noqa: E402
from ruralav.perception.traffic_light import right_turn_state  # noqa: E402


def red_signal(right, stop=None, state="red", light_m=25.):
    return TrafficSignal(state=state, stop=stop or StopTarget("crosswalk", 6., note=""), right_turn=right,
                         light_distance_m=light_m)


def test_right_turn_state_from_red_lamp_shapes():
    lamp = lambda u, votes, v=200., size=16.: (u, v, size, votes)
    assert right_turn_state([lamp(600, ["round"]*8)]) == "allowed"                                    # round red only
    assert right_turn_state([lamp(600, ["round"]*8), lamp(700, ["arrow_right"]*8)]) == "prohibited"    # red right arrow
    assert right_turn_state([lamp(600, ["arrow_up"]*5+["arrow_left"]*3)]) == "allowed"                 # no arrow to the right
    assert right_turn_state([lamp(600, ["round"]*3)]) == "unknown"                                     # too few readings
    assert right_turn_state([lamp(600, ["arrow"]*8)]) == "unknown"                                     # direction not read
    # GB 14886 layout: left-turn arrows left of the round lamp, right-turn arrows right of it.
    unclear = ["arrow", "round", "arrow", "arrow", "round", "arrow", "arrow", "round"]        # a small left arrow on video
    assert right_turn_state([lamp(500, unclear), lamp(600, ["round"]*8)]) == "allowed"
    assert right_turn_state([lamp(600, ["round"]*8), lamp(700, unclear)]) == "unknown"
    # An unclear lamp on another pole (different height or size) is not placed by the round lamp.
    assert right_turn_state([lamp(500, unclear, v=320.), lamp(600, ["round"]*8)]) == "unknown"
    assert right_turn_state([lamp(500, unclear), lamp(600, ["round"]*8, size=40.)]) == "unknown"
    # Nor by a left arrow: the round lamp and the right arrow would both be to its right.
    assert right_turn_state([lamp(500, unclear), lamp(600, ["arrow_left"]*8)]) == "unknown"
    # A countdown display reads as digits, arrows and right arrows as the number changes: it is not a signal lamp.
    countdown = ["arrow", "digits", "arrow_right", "arrow", "digits", "arrow", "digits", "arrow"]
    assert right_turn_state([lamp(600, ["round"]*8), lamp(700, countdown)]) == "allowed"


def test_recognizer_reports_right_turn_for_round_red_and_red_right_arrow():
    cfg = load_config(None)
    rec = TrafficLightRecognizer(cfg, W, H)
    img, box = housing(RED)
    for i in range(8):
        signal = rec.update(img, [light(box)], i/16., 0., 1000.)
    assert signal.state == "red" and signal.right_turn == "allowed" and "右转让行后可通行" in signal.note
    # A red arrow pointing right: head on the right, thin shaft to the left.
    rec.reset()
    arrow, box = housing((30, 30, 30))
    cx, cy = box[0]+16, box[1]+16
    cv2.fillPoly(arrow, [np.array([[cx+12, cy], [cx+1, cy-11], [cx+1, cy+11]])], RED)
    cv2.rectangle(arrow, (cx-12, cy-2), (cx+1, cy+2), RED, -1)
    assert classify_lamp(arrow, box)[1] == "arrow_right"
    for i in range(8):
        signal = rec.update(arrow, [light(box)], i/16., 0., 1000.)
    assert signal.state == "red" and signal.right_turn == "prohibited" and "禁止右转" in signal.note
    rec.reset()
    green, box = housing(GREEN)
    for i in range(8):
        signal = rec.update(green, [light(box)], i/16., 0., 1000.)
    assert signal.state == "green" and signal.right_turn == ""


def test_red_wait_text_states_whether_right_turn_is_restricted():
    adv = fsm().update(ok_road(), [], 0., True, signal=red_signal("allowed"), speed_mps=0.)
    assert adv.state == "WAIT" and "右转不受此红灯限制" in adv.reason and "不妨碍被放行的车辆、行人" in adv.reason
    adv = fsm().update(ok_road(), [], 0., True, signal=red_signal("prohibited"), speed_mps=0.)
    assert adv.state == "WAIT" and "右转同样禁止" in adv.reason
    adv = fsm().update(ok_road(), [], 0., True, signal=red_signal("unknown"), speed_mps=0.)
    assert adv.state == "WAIT" and "确认没有右转箭头红灯" in adv.reason
    # Article 51(6): a right-turning vehicle waits in turn behind a same-lane vehicle waiting for the light.
    lead = StopTarget("lead_vehicle", 3., note="前车#1约 5.0 m，留 2 m 间距")
    adv = fsm().update(ok_road(), [], 0., True, signal=red_signal("allowed", lead), speed_mps=0.)
    assert "依次等候" in adv.reason
    yellow = fsm().update(ok_road(), [], 0., True, signal=red_signal("", state="yellow"), speed_mps=0.)
    assert "右转" not in yellow.reason


def drive(f, signal, yaw_rates, speed=6., start=0):
    adv = None
    for i, rate in enumerate(yaw_rates):
        adv = f.update(ok_road(), [], (start+i)/16., True, signal=signal, speed_mps=speed, yaw_rate_deg_s=rate)
    return adv


def test_turning_right_on_round_red_releases_the_wait_at_once():
    f = fsm()
    signal = red_signal("allowed", StopTarget("crosswalk", 0., note="", reached=True))
    assert drive(f, signal, [0.]*8).state == "WAIT"
    adv = drive(f, signal, [-8.]*12, start=8)                 # 6 degrees to the right in 0.75 s at the crossing
    assert adv.state == "SLOW" and "红灯右转" in adv.reason and "让行" in adv.reason
    # Heading swings back (it was a wobble or the turn is over): the red light counts again.
    assert drive(f, signal, [0.]*40, start=20).state == "WAIT"


def test_right_turn_is_not_released_for_red_right_arrow_left_turn_or_small_swing():
    crossing = StopTarget("crosswalk", 0., note="", reached=True)
    adv = drive(fsm(), red_signal("prohibited", crossing), [0.]*8+[-8.]*12)
    assert adv.state == "WAIT" and "禁止右转" in adv.reason
    assert drive(fsm(), red_signal("allowed", crossing), [0.]*8+[8.]*12).state == "WAIT"        # turning left
    assert drive(fsm(), red_signal("allowed", crossing), [0.]*8+[-3.5]*12).state == "WAIT"      # 2.6 degrees only
    # Stop position not located: the swing a lane change makes (6 degrees) is not taken for the turn.
    assert drive(fsm(), red_signal("allowed", StopTarget("none")), [0.]*8+[-8.]*12).state == "WAIT"
    assert drive(fsm(), red_signal("allowed", StopTarget("none")), [0.]*8+[-8.]*18).state == "SLOW"
    # Lights still far away (the road bends to the right on the approach), or their distance unknown: not the turn.
    assert "红灯右转" in drive(fsm(), red_signal("allowed", StopTarget("none")), [0.]*8+[-8.]*18).reason
    assert "红灯右转" not in drive(fsm(), red_signal("allowed", StopTarget("none"), light_m=70.), [0.]*8+[-8.]*18).reason
    assert "红灯右转" not in drive(fsm(), red_signal("allowed", StopTarget("none"), light_m=math.nan), [0.]*8+[-8.]*18).reason
    # A driver prompt cannot substitute for a confirmed permission to turn.
    adv = drive(fsm(), red_signal("unknown", crossing), [0.]*8+[-8.]*12)
    assert adv.state == "WAIT" and "右转" in adv.reason


def road_mask(cam, y_right=-2., y_left=6.):
    """Road between two lateral positions (left positive), as a quarter-resolution mask."""
    mask = np.zeros((H//4, W//4), np.uint8)
    vs, us = np.mgrid[0:H//4, 0:W//4]
    x, y = cam.image_to_ground(us.ravel()*4+2., vs.ravel()*4+2.)
    ok = np.isfinite(x) & (y >= y_right) & (y <= y_left)
    mask.ravel()[ok] = 1
    return mask


def parked(cam, forward=6., lateral=0., half=.9, track=5, cls="car", ttc=math.inf):
    """A vehicle seen from behind: box from its ground contact up 1.5 m."""
    u, v = cam.ground_to_image([forward, forward], [lateral+half, lateral-half])
    top = v[0]-1.5*cam.fy/forward
    return Obstacle(track, cls, .9, (float(u[0]), float(top), float(u[1]), float(v[0])), distance_m=forward,
                    distance_forward_m=forward, distance_lateral_m=lateral, ttc_s=ttc)


def test_free_lane_left_of_a_standing_vehicle_is_measured():
    cam = camera()
    car = parked(cam)
    width, band, reason = side_clearance(road_mask(cam), cam, car, [car], 1, (W, H))
    assert width is not None and 4. <= width <= 5.2 and band is not None        # road edge 6 m left, car edge 0.9 m
    # Road ends 1.5 m left of the car: not enough for a vehicle.
    width, _, reason = side_clearance(road_mask(cam, y_left=2.4), cam, car, [car], 1, (W, H))
    assert width is None and "空闲路面仅约" in reason
    # Another vehicle stands in the left lane beside the car.
    other = parked(cam, forward=8., lateral=2.8, track=6)
    assert side_clearance(road_mask(cam), cam, car, [car, other], 1, (W, H))[0] is None
    # A vehicle far ahead in the left lane does not take the space next to the car; an approaching one does.
    far = parked(cam, forward=30., lateral=2.8, track=7)
    assert side_clearance(road_mask(cam), cam, car, [car, far], 1, (W, H))[0] is not None
    oncoming = parked(cam, forward=30., lateral=2.8, track=8, ttc=3.)
    width, _, reason = side_clearance(road_mask(cam), cam, car, [car, oncoming], 1, (W, H))
    assert width is None and "正在接近" in reason


def test_bypass_needs_confirmation_over_time_and_only_uses_the_left_side():
    cfg = load_config(None)
    cam = camera()
    finder = BypassFinder(cfg, W, H)
    mask = road_mask(cam)
    for i in range(24):
        car = parked(cam)
        space = finder.update([car], mask, cam, i/16.)
        assert space.side == "left"
        assert space.confirmed == (i >= 16) and (car.pass_side == "left") == (i >= 16)
    # Free road only on the right of the vehicle: passing on the right is not offered.
    finder.reset()
    for i in range(24):
        car = parked(cam)
        space = finder.update([car], road_mask(cam, y_right=-6., y_left=1.2), cam, i/16.)
    assert space.side == "" and not space.confirmed and car.pass_side == ""
    # Nothing straight ahead and close: nothing to report.
    assert finder.update([parked(cam, forward=20.)], mask, cam, 2.) is None


def waiting(side="left", lateral=0., track=5):
    ob = ahead(lateral=lateral)
    ob.track_id, ob.pass_side, ob.pass_width_m = track, side, 4.5
    return ob


def test_standing_vehicle_with_free_road_beside_it_is_not_waited_for():
    f = fsm()
    for i in range(40):
        adv = f.update(ok_road(), [waiting()], i/16., False, speed_mps=0., corridor_available=False)
    assert adv.state == "PASS" and "不必等它让出" in adv.reason and "左后方无来车" in adv.reason and "4.5 m" in adv.reason
    # Without confirmed free road the old advice stays.
    f = fsm()
    for i in range(40):
        adv = f.update(ok_road(), [waiting(side="")], i/16., False, speed_mps=0., corridor_available=False)
    assert adv.state == "WAIT" and "前方让出后再起步" in adv.reason
    # A vehicle crossing in front is never passed around.
    f = fsm()
    for i in range(40):
        adv = f.update(ok_road(), [waiting(lateral=-1.2+.06*i)], i/16., False, speed_mps=0., corridor_available=False)
        assert adv.state != "PASS"
    # Standing with failed road recognition: the passing advice, not "road evidence insufficient".
    f = fsm()
    bad = RoadGeometry(status="fail", reason="有效扫描行过少")
    for i in range(40):
        adv = f.update(bad, [waiting()], i/16., False, speed_mps=0., corridor_available=False)
    assert adv.state == "PASS"


def test_red_light_still_waits_but_mentions_the_free_lane_beside_a_standing_lead():
    f = fsm()
    lead = StopTarget("lead_vehicle", 2., note="前车#5约 4.0 m，留 2 m 间距")
    for i in range(40):
        adv = f.update(ok_road(), [waiting()], i/16., False, signal=red_signal("unknown", lead), speed_mps=0.,
                       corridor_available=False)
    assert adv.state == "WAIT" and "红灯" in adv.reason and "可变道前行后在路口前依次停车" in adv.reason


def hazard_on_road(cam, forward=8., lateral=0., width=.5, height=.05, cls="object", track=900001):
    """A rock / object standing on the road: box from its foot line up to its top."""
    u, v = cam.ground_to_image([forward, forward], [lateral+width/2, lateral-width/2])
    # Top of a vertical object of that height: the ray that meets the ground at forward * h / (h - height).
    _, top = cam.ground_to_image([forward*cam.height_m/(cam.height_m-height)], [lateral])
    return Obstacle(track, cls, .5, (float(u[0]), float(top[0]), float(u[1]), float(v[0])), in_corridor=True,
                    zone="near", distance_m=forward, distance_forward_m=forward, distance_lateral_m=lateral)


def assess(cam, make, road, frames=6, others=()):
    assessor = HazardAssessor(load_config(), W, H)
    for i in range(frames):
        ob = make()
        assessor.update([ob, *others], road, cam, i/16)
    return ob


def test_object_size_from_the_box():
    cam = camera()
    width, height = object_size(cam, hazard_on_road(cam, width=.8, height=.4).box, (W, H))
    assert abs(width-.8) < .05 and abs(height-.4) < .05


def test_low_object_is_driven_over_slowly_not_stopped_for():
    cam = camera()
    ob = assess(cam, lambda: hazard_on_road(cam, width=1.2, height=.06), road_mask(cam, -3., 3.))
    assert ob.clear_kind == "low"
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=5.)
    assert adv.state == "SLOW" and "减速通过" in adv.reason


def test_small_rock_with_room_beside_it_is_passed_slowly():
    cam = camera()
    ob = assess(cam, lambda: hazard_on_road(cam, lateral=-.5, width=.4, height=.25, cls="rock"), road_mask(cam, -2., 4.))
    assert ob.clear_kind == "small" and ob.pass_side == "left" and ob.pass_width_m >= 2.4
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=5.)
    assert adv.state == "SLOW" and "稍向左避让通过" in adv.reason


def test_small_rock_on_a_narrow_road_is_still_not_stopped_for():
    cam = camera()
    ob = assess(cam, lambda: hazard_on_road(cam, width=.4, height=.25, cls="rock"), road_mask(cam, -1.8, 1.8))
    assert ob.clear_kind == "small" and ob.pass_side == ""
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=5.)
    assert adv.state == "SLOW" and "不必停车" in adv.reason


def test_big_rock_is_bypassed_on_the_wider_side():
    cam = camera()
    ob = assess(cam, lambda: hazard_on_road(cam, lateral=1., width=1.5, height=.8, cls="rock"), road_mask(cam, -4., 2.5))
    assert ob.clear_kind == "bypass" and ob.pass_side == "right"
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=5.)
    assert adv.state == "PASS" and "从右侧绕行" in adv.reason


def test_rock_filling_the_road_stops_and_first_sight_only_slows():
    cam = camera()
    road = road_mask(cam, -2., 2.)
    make = lambda: hazard_on_road(cam, width=1.6, height=.8, cls="rock")
    ob = assess(cam, make, road, frames=9)          # seen for 0.5 s: advisory.hazard.block_confirm_s
    assert ob.clear_kind == "blocked"
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=5.)
    assert adv.state == "STOP" and "两侧空闲路面都不够" in adv.reason
    first = assess(cam, make, road, frames=1)
    adv = fsm().update(ok_road(), [first], 0., False, speed_mps=5.)
    assert first.clear_kind == "pending" and adv.state == "SLOW" and "正在判断" in adv.reason


def test_rock_without_a_corridor_is_passed_or_stopped_for_never_waited_for():
    cam = camera()
    ob = assess(cam, lambda: hazard_on_road(cam, forward=5., width=1.5, height=.8, cls="rock"), road_mask(cam, -1., 5.))
    adv = fsm().update(ok_road(), [ob], 0., False, speed_mps=0., corridor_available=False)
    assert adv.state == "PASS" and "绕行" in adv.reason
    low = assess(cam, lambda: hazard_on_road(cam, forward=5., width=1., height=.05), road_mask(cam, -3., 3.))
    assert fsm().update(ok_road(), [low], 0., False, speed_mps=0., corridor_available=False).state == "SLOW"      # not WAIT


def test_overlapping_rock_boxes_are_one_obstacle_and_the_side_does_not_flip():
    cam = camera()
    road = road_mask(cam, -4., 4.)
    assessor = HazardAssessor(load_config(), W, H)
    sides = []
    for i in range(12):
        # The same boulder boxed twice; it drifts so that first the left, then the right side is the wider one.
        lateral = -.3+.05*i
        big = hazard_on_road(cam, lateral=lateral, width=1.2, height=.7, cls="rock", track=1)
        part = hazard_on_road(cam, lateral=lateral-.3, width=.5, height=.4, cls="rock", track=2)
        assessor.update([big, part], road, cam, i/16)
        sides.append(big.pass_side)
    assert big.clear_kind == "bypass" and set(sides[3:]) == {"left"}
