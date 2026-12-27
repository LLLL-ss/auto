"""Regressions shared by RGB camera, vehicle camera and simulator profiles."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ruralav import config, live
from ruralav.perception.side_opening import SideOpening
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM, can_approach_stop
from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
from ruralav.planning.visual_stop import VisualApproach, front_pair, transverse_bar
from ruralav.types import Obstacle, RoadGeometry, RoadGuidanceOutput, StopTarget, TrafficLamp, TrafficSignal
from test_marked_lane import CAM
from test_side_opening import OPENING, STRAIGHT
from test_traffic_light import camera, road_image


CARLA = Path(__file__).resolve().parents[3] / "CARLA"
PROFILES = (None, config.LIVE_VEHICLE_CONFIG, CARLA / "client_lane.yaml",
            CARLA / "client_vision.yaml", CARLA / "client_carla.yaml")


def profile(path):
    return live.live_config(config.load_config(path), {"speed_kmh": 9., "pipelined": False})


@pytest.mark.parametrize("mirrored", [False, True])
def test_disconnected_thin_pavement_strips_do_not_create_a_side_road(mirrored):
    # An isolated 3-pixel ledge above a normal sloping road edge.
    mask = OPENING.copy()
    mask[212:, :250] = STRAIGHT[212:, :250]
    mask[205:212, :250] = 0
    mask[208:211, :250] = 1
    if mirrored:
        mask = mask[:, ::-1]
    detector = SideOpening()
    guide = RoadGuidanceOutput(valid=True, source="motion_trend_guidance")
    assert [detector.update(mask, .4, n*.2, guide) for n in range(6)] == [""]*6


def test_clear_independent_road_is_not_hidden_by_the_preferred_painted_overlay():
    detector = SideOpening()
    painted = RoadGuidanceOutput(valid=True, source="painted_lane")
    road = RoadGuidanceOutput(valid=True, source="visible_road_guidance")
    for t in (0., .15, .30):
        detector.update(OPENING, .4, t, painted)
    assert detector.confirmed == "左"
    for i, observation in enumerate((road, replace(road, observation_age_s=.1),
                                     replace(road, partially_visible=True),
                                     replace(road, pavement_unverified=True), road, road, road)):
        side = detector.update(STRAIGHT, .4, .5+i*.15, painted, visible=observation)
        assert side == ("左" if i < 6 else "")


@pytest.mark.parametrize("path", PROFILES)
def test_banner_and_dark_facade_cannot_accumulate_yellow_votes(path):
    rec = TrafficLightRecognizer(profile(path), 640, 480)
    image = np.full((480, 640, 3), 50, np.uint8)
    boxes = [Obstacle(None, "traffic light", .29, bounds)
             for bounds in ((385, 141, 394, 170), (419, 180, 433, 204))]
    image[149:156, 383:385] = (20, 140, 160)  # outside the housing, within classifier padding
    image[181:183, 420:432] = (55, 125, 165)
    image[198:200, 421:431] = (60, 130, 155)
    for n in range(6):
        result = rec.update(image, boxes, .12*n)
    assert result.state == "none"
    for color, bgr in (("yellow", (5, 135, 175)), ("red", (0, 5, 220))):
        rec.reset()
        cv2.circle(image, (426, 192), 3, bgr, -1)
        for n in range(6):
            result = rec.update(image, boxes, .12*n)
        assert result.state == color


@pytest.mark.parametrize("path", PROFILES)
def test_striped_print_does_not_reenter_through_colour_fallback(path):
    rec = TrafficLightRecognizer(profile(path), 640, 480)
    image = np.full((480, 640, 3), 50, np.uint8)
    box = (300, 180, 314, 212)
    lamp = Obstacle(None, "traffic light", .69, box)
    image[180:212, 300:314] = (165, 155, 158)
    image[180:212, 302:307] = (60, 140, 185)
    image[181:183, 302:307] = (65, 182, 235)
    for i in range(6):
        result = rec.update(image, [lamp], i*.12)
        assert result.raw_state == result.state == "none"
    # A real luminous aperture on the same background still vetoes starting.
    cv2.circle(image, (307, 196), 3, (0, 200, 250), -1)
    for i in range(6, 12):
        result = rec.update(image, [lamp], i*.12)
    assert result.state == result.raw_state == "yellow"


@pytest.mark.parametrize("path", PROFILES)
def test_highlight_on_bright_amber_board_vs_an_isolated_lens(path):
    rec = TrafficLightRecognizer(profile(path), 640, 480)
    image = np.full((480, 640, 3), 55, np.uint8)
    box = (290, 155, 306, 191)
    lamp = Obstacle(None, "traffic light", .5, box)
    image[155:191, 290:306] = (60, 125, 165)
    image[155:191, 290:294] = (70, 155, 215)
    image[170:176, 295:300] = (70, 180, 228)
    assert rec.update(image, [lamp], 0.).raw_state == "none"
    image[155:191, 290:306] = (60, 125, 165)
    cv2.circle(image, (298, 173), 3, (0, 180, 225), -1)
    assert rec.update(image, [lamp], .1).raw_state == "yellow"


def test_continuous_bright_strip_is_not_a_compact_lens():
    from ruralav.perception.traffic_light import _distinct_amber_lens
    image = np.full((24, 20, 3), 95, np.uint8)
    image[6:14, 7:9] = (15, 195, 235)
    assert not _distinct_amber_lens(image, (6, 5, 10, 15))
    image[6:14, 7:9] = (45, 120, 150)
    image[9:11, 7:9] = (15, 195, 235)
    assert _distinct_amber_lens(image, (6, 5, 10, 15))


def test_logged_street_banner_does_not_block_a_straight_road():
    path = Path(__file__).resolve().parents[1] / "outputs/carla_check/rgb/live-sideopen_matrix_20261220_07"
    name = path / "0000013756.jpg"
    if not name.is_file():
        pytest.skip("Local street recording unavailable")
    image = cv2.imdecode(np.fromfile(name, np.uint8), cv2.IMREAD_COLOR)
    rec = TrafficLightRecognizer(profile(None), 640, 480)
    boxes = [Obstacle(None, "traffic light", .29, bounds)
             for bounds in ((385, 141, 394, 170), (419, 180, 433, 204))]
    for n in range(6):
        result = rec.update(image, boxes, .12*n)
    assert result.state == "none"


def test_dim_amber_lens_in_a_solid_case_is_still_visible():
    rec = TrafficLightRecognizer(profile(None), 640, 480)
    image = np.full((480, 640, 3), 50, np.uint8)
    image[180:194, 300:306] = (50, 130, 156)
    cv2.circle(image, (303, 187), 2, (0, 182, 225), -1)
    lamp = Obstacle(None, "traffic light", .79, (300, 180, 306, 194))
    assert rec.update(image, [lamp], 0.).raw_state == "yellow"


@pytest.mark.parametrize("path", PROFILES)
def test_measured_stop_survives_visual_miss_and_slows_before_braking(path):
    cfg = profile(path)
    rec = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    road = RoadGeometry(status="ok", confidence=.9)
    image = np.full((480, 640, 3), 90, np.uint8)
    states = []
    for i, gap in enumerate((16., 13., 10., 7., 5., 3., 1.)):
        signal = TrafficSignal(state="red", raw_state="red", stop=StopTarget("stop_line", gap),
                               stop_measured=True)
        rec.locate_stop(signal, image, CAM, [], i*.2)
        assert signal.stop.kind == "stop_line" and signal.stop.distance_m == gap
        states.append(fsm.update(road, [], i*.2, True, signal, 2.5, corridor_verified=True).state)
    assert states == ["SLOW"]*4 + ["WAIT"]*3


@pytest.mark.parametrize("path", PROFILES)
def test_two_current_stop_line_measurements_allow_a_bounded_approach(path):
    cfg = profile(path)
    cam = camera()
    rec = TrafficLightRecognizer(cfg, cam.width, cam.height)
    road = RoadGeometry(status="ok", confidence=.9)
    for i, depth in enumerate((15., 14.5)):
        signal = TrafficSignal(state="red", raw_state="red")
        rec.locate_stop(signal, road_image(cam, stop_line_m=depth), cam, [], i*.2, offset_m=.8)
    assert signal.stop.kind == "stop_line"
    assert AdvisoryFSM(cfg).update(road, [], .2, True, signal, 2.5, corridor_verified=True).state == "SLOW"
    # A cached marking, even with the same numeric distance, cannot authorize approach.
    held = TrafficSignal(state="red", raw_state="red")
    rec.locate_stop(held, road_image(cam), cam, [], .4, offset_m=.8)
    assert held.stop.kind == "stop_line"
    assert AdvisoryFSM(cfg).update(road, [], .4, True, held, 2.5, corridor_verified=True).state == "WAIT"


@pytest.mark.parametrize("case", ["stale", "conflict", "fast", "unknown", "unverified", "queue",
                                 "stopped", "reached", "crosswalk", "unlocated", "pedestrian", "junction"])
def test_no_approach_on_unreliable_or_blocked_frames(case):
    cfg = profile(None)
    speed = {"fast": 10., "unknown": np.nan, "stopped": 0.}.get(case, 2.5)
    kind = {"queue": "lead_vehicle", "crosswalk": "crosswalk", "unlocated": "none"}.get(case, "stop_line")
    signal = TrafficSignal(state="red", raw_state="green" if case == "conflict" else "red",
                           observation_age_s=.4 if case == "stale" else 0.,
                           stop=StopTarget(kind, 12., reached=case == "reached", observation_age_s=0.),
                           stop_measured=case != "queue")
    obstacles = [Obstacle(1, "person", .96, (2, 3, 4, 5), in_corridor=True, zone="truncated")]
    advice = AdvisoryFSM(cfg).update(RoadGeometry(status="ok"), obstacles if case == "pedestrian" else [],
                                     .1, True, signal, speed, corridor_verified=case != "unverified",
                                     opening="左" if case == "junction" else "")
    # A visible queue is approached using the same braking margin as a
    # measured visual stop. Holding 12 m behind the car leaves the vehicle
    # stranded well before the queue position shown by the camera.
    expected = "STOP" if case == "pedestrian" else "SLOW" if case == "queue" else "WAIT"
    assert advice.state == expected


@pytest.mark.parametrize("scale,offset", [(1, .35), (2, 1.35)])
def test_bar_uses_the_actual_camera_geometry_and_bumper_offset(scale, offset):
    cam = replace(CAM, width=640*scale, height=480*scale, cx=320.*scale, cy=240.*scale,
                  fx=CAM.fx*scale, fy=CAM.fy*scale)
    image = np.full((cam.height, cam.width, 3), 92, np.uint8)
    for x in (5., 7.):
        v = round(cam.cy + cam.fy*cam.height_m/x)
        image[v-2*scale:v+1] = 225
    stop = transverse_bar(image, cam, offset_m=offset)
    assert stop is not None and stop.distance_m == pytest.approx(5.-offset, abs=.1)


def test_unverified_range_or_repeated_timestamp_cannot_authorize_approach():
    cfg = profile(None)
    rec = TrafficLightRecognizer(cfg, 640, 480)
    for t, measured, state in [(1., False, "WAIT"), (1.2, True, "SLOW"), (1.2, True, "WAIT")]:
        signal = TrafficSignal(state="yellow", raw_state="yellow", stop=StopTarget("stop_line", 13.),
                               stop_measured=measured)
        rec.locate_stop(signal, np.zeros((480, 640, 3), np.uint8), CAM, [], t)
        assert AdvisoryFSM(cfg).update(RoadGeometry(status="ok"), [], t, True, signal, 2.5,
                                       corridor_verified=True).state == state


@pytest.mark.parametrize("kind", ["stop_line", "crosswalk"])
def test_farther_visual_bar_cannot_override_a_nearer_stop(kind):
    from ruralav.planning.visual_stop import VisualStop
    near = StopTarget(kind, 1.9)
    bar = VisualStop("stop_line", 7., approach=True)
    assert bar.reconcile(near, CAM) is near


def test_standing_at_a_real_bar_tracks_fresh_green_without_requiring_motion():
    from ruralav.planning.visual_stop import VisualApproach
    from test_live_flank import _approach_fixture
    tracker = VisualApproach()
    image, lane, red = _approach_fixture(2.2)
    green = _approach_fixture(2.2, "green")[2]
    for i in range(35):
        tracker.update(image, CAM, lane, red, i*.2, 2.4 if i < 3 else 0., True, False)
    assert tracker.stopped and not tracker.current.approach
    assert tracker.update(image, CAM, lane, green, 7., 0., True, False) == "release"
    assert tracker.update(image, CAM, lane, green, 7.2, np.nan, True, False) is None


def test_nearer_stop_marking_and_a_queue_override_an_external_measurement():
    cfg = profile(None)
    rec = TrafficLightRecognizer(cfg, 640, 480)
    lead = Obstacle(4, "car", .9, (260., 215., 380., 320.), in_corridor=True,
                    distance_m=7., distance_forward_m=7., distance_lateral_m=.1)
    signal = TrafficSignal(state="red", raw_state="red", stop_measured=True, stop=StopTarget("stop_line", 18.))
    rec.locate_stop(signal, np.zeros((480, 640, 3), np.uint8), CAM, [lead], .2)
    assert signal.stop.kind == "lead_vehicle" and not signal.stop_measured
    assert signal.stop.distance_m == pytest.approx(5.)


def band(end, shift=0.):
    x = np.arange(2.25, end+.01, .25)
    return RoadGuidanceOutput(valid=True, source="painted_lane", speed_mps=2.6, distance_m=end-2.25,
                              center_ground=np.column_stack((x, np.full_like(x, shift))),
                              target_x_m=7., target_y_m=shift)


def test_low_speed_corridor_expansion_is_bounded_even_with_irregular_frames():
    stage = VehicleAnchoredGuidance(profile(None), [CAM])
    mask = np.ones((480, 640), np.uint8)
    lengths = []
    for i, t in enumerate((0., .15, .31, .5, .74, 1.1, 1.3, 1.46)):
        result = stage.update(band(7. if i < 3 else 24.), None, t, mask, 2.6)
        assert result.valid and result.target_x_m == 7.
        lengths.append(result.distance_m)
    assert np.max(np.diff(lengths)) <= 1.01
    assert lengths[-1] > lengths[0]+2.
    # A central obstacle always shortens the drawn band immediately.
    blocked = stage.update(band(24.), None, 1.6, mask, 2.6, boxes=[(280., 250., 360., 310.)])
    assert not blocked.valid or blocked.distance_m < 4.


@pytest.mark.parametrize("path", PROFILES)
def test_bend_does_not_inherit_a_straight_tail_from_an_older_frame(path):
    stage = VehicleAnchoredGuidance(profile(path), [CAM])
    mask = np.ones((480, 640), np.uint8)
    long = stage.update(band(16.), None, 0., mask, 0.)
    assert long.valid
    short = band(7.)
    x = short.center_ground[:, 0]
    short.center_ground[:, 1] = .035*(x-2.25)**2
    short.target_y_m = short.center_ground[-1, 1]
    curve = stage.update(short, None, .3, mask, 0.)
    assert curve.valid and curve.center_ground[-1, 0] <= 7.
    assert curve.target_y_m == short.target_y_m


def test_join_rounds_a_heading_seam_without_moving_the_endpoints():
    stage = VehicleAnchoredGuidance(profile(None), [CAM])
    x = np.arange(2., 15., .25)
    y = np.minimum(.22*(x-2.), 1.1)
    path = np.column_stack((x, y))
    rounded = stage._smooth_join(path)
    assert np.array_equal(rounded[[0, -1]], path[[0, -1]])
    assert np.max(np.abs(np.diff(rounded[:, 1], n=2))) < .012
    straight = np.column_stack((x, .08*x-.2))
    assert np.allclose(stage._smooth_join(straight), straight)


def test_alternating_lateral_noise_is_reduced_without_freezing_a_sustained_turn():
    stage = VehicleAnchoredGuidance(profile(None), [CAM])
    mask = np.ones((480, 640), np.uint8)
    series = []
    for i, shift in enumerate([0.]*3 + [.3, -.3]*5 + [.45]*6):
        g = stage.update(band(12., shift), None, .23*i, mask, 2.6)
        assert g.valid and abs(g.center_ground[0, 1]) < .001
        series.append(np.interp(9., g.center_ground[:, 0], g.center_ground[:, 1]))
    assert np.ptp(series[5:13]) < .14
    assert series[-1] > .38


@pytest.mark.parametrize("source", ["detector", "contrast"])
@pytest.mark.parametrize("case", ["clear", "no_prior", "stationary_image", "dark_edge", "unobserved",
                                  "high_score", "wheel", "person", "rock", "stale", "shifted", "no_scale",
                                  "untracked_contrast", "no_score", "occluded", "flow"])
def test_patch_needs_current_pavement_and_independent_ground_motion(case, source):
    from ruralav.perception.hazards import pavement_patch
    from ruralav.perception.road_loss import ego_ground_homography
    image = np.full((480, 640, 3), 125, np.uint8)
    corners = cv2.boxPoints(((345., 365.), (24., 7.), 18.)).astype(np.int32)
    cv2.fillPoly(image, [corners], (210, 212, 222))
    if case == "dark_edge":
        cv2.line(image, (338, 371), (355, 373), (20, 20, 20), 2)
    transform = ego_ground_homography(CAM, 1., .52, 0.)
    before = cv2.warpPerspective(image, np.linalg.inv(transform), (640, 480))
    if case == "no_prior":
        before = None
    elif case == "stationary_image":
        before = image
    elif case == "shifted":
        before = np.roll(before, 8, axis=1)
    mask = np.ones((240, 320), np.float32)
    if case == "unobserved":
        mask[182, 172] = 0.
    score = .63 if source == "detector" else 0.
    ob = Obstacle(9, case if case in ("person", "rock", "wheel") else "object",
                  .98 if case == "high_score" else score, (332., 357., 358., 373.),
                  classification_source=source, detection_source="flow" if case == "flow" else "detector",
                  wiper_overlap=.2 if case == "occluded" else 0.,
                  observation_age_s=.18 if case == "stale" else 0.)
    if case == "untracked_contrast":
        ob = replace(ob, track_id=None, classification_source="contrast", score=0.)
    if case == "no_score":
        ob = replace(ob, classification_source="detector", score=0.)
    assert bool(pavement_patch(image, before, mask, ob, replace(CAM, calibrated=case != "no_scale"),
                               transform)) == (case == "clear")


def test_pavement_patch_still_participates_in_risk_and_blocked_means_stop():
    from ruralav.pipeline import _anchor_obstacles
    ob = Obstacle(3, "object", .66, (335., 365., 358., 375.), zone="near", clear_kind="blocked")
    polygon = np.array([[200., 405.], [270., 280.], [370., 280.], [440., 405.]])
    guide = RoadGuidanceOutput(valid=True, polygon_px=polygon)
    boxes = _anchor_obstacles([ob], guide, None, None, None, None, None, {id(ob)})
    assert ob.in_corridor and not boxes
    advice = AdvisoryFSM(profile(None)).update(RoadGeometry(status="ok"), [ob], .2, True, speed_mps=2.)
    assert advice.state == "STOP" and advice.blocker_index == 0


def test_repeating_fast_slow_exposures_keep_a_verified_lane_but_a_stall_breaks_it():
    from ruralav.planning.marked_lane import MarkedLane
    from test_local_cruise import road_image as marked_road
    model = MarkedLane(profile(None), CAM, {"width_m": 1.84})
    image, road = marked_road(), np.ones((480, 640), np.float32)
    # Observed near the bend. A median over five intervals alternates
    # between the short and the long interval on this stream.
    times = np.cumsum([0., .303, .139, .302, .165, .308, .142, .31, .144, .306, .15, .312])
    samples = [model.update(image, road, t, 2.6, False) for t in times]
    assert all(x.valid for x in samples[2:])
    assert not model.update(image, road, times[-1]+.59, 2.6, False).valid


def test_optical_flow_measures_a_slow_pair_instead_of_reusing_a_previous_turn():
    from ruralav.perception.motion import VisualMotionTracker
    from test_motion_response import rendered_scene
    cam, image = rendered_scene()
    tracker = VisualMotionTracker(profile(None), cam)
    for i, t in enumerate((0., .18, .40, .656, .96)):
        result = tracker.update(image(i), t)
        if i >= 3:
            assert result.valid and result.observation_dt_s == pytest.approx(.256 if i == 3 else .304)
            assert result.yaw_rate_deg_s < 0.
    assert not tracker.update(image(5), 1.35).valid
    assert not tracker.update(np.zeros_like(image(6)), 1.65).valid


@pytest.mark.parametrize("left_rows,right_rows", [(29, 9), (9, 29)])
def test_visual_stop_approach_is_independent_of_which_lane_marking_has_more_rows(left_rows, right_rows):
    from test_live_flank import _approach_fixture

    image, lane, signal = _approach_fixture(4.)
    lane = replace(lane, left_rows=left_rows, right_rows=right_rows)
    tracker = VisualApproach()
    for t in (0., .15):
        tracker.update(image, CAM, lane, signal, t, 2.8, True, False)
    assert tracker.current is not None and tracker.current.approach


def test_visual_stop_approach_accepts_a_forward_signal_pair_slightly_left_of_image_center():
    from ruralav.perception.local_lane import LaneEstimate

    lane = LaneEstimate(True, "tracking", left_rows=28, right_rows=28,
                        residual_m=.01, extent_m=10.)
    signal = TrafficSignal(
        state="red", raw_state="red",
        lamps=[TrafficLamp((288.46, 209.23, 293.08, 218.46), .43, "red", "round", True),
               TrafficLamp((314.77, 209.27, 318.23, 217.93), .42, "red", "round", True)])
    image = np.full((CAM.height, CAM.width, 3), 45, np.uint8)
    assert front_pair(signal, CAM, "red")
    tracker = VisualApproach()
    tracker.update(image, CAM, lane, signal, 0., 2.2, True, False)
    assert tracker.current is not None and tracker.current.kind == "none"
    assert tracker.current.approach

@pytest.mark.parametrize(("distance", "queue_age", "expected"), [
    (20., .15, True), (20., .5, True), (2.5, .15, False), (20., 1.6, False),
])
def test_recent_red_lamp_miss_only_keeps_a_fresh_safe_queue_approach(distance, queue_age, expected):
    stop = StopTarget("lead_vehicle", distance)
    stop.observation_age_s = queue_age
    signal = TrafficSignal(state="red", raw_state="none", observation_age_s=.15, stop=stop,
                           light_distance_m=50.)

    assert can_approach_stop(signal, 1.83, verified_path=True, moving=.8,
                             reaction=.35, decel=3., signal_near=25.) is expected
    advice = AdvisoryFSM(profile(None)).update(
        RoadGeometry(status="ok"), [], 1., True, signal, 1.83, corridor_verified=True)
    assert advice.state == ("SLOW" if expected else "WAIT")
