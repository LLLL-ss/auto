"""A calibrated stop bar, the nearest queue and the actual stopping envelope."""
from dataclasses import replace
import json
import math

import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, frame_state
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, RoadGuidanceOutput, StopTarget, TrafficLamp, TrafficSignal
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import camera, ok_road, road_image
from test_vehicle_link import frame


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("case", ["clear", "close", "rest", "noise", "lost", "stale", "no_row",
                                  "no_segment", "reached", "unverified", "unmeasured"])
def test_a_second_measured_line_keeps_a_rolling_approach_across_detector_changes(path, case):
    cfg, cam = profile(path), camera()
    lights = TrafficLightRecognizer(cfg, cam.width, cam.height)
    fsm = AdvisoryFSM(cfg)
    # Alternate the transverse and ground-grid observations while coasting.
    # A change of detector alone must not latch a stop far from the line.
    depth = 6. if case == "close" else 12.
    for i, speed in enumerate((.83, .46, .33, .61)):
        t = i*.25
        line = road_image(cam, stop_line_m=depth)
        signal = TrafficSignal(state="red", raw_state="red")
        lights.locate_stop(signal, line, cam, [], t, offset_m=.8)
        if i != 2:
            signal.stop = VisualStop("stop_line", depth-.8, approach=True)
            signal.stop_measured = False
        else:
            assert signal.stop_measured and signal.stop.segment_px is not None
            speed = {"rest": 0., "noise": .2}.get(case, speed)
            if case == "lost":
                signal.raw_state = "none"
            if case == "stale":
                signal.observation_age_s = .1
            if case == "no_row":
                signal.stop.row_v = math.nan
            if case == "no_segment":
                signal.stop.segment_px = None
            if case == "unmeasured":
                signal.stop_measured = False
            signal.stop.reached = case == "reached"
        advice = fsm.update(ok_road(), [], t, True, signal, speed,
                            corridor_verified=i != 2 or case != "unverified")
        assert advice.state == ("SLOW" if i < 2 or case == "clear" else "WAIT")
        depth -= speed*.25


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('scale', [.55, 1.3])
def test_manual_obstacle_scale_does_not_rescale_calibrated_stop_bar(path, scale):
    cam = camera()
    cfg = profile(path)
    recognizer = TrafficLightRecognizer(cfg, cam.width, cam.height)
    image = road_image(cam, stop_line_m=9.)
    for t in (0., .18):
        signal = TrafficSignal(state='red', raw_state='red')
        recognizer.locate_stop(signal, image, cam, [], t, offset_m=.8, scale=scale)
    assert signal.stop_measured and signal.stop.distance_m == pytest.approx(8.2, abs=.1)
    assert AdvisoryFSM(cfg).update(ok_road(), [], t, True, signal, 12./3.6,
                                   corridor_verified=True).state == 'SLOW'
    car = Obstacle(3, 'car', .9, (480., 365., 795., 550.), in_corridor=True,
                   distance_m=6., distance_forward_m=6., distance_lateral_m=.1)
    waiting = TrafficSignal(state='red', raw_state='red')
    recognizer.locate_stop(waiting, image, cam, [car], .35, offset_m=.8, scale=scale)
    assert waiting.stop.kind == 'lead_vehicle' and waiting.stop.distance_m == pytest.approx(4.)
    assert AdvisoryFSM(cfg).update(ok_road(), [car], .35, True, waiting, 2.,
                                   corridor_verified=True).state in ('WAIT', 'STOP')


@pytest.mark.parametrize('kind', ['tracked', 'measured'])
@pytest.mark.parametrize('speed,gap,want', [(3.34, 8.2, 'SLOW'), (3.34, 6.9, 'WAIT'),
                                             (2.8, 4., 'WAIT'), (1.2, 4., 'SLOW'),
                                             (1., 2.65, 'WAIT'), (0., 8., 'WAIT'), (6., 15., 'WAIT')])
def test_both_line_detectors_apply_the_same_braking_distance(kind, speed, gap, want):
    stop = VisualStop('stop_line', gap, approach=True) if kind == 'tracked' else StopTarget('stop_line', gap)
    signal = TrafficSignal(state='red', raw_state='red', stop=stop, stop_measured=kind == 'measured')
    adv = AdvisoryFSM(profile(None)).update(ok_road(), [], .2, True, signal, speed, corridor_verified=True)
    assert adv.state == want


@pytest.mark.parametrize('case', ['stale', 'turned', 'unverified', 'uncalibrated', 'no_distance', 'unknown'])
def test_tracked_bar_cannot_bypass_shared_safety_checks(case):
    stop = VisualStop('stop_line', 8.2, approach=True)
    if case == 'no_distance':
        stop = VisualStop('none', math.nan, approach=True)
    signal = TrafficSignal(state='red', raw_state='red', stop=stop, turning=case == 'turned',
                           observation_age_s=.2 if case == 'stale' else 0.)
    adv = AdvisoryFSM(profile(None)).update(ok_road(), [], .2, case != 'uncalibrated', signal,
                                            math.nan if case == 'unknown' else 1.5,
                                            corridor_verified=case != 'unverified')
    assert adv.state == 'WAIT'


@pytest.mark.parametrize('shape', ['arrow_left', 'arrow_right', 'arrow'])
def test_turn_arrow_alone_is_not_permission_to_go_straight(shape):
    lamp = TrafficLamp((298, 120, 312, 159), .9, 'green', shape, True)
    assert frame_state([lamp])[0] == 'unknown'
    assert frame_state([lamp, replace(lamp, shape='round')])[0] == 'green'


def test_frame_log_records_the_current_stop_and_the_blockers_geometry(tmp_path):
    link = VehicleLink(profile(None), DryRunTransport(), log_dir=tmp_path)
    result = frame(3, .5, 'STOP', kmh=7.2)
    result.signal = TrafficSignal(state='red', raw_state='red', stop=StopTarget('stop_line', 5.7),
                                  stop_measured=True)
    result.road_guidance = RoadGuidanceOutput(near_pavement_fraction=.81)
    result.obstacles = [Obstacle(234, 'car', .9, (40., 50., 201., 210.), in_corridor=True,
                                 distance_forward_m=1.7, distance_lateral_m=.8)]
    result.advisory.blocker_index = 0
    detail = json.loads(link._frame_detail(result))
    assert detail['stop_kind'] == 'stop_line' and detail['stop_distance_m'] == 5.7
    assert detail['stop_measured'] and detail['near_pavement_fraction'] == .81
    assert detail['speed_mps'] == 2. and detail['blocker_lateral_m'] == .8
    assert detail['blocker_forward_m'] == 1.7 and detail['blocker_in_corridor']
