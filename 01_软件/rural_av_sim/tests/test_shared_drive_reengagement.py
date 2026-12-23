"""Interleave live camera exposures with the actual brake/send state machine."""
import numpy as np
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import RoadGuidanceOutput, StopTarget, TrafficSignal
from ruralav.vehicle import protocol
from test_camera_stop_stability import PROFILES
from test_recovery_link_road_loss import camera_link, report
from test_vehicle_link import fresh_camera_frame


def submit(link, now, captured, signal=None, state='CRUISE', kmh=4.5, restart=True):
    link.clock = lambda: now
    frame = fresh_camera_frame(round(now * 100), captured, state, kmh=kmh)
    frame.prediction.speed_source = 'carla_telemetry' if carla_live_vehicle(link.options) else 'live_operator'
    frame.lane_capture_time = captured
    frame.calibrated = True
    frame.signal = signal or TrafficSignal()
    frame.road_guidance = RoadGuidanceOutput(
        valid=True, vehicle_anchored=True, restart_path_verified=restart,
        polygon_ground=np.array([[2., -1.], [9., -1.], [9., 1.], [2., 1.]]))
    link.update(frame)


def issue(controller, now):
    command = controller.poll(now)
    if command:
        controller.sent(now)
        if command.kind != 'status':
            return command


@pytest.fixture(params=PROFILES, ids=lambda path: path.stem if path else 'camera')
def braking(request, tmp_path):
    link = camera_link(request.param, tmp_path, 'rolling', speed=4.5)
    link.hold('画面超时')
    assert link.controller.poll(10.).text == 'AT+B200'
    return link


@pytest.mark.parametrize('delivered', [False, True])
def test_clear_image_captured_before_braking_cannot_release_it(braking, delivered):
    controller = braking.controller
    # Both images are less than 600 ms old. Only the second one sees the
    # scene after the stop command, irrespective of inference completion.
    if delivered:
        controller.sent(10.04)
    submit(braking, 10.05, 9.80)
    if not delivered:
        controller.sent(10.06)
    assert issue(controller, 10.18) is None
    submit(braking, 10.32, 10.10)
    assert issue(controller, 10.32) is protocol.START


@pytest.mark.parametrize('path', PROFILES[2:])
def test_braked_vehicle_does_not_start_on_guidance_for_the_previous_rolling_speed(path, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=3.3)
    link.hold('车头至预瞄点的可通行路面待确认')
    assert issue(link.controller, 10.).text == 'AT+B200'
    # The image was captured after braking but computed from the older,
    # rolling speed. That path has no standstill clearance check yet.
    report(link, 0., tick=41)
    submit(link, 10.30, 10.05, kmh=3.3, restart=False)
    assert issue(link.controller, 10.30) is None
    submit(link, 10.53, 10.36, kmh=0.)
    assert issue(link.controller, 10.53) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
def test_observed_standstill_allows_restart_but_an_operator_zero_remains_a_stop(path, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=4.5)
    link.hold('停车等待')
    assert issue(link.controller, 10.).text == 'AT+B200'
    if carla_live_vehicle(link.options):
        report(link, 0., tick=41)
    submit(link, 10.31, 10.11, kmh=0.)
    if carla_live_vehicle(link.options):
        assert issue(link.controller, 10.31) is protocol.START
    else:
        assert issue(link.controller, 10.31) is None
        submit(link, 10.53, 10.32, kmh=4.5)
        assert issue(link.controller, 10.53) is protocol.START


@pytest.mark.parametrize('color', ['red', 'yellow'])
@pytest.mark.parametrize('confirmed', [False, True])
def test_stop_color_during_brake_send_survives_occlusion_until_new_green(braking, color, confirmed):
    controller = braking.controller
    signal = TrafficSignal(raw_state=color)
    if confirmed:
        signal.state = color
        signal.stop, signal.stop_measured = StopTarget('stop_line', 8.2), True
    submit(braking, 10.05, 9.80, signal, 'SLOW' if confirmed else 'CRUISE')
    controller.sent(10.06)
    submit(braking, 10.22, 10.11)
    assert issue(controller, 10.22) is None
    green = TrafficSignal(raw_state='green', state='green')
    submit(braking, 10.35, 10.23, green, 'WAIT')  # a lead is still blocking the lane
    submit(braking, 10.48, 10.36)
    assert issue(controller, 10.48) is None
    submit(braking, 10.61, 10.49, green)
    assert issue(controller, 10.61) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
def test_rolling_pair_approach_survives_a_speed_dip_only_with_measurements(path, tmp_path):
    # At frame 61 the measured speed fell from 2.9 to 2.3 km/h between
    # exposure and processing. The next throttle step was due at Y224.
    link = camera_link(path, tmp_path, 'rolling', speed=2.3)
    link.controller.throttle = 224
    red = TrafficSignal(state='red', raw_state='red', light_distance_m=40.68,
                        stop=VisualStop('none', approach=True))
    submit(link, 10., 9.65, red, 'SLOW', kmh=2.9)
    command = issue(link.controller, 10.)
    if carla_live_vehicle(link.options):
        assert link.target.mode == 'slow' and command.text == 'AT+Y214'
    else:
        assert link.target.mode == 'hold' and command.text == 'AT+Y254'


@pytest.mark.parametrize('path', PROFILES[2:])
@pytest.mark.parametrize('latest_kmh', [0., 10.])
def test_standstill_or_short_braking_margin_between_images_vetoes_drive(path, latest_kmh, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=4.5)
    controller = link.controller
    controller.throttle = 224
    red = TrafficSignal(state='red', raw_state='red', stop=StopTarget('stop_line', 4.), stop_measured=True)
    submit(link, 10., 9.82, red, 'SLOW')
    assert link.target.mode == 'slow'
    # The chassis can update while the camera is still processing. A
    # second speed report cannot authorize moving on an obscured light.
    report(link, latest_kmh, tick=41)
    assert issue(controller, 10.01).text == 'AT+Y254'
    assert issue(controller, 10.13).text == 'AT+B200'
    report(link, 0., tick=42)
    submit(link, 10.30, 10.18, kmh=0.)
    assert issue(controller, 10.30) is None
    submit(link, 10.45, 10.32, TrafficSignal(state='green', raw_state='green'), kmh=0.)
    assert issue(controller, 10.45) is protocol.START


@pytest.mark.parametrize('path', PROFILES[2:])
def test_watchdog_stop_during_red_approach_requires_current_green(path, tmp_path):
    link = camera_link(path, tmp_path, 'rolling', speed=7.2)
    controller = link.controller
    red = TrafficSignal(state='red', raw_state='red', stop=StopTarget('stop_line', 8.), stop_measured=True)
    submit(link, 10., 9.70, red, 'SLOW', kmh=7.2)
    assert link.target.mode == 'coast'
    report(link, 6.8, tick=41)
    assert issue(controller, 10.32).text == 'AT+B200'  # feedback cannot renew visual authority
    # No speed reply follows the brake. The next exposure has lost the lamp.
    submit(link, 10.53, 10.40, kmh=6.8)
    assert issue(controller, 10.53) is None
    report(link, 0., tick=42)
    submit(link, 10.69, 10.55, TrafficSignal(state='green', raw_state='green'), kmh=0.)
    assert issue(controller, 10.69) is protocol.START
