"""Feed independent live camera observations through the advisory and AT sender."""
import pytest

from ruralav.config import LIVE_VEHICLE_CONFIG, carla_live_vehicle
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGuidanceOutput, TrafficLamp, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_marked_lane import CAM, PAVEMENT
from test_recovery_link_road_loss import camera_link, report
from test_shared_drive_reengagement import issue, submit
from test_signal_camera_recovery import unresolved_pixel
from test_vehicle_link import fresh_camera_frame


@pytest.fixture(params=[None, LIVE_VEHICLE_CONFIG], ids=['camera', 'vehicle'])
def stopped(request, tmp_path):
    cfg = profile(request.param)
    fsm = AdvisoryFSM(cfg)
    now = 10.
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: now, log_dir=tmp_path)
    link.connection = 'dry_run'
    link.set_auto(True)
    c = link.controller
    c.motion, c.gear, c.throttle, c.steer = 'braked', 'D', 254, 0

    def send(signal=None, *, kmh=0., fault='', advice=None, source='live_operator'):
        nonlocal now
        now += .125
        frame = fresh_camera_frame(int(now * 8), now, kmh=kmh)
        frame.lane_capture_time = now - {'stale': .7, 'repeat': .175}.get(fault, .05)
        frame.prediction.speed_source = 'unavailable' if fault == 'speed' else source
        frame.road.status = 'ok'
        frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True,
                                                 restart_path_verified=fault != 'road')
        frame.signal = signal or TrafficSignal()
        if fault == 'dark_lamp':
            frame.signal.lamps = [TrafficLamp((204, 55, 211, 78), .95, relevant=True)]
        frame.advisory = fsm.update(frame.road, [], now, True, frame.signal, kmh / 3.6,
                                    corridor_verified=True)
        if advice:
            frame.advisory.state = advice
        link.update(frame, live=fault != 'paused')
        cmd = c.poll(now)
        if cmd:
            c.sent(now)
            if cmd.kind != 'status':
                return cmd

    return link, send


def test_single_stationary_amber_vote_clears_only_with_current_road_and_permission(stopped):
    link, send = stopped
    assert send(TrafficSignal(raw_state='yellow')) is None
    for _ in range(7):
        assert send() is None
    assert send() is None  # operator zero still holds even after the advisory clears
    assert link.frame[2] == 'CRUISE' and link.target.mode == 'hold'
    assert send(kmh=5.) is protocol.START
    assert link.controller.motion == 'rolling'


@pytest.mark.parametrize('kind', ['support', 'reflection'])
@pytest.mark.parametrize('fault', [None, 'repeat', 'red'])
def test_unmeasurable_background_amber_needs_eight_clear_frames_after_braking(stopped, kind, fault):
    from test_lamp_clutter import amber_edge_sample

    link, send = stopped
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, box = amber_edge_sample(kind)
    signal = reader.update(image, [box], 0.)
    assert signal.raw_state == 'yellow' and signal.state == 'none'
    link.controller.motion = 'rolling'
    assert send(signal, kmh=4., advice='WAIT') == protocol.brake(200)
    assert link._start_signal_pending
    if fault == 'repeat':
        assert send(reader.update(image, [box], .15)) is None
    elif fault == 'red':
        assert send(TrafficSignal(raw_state='red')) is None
    for _ in range(7):
        assert send() is None
    assert send(kmh=5.) is (protocol.START if fault is None else None)
    assert link._start_signal_pending == (fault is not None)


def test_an_isolated_vote_before_auto_output_does_not_block_the_next_arming(stopped):
    link, send = stopped
    link.controller.engaged, link.controller.motion = False, 'unknown'
    assert send(TrafficSignal(raw_state='yellow')) is None
    for _ in range(8):
        assert send(kmh=5.) is None
    assert link.target.mode == 'cruise'
    link.set_auto(True)
    commands = [send(kmh=5.) for _ in range(18)]
    assert commands[:2] == [protocol.throttle(254), protocol.brake(200)]
    assert commands.count(protocol.START) == 1


@pytest.mark.parametrize('in_flight', [True, False])
def test_candidate_during_braking_never_uses_the_stationary_exception(stopped, in_flight):
    link, send = stopped
    c = link.controller
    c.motion = 'rolling'
    if in_flight:
        link.hold('obstacle')
        assert c.poll(10.) == protocol.brake(200)
    cmd = send(TrafficSignal(raw_state='yellow'), advice='WAIT')
    if in_flight:
        assert cmd is None
        c.sent(10.13)
    else:
        assert cmd == protocol.brake(200)
    for _ in range(16):
        assert send(kmh=5.) is None
    assert send(TrafficSignal(raw_state='green', state='green'), kmh=5.) is protocol.START


@pytest.mark.parametrize('case', ['stationary', 'rolling', 'lens', 'confirmed'])
def test_weak_amber_at_measured_standstill_during_restart(stopped, case):
    link, send = stopped
    c = link.controller
    c.motion = 'rolling'  # START sent, current camera still measures zero speed.
    lamp = TrafficLamp((370, 216, 377, 228), .26, 'yellow',
                       'round' if case == 'lens' else 'unknown', True, 12.)
    signal = TrafficSignal(raw_state='yellow', state='yellow' if case == 'confirmed' else 'none',
                           unresolved_amber=case not in ('lens', 'confirmed'), lamps=[lamp])
    send(signal, kmh=1. if case == 'rolling' else .1, advice='WAIT')
    assert link._start_signal_pending
    assert link.camera_policy.amber_clear_frames == (0 if case == 'stationary' else None)
    for _ in range(7):
        assert send() is not protocol.START
    cmd = send(kmh=5.)
    assert cmd is (protocol.START if case == 'stationary' else None)
    assert link._start_signal_pending == (case != 'stationary')


@pytest.mark.parametrize('fault', ['stale', 'repeat', 'paused', 'road', 'speed', 'dark_lamp'])
def test_interrupted_amber_recheck_needs_eight_new_clear_exposures(stopped, fault):
    link, send = stopped
    assert send(TrafficSignal(raw_state='yellow')) is None
    for _ in range(7):
        assert send() is None
    assert send(fault=fault, kmh=5.) is None
    for _ in range(7):
        assert send(kmh=5.) is None
    assert link.frame[2] == 'CRUISE'
    assert send(kmh=5.) is protocol.START


@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_unconfirmed_vote_at_four_kmh_does_not_initiate_braking(stopped, color):
    link, send = stopped
    c = link.controller
    c.motion, c.throttle = 'rolling', c.throttle_for['cruise']
    assert send(TrafficSignal(raw_state=color), kmh=4.) is None
    assert send(kmh=4.) is None
    assert link.target.mode == 'cruise'


def test_clear_camera_frames_during_an_outage_do_not_grant_restart(stopped):
    link, send = stopped
    assert send(TrafficSignal(raw_state='yellow')) is None
    link._down('lost', 'no reply')
    for _ in range(12):
        assert send(kmh=5.) is None
    assert link.target.mode == 'hold'
    assert not link.controller.engaged


@pytest.mark.parametrize('shape', ['round', 'arrow_up', 'unknown'])
def test_a_near_amber_lens_cannot_be_cleared_by_missing_its_housing(stopped, shape):
    _, send = stopped
    lamp = TrafficLamp((315., 42., 345., 116.), .89, 'yellow', shape, True, 14.)
    assert send(TrafficSignal(raw_state='yellow', lamps=[lamp])) is None
    for _ in range(12):
        assert send(kmh=5.) is None
    assert send(TrafficSignal(raw_state='green', state='green'), kmh=5.) is protocol.START


@pytest.mark.parametrize('case', ['clear', 'line', 'strong', 'prior_red', 'braking', 'emergency'])
def test_single_red_pixel_reaches_the_sender_only_after_visual_inspection(stopped, case):
    link, send = stopped
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    image, lamp = unresolved_pixel(score=.7 if case == 'strong' else .27)
    if case == 'line':
        image[312:317] = 225
    reader.update(image, [], 0.)
    signal = reader.update(image, [lamp], .2, fx=CAM.fx)
    reader.locate_stop(signal, image, CAM, [], .2, offset_m=.84, road_mask=PAVEMENT)
    assert signal.raw_state == 'red' and signal.state == 'none'
    assert signal.distant_stop_candidate == (case not in ('line', 'strong'))
    c = link.controller
    if case == 'prior_red':
        assert send(TrafficSignal(state='red', raw_state='red')) is None
    elif case == 'braking':
        c.motion = 'rolling'
        link.hold('obstacle')
        assert c.poll(10.) == protocol.brake(200)
    elif case == 'emergency':
        c.emergency_stop(10.)
        assert send(signal, kmh=5.) is protocol.EMERGENCY_STOP
        assert send(kmh=5.) is not protocol.START and c.estop_latched
        return
    action = send(signal, kmh=5., advice='CRUISE' if case == 'prior_red' else None)
    if case == 'braking':
        assert action is None
        c.sent(10.13)
        assert send(fault='stale', kmh=5.) is None
        assert send(kmh=5.) is protocol.START
    elif case == 'clear':
        assert action is protocol.START
    else:
        assert action is None
        assert send(kmh=5., advice='CRUISE') is None


@pytest.mark.parametrize('raw,state', [('red', 'none'), ('yellow', 'none'), ('red', 'red'),
                                       ('yellow', 'yellow'), ('unknown', 'unknown')])
def test_second_or_confirmed_vote_requires_a_current_green_even_after_advisory_release(stopped, raw, state):
    link, send = stopped
    assert send(TrafficSignal(raw_state='yellow')) is None
    assert send(TrafficSignal(raw_state=raw, state=state)) is None
    for _ in range(16):
        assert send(kmh=5., advice='CRUISE') is None
    green = TrafficSignal(raw_state='green', state='green')
    assert send(green, kmh=5., advice='WAIT') is None
    assert send(kmh=5., advice='CRUISE') is None
    assert send(green, kmh=5.) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('video_time,captured', [(9.9, 10.01), (10.01, 9.9), (10.01, 9.8)])
def test_green_reprocessed_or_older_than_the_red_cannot_release_a_brake(path, video_time, captured, tmp_path):
    link = camera_link(path, tmp_path, speed=5.)
    submit(link, 10., 9.9, TrafficSignal(state='red', raw_state='red'), 'WAIT', kmh=5.)
    assert issue(link.controller, 10.) is None
    # A second analysis or a late result can have a new frame number and
    # still be inside the camera age limit. Both clocks must advance.
    green = TrafficSignal(state='green', raw_state='green')
    frame = fresh_camera_frame(1001, video_time, kmh=5.)
    frame.prediction.speed_source = 'carla_telemetry' if carla_live_vehicle(link.options) else 'live_operator'
    frame.lane_capture_time = captured
    frame.signal = green
    frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, restart_path_verified=True)
    link.clock = lambda: 10.125
    link.update(frame)
    assert issue(link.controller, 10.125) is None
    submit(link, 10.25, 10.16, kmh=5.)
    assert issue(link.controller, 10.25) is None
    submit(link, 10.375, 10.29, green, kmh=5.)
    assert issue(link.controller, 10.375) is protocol.START


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('interruption', ['lost', 'candidate', 'held'])
def test_green_must_still_be_visible_after_the_gear_delay(path, interruption, tmp_path):
    link = camera_link(path, tmp_path)
    c = link.controller
    c.gear = 'N'

    def step(i, signal, advice='CRUISE'):
        now = 10. + .125 * i
        link.clock = lambda: now
        simulated = carla_live_vehicle(link.options)
        if simulated:
            report(link, 0., tick=41 + i)
        submit(link, now, now - .1, signal, advice, kmh=0. if simulated else 5.)
        return issue(c, now)

    green = TrafficSignal(state='green', raw_state='green')
    assert step(0, TrafficSignal(state='red', raw_state='red'), 'WAIT') is None
    assert step(1, green) is protocol.GEAR_DRIVE
    for i in range(2, 9):
        # A green observation can outlive its supporting image in the planner.
        signal = {'lost': TrafficSignal(), 'candidate': TrafficSignal(raw_state='green'),
                  'held': TrafficSignal(state='green', observation_age_s=(i - 1) * .125)}[interruption]
        assert step(i, signal) is None
    assert c.motion == 'braked'
    assert step(9, green) is protocol.START
    step(10, TrafficSignal())
    assert c.motion == 'rolling' and link.target.mode == 'cruise'


@pytest.mark.parametrize("same_housing", [True, False])
def test_unrelated_dark_box_does_not_latch_a_rejected_amber_vote(stopped, same_housing):
    link, send = stopped
    candidate = TrafficLamp((301, 204, 307, 218), .26, 'yellow', relevant=True)
    dark = TrafficLamp((385, 208, 391, 222), .38, relevant=True)
    assert send(TrafficSignal(raw_state='yellow', lamps=[candidate, dark])) is None
    if same_housing:
        dark.box = (302, 205, 308, 219)
    for _ in range(7):
        assert send(TrafficSignal(lamps=[dark])) is None
    command = send(TrafficSignal(lamps=[dark]), kmh=5.)
    assert command is (None if same_housing else protocol.START)
    assert link._start_signal_pending == same_housing


@pytest.mark.parametrize('case', ['clear', 'confirmed', 'prior_red', 'second_lens', 'same_box', 'stale'])
def test_oversized_amber_recheck_never_clears_a_controlled_stop(stopped, case):
    link, send = stopped
    lamp = TrafficLamp((211, 212, 217, 226), .24, 'yellow', 'unknown', True, 17.)
    vote = TrafficSignal(raw_state='yellow', lamps=[lamp], unresolved_amber=True)
    if case == 'prior_red':
        assert send(TrafficSignal(state='red', raw_state='red')) is None
    assert send(vote) is None
    if case == 'confirmed':
        assert send(TrafficSignal(state='yellow', raw_state='yellow')) is None
    if case == 'second_lens':
        assert send(TrafficSignal(raw_state='yellow', lamps=[
            TrafficLamp((260, 215, 266, 229), .82, 'yellow', 'round', True, 4.)])) is None
    for i in range(12):
        dark = TrafficLamp(lamp.box if case == 'same_box' else (310, 219, 316, 233), .4, relevant=True)
        command = send(TrafficSignal(lamps=[dark]), kmh=5., fault='stale' if case == 'stale' else '')
        if case == 'clear' and i == 7:
            assert command is protocol.START
            break
        assert command is None
    assert link._start_signal_pending == (case != 'clear')


@pytest.mark.parametrize('fault', ['none', 'sensor', 'moved', 'other', 'unknown', 'operator', 'speed',
                                   'stale', 'repeat', 'red', 'line', 'lens', 'second', 'different', 'gap'])
def test_stopped_surface_vote_during_road_veto_is_registration_only(stopped, fault):
    link, send = stopped
    source = 'live_operator' if fault == 'operator' else 'sensor' if fault == 'sensor' else 'measured'
    off = TrafficLamp((229, 217, 234, 227), .25, 'off', relevant=True, surface_verified=fault != 'unknown')
    if fault == 'other':
        off.box = (246, 217, 251, 227)
    assert send(TrafficSignal(lamps=[off]), source=source, fault='road', advice='WAIT') is None
    if fault == 'gap':
        assert send(fault='road', advice='WAIT') is None
    lamp = TrafficLamp((230, 217, 234, 229), .21, 'yellow', 'unknown', True, 13.)
    if fault == 'lens':
        lamp.shape = 'round'
    vote = TrafficSignal(raw_state='yellow', lamps=[lamp], unresolved_amber=True,
                         stop_measured=fault == 'line')
    if fault == 'different':
        vote.lamps.append(TrafficLamp((260, 217, 264, 229), .26, 'yellow', 'unknown', True, 13.))
    assert send(vote, source=source, kmh=.3 if fault == 'moved' else 0.,
                fault=fault if fault in ('speed', 'stale', 'repeat') else 'road', advice='WAIT') is None
    eligible = fault in ('none', 'sensor', 'red', 'second')
    assert link._start_signal_pending and link.target.mode == 'hold'
    assert link.camera_policy.amber_clear_frames == (0 if eligible else None)
    for _ in range(11):
        assert send(kmh=5., fault='road', advice='WAIT') is None
    assert link.camera_policy.amber_clear_frames == (0 if eligible else None)
    if fault in ('red', 'second'):
        assert send(TrafficSignal(raw_state='red') if fault == 'red' else vote) is None
    for _ in range(7):
        assert send(kmh=5.) is None
        assert link.target.mode == 'hold'
    allowed = fault in ('none', 'sensor')
    assert send(kmh=5.) is (protocol.START if allowed else None)
    assert link._start_signal_pending != allowed
