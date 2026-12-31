"""A brake can overlap a one-frame yellow candidate in any camera profile."""
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGuidanceOutput, TrafficLamp, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.planning.advisory import pending_start_signal
from test_camera_stop_stability import PROFILES, profile
from test_recovery_link_road_loss import camera_link, report
from test_shared_drive_reengagement import issue
from test_vehicle_link import fresh_camera_frame


def amber(score=.402):
    lamp = TrafficLamp((301, 204, 307, 218), score, 'yellow', 'unknown', True, 0.)
    return TrafficSignal(raw_state='yellow', lamps=[lamp])


def test_a_solitary_turn_arrow_does_not_hold_a_straight_vehicle_after_a_non_signal_stop():
    signal = TrafficSignal(
        raw_state='yellow',
        lamps=[TrafficLamp((260, 200, 270, 220), .46, 'yellow', 'arrow_right', True, 24.)],
    )
    assert not pending_start_signal(signal, False, stopped=True, after_non_signal_stop=True)


def test_countdown_and_turn_arrow_do_not_hold_a_straight_vehicle_after_a_timeout():
    signal = TrafficSignal(
        raw_state='yellow',
        lamps=[
            TrafficLamp((278, 176, 304, 212), .47, 'yellow', 'digits', True, 40.),
            TrafficLamp((392, 190, 405, 212), .23, 'yellow', 'arrow_left', True, 24.),
        ],
    )
    assert not pending_start_signal(signal, False, stopped=True, after_non_signal_stop=True)


@pytest.mark.parametrize('fault', ['none', 'missing', 'unverified', 'different', 'late', 'motion',
                                   'red', 'repeat', 'confirmed', 'path', 'unknown'])
def test_oversized_amber_needs_eight_clean_stationary_rechecks_from_one_reference(fault):
    from ruralav.planning.advisory import SignalRestart
    candidate = TrafficSignal(raw_state='yellow', amber_panel_at=8., lamps=[
        TrafficLamp((310, 190, 320, 211), .26, 'yellow', 'arrow', True, 25.)])
    restart = SignalRestart(8)
    for i in range(9):
        signal = TrafficSignal(amber_panel_at=8., amber_panel_verified=True)
        if i == 0 or (i == 4 and fault == 'repeat'):
            signal = candidate
        elif i == 4:
            if fault == 'missing':
                signal = TrafficSignal()
            elif fault == 'unverified':
                signal.amber_panel_verified = False
            elif fault == 'different':
                signal.amber_panel_at = 9.
            elif fault in ('unknown', 'red'):
                signal.raw_state = fault
            elif fault == 'confirmed':
                signal.state = 'yellow'
        restart.update(signal, 11.+i*.2, stopped=True, fresh=not (i == 4 and fault == 'late'),
                       stationary=not (i == 4 and fault == 'motion'), can_release=True,
                       clear=not (i == 4 and fault == 'path'), allow_amber=True)
        assert restart.pending == (i < 8 or fault != 'none')


@pytest.fixture(params=PROFILES, ids=lambda path: path.stem if path else 'camera')
def drive(request, tmp_path):
    link = camera_link(request.param, tmp_path, 'rolling', speed=7.8)
    planner = AdvisoryFSM(profile(request.param))
    simulated = carla_live_vehicle(link.options)
    index = 0

    def step(signal=None, *, kmh=0., road=True, veto=False):
        nonlocal index
        index += 1
        now = 10. + index * .125
        link.clock = lambda: now
        if simulated:
            report(link, kmh, tick=40 + index)
        frame = fresh_camera_frame(index, now, angle=0., kmh=kmh)
        frame.lane_capture_time = now - .05
        frame.calibrated = True
        frame.prediction.speed_source = 'carla_telemetry' if simulated else 'live_operator'
        frame.road.status = 'ok'
        frame.road.confidence = .95
        frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True,
                                                 restart_path_verified=road, restart_path_blocked=not road)
        frame.signal = signal or TrafficSignal()
        frame.advisory = planner.update(frame.road, [], now, True, frame.signal, kmh / 3.6,
                                        corridor_verified=road)
        if veto:
            frame.advisory.state = 'WAIT'
        link.update(frame)
        return issue(link.controller, now)

    return link, step, simulated


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('fault', ['none', 'lost', 'change', 'red', 'blocked'])
def test_sender_rechecks_the_same_panel_after_a_brake(drive, fault, paired):
    link, step, simulated = drive
    candidate = TrafficSignal(raw_state='yellow', amber_panel_at=4., lamps=[
        TrafficLamp((310, 190, 320, 211), .26, 'yellow', 'arrow', True, 25.)])
    if paired:
        candidate.lamps = [TrafficLamp((310, 190, 316, 205), .24, 'yellow', 'unknown', True, 11.),
                           TrafficLamp((319, 190, 327, 207), .22, 'off', 'unknown', True, 0.,
                                       surface_verified=True)]
    assert step(candidate) == protocol.brake(200)
    assert link._start_signal_pending
    for i in range(8):
        signal = TrafficSignal(amber_panel_at=4., amber_panel_verified=True)
        if i == 4:
            if fault == 'lost':
                signal = TrafficSignal()
            elif fault == 'change':
                signal.amber_panel_at = 4.5
            elif fault == 'red':
                signal.raw_state = 'red'
        command = step(signal, road=not (fault == 'blocked' and i == 4))
        assert command is (protocol.START if simulated and i == 7 and fault == 'none' else None)
    assert link._start_signal_pending == (fault != 'none')
    if not simulated:
        assert link.target.mode == 'hold'
        assert step(kmh=5.) is (protocol.START if fault == 'none' else None)


@pytest.mark.parametrize('scenario', ['slowing', 'just_started'])
def test_single_unresolved_yellow_rechecked_after_brake_and_road_recovery(drive, scenario):
    link, step, simulated = drive
    if scenario == 'slowing':
        assert step(kmh=8.6, road=False, veto=True) == protocol.brake(200)
        assert step(amber(), kmh=7.8, road=False) is None
        assert step(kmh=7.8, road=False) is None
    else:
        assert step(amber(.365)) == protocol.brake(200)
    assert link._start_signal_pending
    for _ in range(7):
        assert step() is None
    assert link._start_signal_pending
    command = step(kmh=0. if simulated else 5.)
    assert link.frame[2] == 'CRUISE'
    assert command is protocol.START
    assert not link._start_signal_pending


@pytest.mark.parametrize('fault', ['red', 'resolved', 'second', 'stop', 'mixed', 'same_housing', 'confirmed'])
def test_stronger_evidence_cannot_expire_after_a_brake(drive, fault):
    from ruralav.types import StopTarget
    link, step, simulated = drive
    first = amber()
    if fault == 'red':
        first.raw_state = first.lamps[0].color = 'red'
    if fault == 'resolved':
        first.lamps[0].size_px = 4.
    if fault == 'stop':
        first.stop = StopTarget('stop_line', 5.)
    if fault == 'mixed':
        first.lamps.append(TrafficLamp((320, 200, 330, 222), .7, 'red', relevant=True))
    assert step(first) == protocol.brake(200)
    if fault == 'second':
        assert step(amber()) is None
    if fault == 'confirmed':
        assert step(TrafficSignal(state='yellow', raw_state='yellow')) is None
    blank = TrafficSignal()
    if fault == 'same_housing':
        blank.lamps = [TrafficLamp(first.lamps[0].box, .7, relevant=True)]
    for i in range(14):
        assert step(blank, kmh=0. if simulated or i < 8 else 5.) is None
    assert link._start_signal_pending
    assert link.frame[2] == 'WAIT' or not simulated and link.target.mode == 'hold'


def test_overlapping_brake_needs_a_fresh_clear_path_even_after_planner_release(drive):
    link, step, simulated = drive
    assert step(amber()) == protocol.brake(200)
    for _ in range(7):
        assert step() is None
    assert step(road=False) is None
    for _ in range(7):
        assert step() is None
    assert step(veto=True) is None
    assert link._start_signal_pending
    assert step(kmh=0. if simulated else 5.) is protocol.START


@pytest.mark.parametrize('fault', ['clear', 'dark', 'missing', 'overlap', 'shift', 'resolved',
                                   'red', 'strong', 'second', 'stop', 'conflict', 'road'])
def test_intervening_countdown_requires_repeated_current_surface_evidence(drive, fault):
    from dataclasses import replace
    from ruralav.types import StopTarget

    link, step, simulated = drive
    assert step(kmh=8., veto=True) == protocol.brake(200)
    candidate = amber(.22)
    candidate.lamps[0].box = (340, 183, 354, 213)
    assert step(candidate, kmh=7.8) is None
    assert link._start_signal_pending
    box = (322, 202, 331, 220) if fault != 'overlap' else (336, 202, 345, 220)
    display = TrafficLamp(box, .25, 'yellow', 'digits', True, 20.)
    interruption = TrafficSignal(raw_state='unknown', lamps=[display])
    if fault == 'resolved':
        display.size_px = 3.
    elif fault == 'red':
        display.color = 'red'
    elif fault == 'strong':
        display.score = .8
    elif fault == 'second':
        interruption.lamps.append(replace(display, box=(320, 175, 329, 193)))
    elif fault == 'stop':
        interruption.stop = StopTarget('stop_line', 4.)
    elif fault == 'conflict':
        interruption.state = 'unknown'
    for _ in range(2):
        assert step(interruption) is None
    assert step() is None
    panel = TrafficLamp(box, .26, 'off', relevant=True, surface_verified=fault != 'dark')
    if fault == 'shift':
        panel.box = (315, 202, 324, 220)
    current = TrafficSignal(lamps=[] if fault == 'missing' else [panel])
    for i in range(7):
        assert step(current, road=fault != 'road' or i != 5) is None
    assert link._start_signal_pending
    assert step(current, kmh=0. if simulated else 5.) is (protocol.START if fault == 'clear' else None)
    assert link._start_signal_pending == (fault != 'clear')
