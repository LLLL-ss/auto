"""Exercise obstacle-stop reviews through the link and controller without a vehicle."""
from unittest.mock import Mock, patch

import pytest

from ruralav.config import carla_live_vehicle
from ruralav.planning.camera_decision import camera_decision
from ruralav.types import RoadGuidanceOutput
from ruralav.vehicle import protocol
from ruralav.vehicle.carla_status import MAX_LANE_STATUS_AGE_S
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport, TcpTransport
from test_camera_stop_stability import PROFILES, profile
from test_recovery_link_road_loss import report
from test_vehicle_link import fresh_camera_frame


class CameraRun:
    """Advance the exposure, receipt and actual send times independently."""

    def __init__(self, tmp_path, path=PROFILES[-2], *, startup=False):
        self.now, self.index = 10., 0
        self.link = VehicleLink(profile(path), DryRunTransport(), log_dir=tmp_path, clock=lambda: self.now)
        self.controller = self.link.controller
        self.link.connection = 'dry_run'
        if carla_live_vehicle(self.link.options):
            self.feedback(10., 40, 4.6)
        self._engage(startup)

    def _engage(self, startup):
        self.link.set_auto(True)
        if not startup:
            c = self.controller
            c.motion, c.gear, c.steer, c.throttle = 'rolling', 'D', 0, c.released

    def feedback(self, now, tick, kmh=0.):
        self.now = now
        report(self.link, kmh, tick=tick)

    def image(self, now, state='CRUISE', *, occupied=False, blocked=False, stamp=None,
              source='carla_telemetry', kmh=0., crosswalk=False):
        self.now = now
        self.index += 1
        frame = fresh_camera_frame(self.index, .1*self.index, state, angle=0., kmh=kmh)
        frame.lane_capture_time = now-.02 if stamp is None else stamp
        frame.prediction.speed_source = source
        frame.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True,
                                                 restart_path_verified=not blocked, restart_path_blocked=blocked)
        frame.advisory = camera_decision(frame.advisory, frame.road_guidance, frame.steering_wheel_turn,
                                         occupied_near_path=occupied, crosswalk=crosswalk)
        return self.link.update(frame).mode

    def send(self, now):
        self.now = now
        command = self.controller.poll(now)
        if command is not None:
            self.controller.sent(now)
        return command

    def brake(self):
        source = 'carla_telemetry' if carla_live_vehicle(self.link.options) else 'sensor'
        assert self.image(10.04, 'WAIT', occupied=True, blocked=True, source=source, kmh=4.6) == 'hold'
        assert self.send(10.05) == protocol.brake(self.controller.hold_brake)

    def clear_pair(self):
        self.feedback(10.12, 42)
        assert self.image(10.19) == 'hold'
        self.feedback(10.23, 43)
        assert self.image(10.35) == 'cruise'


@pytest.mark.parametrize('order', ['before', 'after'])
def test_zero_speed_and_occupied_rolling_frame_require_the_same_review_in_both_orders(tmp_path, order):
    run = CameraRun(tmp_path)
    if order == 'before':
        run.feedback(10.01, 41)
    mode = run.image(10.04, 'SLOW', occupied=True, blocked=True, kmh=4.6)
    if order == 'after':
        assert mode == 'slow'
        run.feedback(10.06, 41)
    assert run.link.target.mode == 'hold'
    assert run.send(10.08) == protocol.brake(run.controller.hold_brake)
    run.clear_pair()
    assert run.send(10.40) == protocol.START


@pytest.mark.parametrize('state', ['WAIT', 'STOP', 'SLOW'])
@pytest.mark.parametrize('before', ['exposure', 'feedback'])
def test_initial_brake_must_precede_both_speed_sample_and_exposures(tmp_path, state, before):
    run = CameraRun(tmp_path, startup=True)
    run.image(10.04, state, occupied=True, kmh=4.6)
    if state == 'STOP':
        assert run.send(10.19) == protocol.EMERGENCY_STOP
    else:
        assert run.send(10.05) == protocol.throttle(run.controller.released)
        assert run.send(10.19) == protocol.brake(run.controller.hold_brake)
    if before == 'exposure':
        run.feedback(10.21, 41)
    for i in range(2):
        stamp = 10.10+i*.07 if before == 'exposure' else None
        assert run.image(10.23+i*.10, stamp=stamp) == 'hold'
    run.feedback(10.36, 42)
    assert run.image(10.40) == 'hold'
    run.feedback(10.46, 43)
    assert run.image(10.55) == 'cruise'
    if state == 'STOP':
        assert run.send(10.60) in (None, protocol.STATUS_POLL)  # emergency delay still applies
    else:
        assert run.send(10.60) == protocol.GEAR_NEUTRAL


def test_repeated_report_cannot_move_a_prebrake_or_expired_speed_sample_forward(tmp_path):
    run = CameraRun(tmp_path)
    run.brake()
    for i in range(2):
        run.feedback(10.10+.10*i, 40, 4.6)
        assert run.image(10.16+.10*i, kmh=4.6) == 'hold'
    run.feedback(10.30, 41)
    assert run.image(10.37) == 'hold'
    expired = 10.30 + MAX_LANE_STATUS_AGE_S + .01
    run.feedback(expired, 41)
    assert run.image(expired+.04) == 'hold'
    run.feedback(expired+.10, 42)
    assert run.image(expired+.16) == 'hold'
    run.feedback(expired+.20, 43)
    assert run.image(expired+.26) == 'cruise'
    assert run.send(expired+.30) == protocol.START


@pytest.mark.parametrize('state', ['WAIT', 'STOP'])
def test_late_reply_to_prebrake_query_cannot_authorize_restart(tmp_path, state):
    run = CameraRun(tmp_path)
    c = run.controller
    assert run.image(10.035, kmh=4.6) == 'cruise'
    c.throttle = c.throttle_for['cruise']
    c.request_status()
    assert run.send(10.05) == protocol.STATUS
    run.image(10.085, state, occupied=True, blocked=True, kmh=4.6)
    if state == 'STOP':
        assert run.send(10.09) == protocol.EMERGENCY_STOP
        reply_time = 10.13
    else:
        assert run.send(10.17) == protocol.throttle(c.released)
        assert run.send(10.29) == protocol.brake(c.hold_brake)
        reply_time = 10.30
    # This is a newer measurement ID, but from the only query issued so far.
    run.feedback(reply_time, 41, 4.6)
    assert run.image(10.40, kmh=4.6) == 'hold'
    assert run.image(10.51, kmh=4.6) == 'hold'
    c.request_status()
    assert run.send(10.54) == protocol.STATUS
    run.feedback(10.63, 42)
    assert run.image(10.70) == 'hold'
    assert run.image(10.81) == 'cruise'
    if state == 'STOP':
        assert run.send(10.85) in (None, protocol.STATUS_POLL)
    else:
        assert run.send(10.85) == protocol.START


@pytest.mark.parametrize('fault', ['pause', 'reordered', 'missing', 'expired', 'repeated', 'mismatched'])
def test_interrupt_between_images_invalidates_the_first_clear_vote(tmp_path, fault):
    run = CameraRun(tmp_path)
    run.brake()
    run.feedback(10.12, 42)
    assert run.image(10.19) == 'hold'
    if fault == 'pause':
        run.link.hold('pause')
    elif fault in ('expired', 'repeated'):
        assert run.image(10.23, stamp=9.61 if fault == 'expired' else 10.19-.02) == 'hold'
    elif fault == 'mismatched':
        assert run.image(10.23, source='sensor', kmh=3.6) == 'hold'
    else:
        run.feedback(10.21, 41 if fault == 'reordered' else 43, 0. if fault == 'reordered' else '?')
    run.feedback(10.28, 44)
    assert run.image(10.35) == 'hold'
    run.feedback(10.42, 45)
    assert run.image(10.49) == 'cruise'
    assert run.send(10.51) == protocol.START


@pytest.mark.parametrize('tick,kmh', [(41, 0.), (44, '?'), (44, 16.), (43, 25.)])
def test_adverse_reply_after_clear_pair_cancels_unsent_start(tmp_path, tick, kmh):
    run = CameraRun(tmp_path)
    run.brake()
    run.clear_pair()
    run.feedback(10.37, tick, kmh)
    assert run.send(10.40) in (None, protocol.STATUS_POLL)
    assert run.controller.motion == 'braked'


@pytest.mark.parametrize('source,kmh', [('live_operator', 6.), ('constant_assumption', 6.),
                                         ('osd_csv_causal', 6.), ('osd_csv', 6.), ('carla_telemetry', 6.),
                                         ('unavailable', None), ('sensor', 0.)])
def test_live_camera_requires_local_measurement_and_respects_zero_speed_hold(tmp_path, source, kmh):
    run = CameraRun(tmp_path, PROFILES[1])
    run.brake()
    assert run.image(10.20, source=source, kmh=kmh) == 'hold'
    assert run.image(10.35, source=source, kmh=kmh) == 'hold'
    assert run.send(10.36) in (None, protocol.STATUS_POLL)
    assert run.image(10.50, source='sensor', kmh=3.6) == 'hold'
    assert run.image(10.65, source='sensor', kmh=3.6) == 'cruise'
    assert run.send(10.67) == protocol.START


def test_shifting_does_not_consume_the_obstacle_review(tmp_path):
    run = CameraRun(tmp_path)
    run.brake()
    run.controller.gear = '?'
    run.clear_pair()
    assert run.send(10.40) == protocol.GEAR_NEUTRAL
    assert run.image(10.51, 'SLOW', occupied=True, kmh=3.6) == 'hold'
    run.feedback(10.71, 44)
    assert run.image(10.80) == 'hold'
    assert run.send(11.02) in (None, protocol.STATUS_POLL)
    run.feedback(11.04, 45)
    assert run.image(11.12) == 'cruise'
    assert run.send(11.14) == protocol.GEAR_DRIVE
    run.feedback(11.32, 46)
    assert run.image(11.40, 'WAIT', occupied=True) == 'hold'
    assert run.send(11.76) in (None, protocol.STATUS_POLL)
    run.feedback(11.81, 47)
    assert run.image(11.90) == 'hold'
    run.feedback(11.96, 48)
    assert run.image(12.04) == 'cruise'
    assert run.send(12.06) == protocol.START


def test_manual_emergency_and_reengagement_cannot_reuse_a_clear_vote(tmp_path):
    run = CameraRun(tmp_path)
    run.brake()
    run.feedback(10.12, 42)
    assert run.image(10.19) == 'hold'
    run.link.emergency_stop()
    assert run.send(10.22) == protocol.EMERGENCY_STOP
    assert run.controller.estop_latched and not run.controller.engaged
    run.link.reset_emergency()
    run.link.set_auto(True)
    run.feedback(10.26, 43)
    assert run.image(10.35) == 'hold'
    run.feedback(10.42, 44)
    assert run.image(10.49) == 'cruise'
    assert run.send(10.52) == protocol.GEAR_NEUTRAL


@pytest.mark.parametrize('interruption', ['manual', 'disconnect'])
def test_reengaging_requires_new_braking_and_review(tmp_path, interruption):
    run = CameraRun(tmp_path)
    run.brake()
    run.feedback(10.12, 42)
    assert run.image(10.19) == 'hold'
    if interruption == 'manual':
        run.link.remote('left')
        assert run.send(10.22) == protocol.steer(run.controller.steer_step)
    else:
        run.link._down('lost', 'test disconnect')
        run.feedback(10.23, 43)
    assert not run.controller.engaged
    run.link.set_auto(True)
    assert run.send(10.34) == protocol.throttle(run.controller.released)
    assert run.send(10.45) == protocol.brake(run.controller.hold_brake)
    run.feedback(10.49, 44)
    assert run.image(10.55) == 'hold'
    run.feedback(10.62, 45)
    assert run.image(10.70) == 'cruise'
    assert run.send(10.74) == protocol.GEAR_NEUTRAL


def test_retry_waits_for_measurement_and_images_after_successful_brake(tmp_path):
    run = CameraRun(tmp_path)
    c = run.controller
    assert run.image(10.04, 'WAIT', occupied=True, blocked=True) == 'hold'
    assert c.poll(10.05) == protocol.brake(c.hold_brake)
    c.failed(10.07)
    run.feedback(10.14, 42)
    assert run.image(10.20) == run.image(10.46) == 'hold'
    assert run.send(10.62) == protocol.brake(c.hold_brake)
    assert run.image(10.68) == run.image(10.79) == 'hold'
    run.feedback(10.85, 43)
    assert run.image(10.91) == 'hold'
    run.feedback(11.00, 44)
    assert run.image(11.06) == 'cruise'
    assert run.send(11.09) == protocol.START


def test_repeated_emergency_brake_invalidates_the_earlier_speed_and_clear_image(tmp_path):
    run = CameraRun(tmp_path)
    run.controller.estop_repeat = 2
    assert run.image(10.04, 'STOP', occupied=True, blocked=True, kmh=4.6) == 'estop'
    assert run.send(10.05) == protocol.EMERGENCY_STOP
    run.feedback(10.10, 42)
    assert run.image(10.12) == 'hold'
    assert run.send(10.17) == protocol.EMERGENCY_STOP
    assert run.image(10.23) == 'hold'
    run.feedback(10.26, 43)
    assert run.image(10.31) == 'hold'
    run.feedback(10.36, 44)
    assert run.image(10.42) == 'cruise'
    assert run.send(10.44) in (None, protocol.STATUS_POLL)
    assert run.controller.motion == 'estop'


def test_watchdog_braking_on_occupied_image_requires_review(tmp_path):
    run = CameraRun(tmp_path)
    assert run.image(10.04, 'SLOW', occupied=True, blocked=True, kmh=4.6) == 'slow'
    assert run.send(10.71) == protocol.brake(run.controller.hold_brake)
    run.feedback(10.79, 42)
    assert run.image(10.87) == 'hold'
    assert run.send(10.89) in (None, protocol.STATUS_POLL)
    run.feedback(10.94, 43)
    assert run.image(11.02) == 'cruise'
    assert run.send(11.06) == protocol.START


def test_new_occupied_stop_during_start_send_survives_completion(tmp_path):
    run = CameraRun(tmp_path)
    run.brake()
    run.clear_pair()
    assert run.controller.poll(10.40) == protocol.START
    assert run.image(10.41, 'WAIT', occupied=True) == 'hold'
    run.controller.sent(10.42)
    assert run.image(10.48, kmh=4.6) == 'hold'
    assert run.send(10.54) == protocol.throttle(run.controller.released)
    assert run.send(10.68) == protocol.brake(run.controller.hold_brake)
    run.feedback(10.80, 45)
    assert run.image(10.86) == 'hold'
    run.feedback(10.92, 46)
    assert run.image(10.99) == 'cruise'
    assert run.send(11.03) == protocol.START


def status_line(frame, speed=0., *, stamp=None):
    stamp = frame*100 if stamp is None else stamp
    return (f'STA G=D Y=254 X=0 T=M V={speed} SER=SIM CARLA=1 NAV=0 HIT=0 BLOCK=none '
            f'FRAME={frame} LANE=1 VTL=14 UPPER=1 CTRL=NET HUMAN=0 STAMP={stamp}\r\n').encode('ascii')


class WireRun(CameraRun):
    """Run the real polling loop one turn at a time with a scripted socket."""

    def __init__(self, tmp_path):
        self.now, self.index = 9.70, 0
        cfg = profile(PROFILES[-2])
        transport = TcpTransport(cfg['vehicle']['transport'])
        self.socket = transport.sock = Mock()
        self.link = VehicleLink(cfg, transport, log_dir=tmp_path, clock=lambda: self.now)
        self.controller = self.link.controller
        self.link.connection = 'checking'
        assert self.tick(9.80, query=True) == protocol.STATUS.text
        self.tick(9.89, status_line(40, 4.6))
        assert self.link.connection == 'online'
        self._engage(startup=False)

    def tick(self, now, packet=b'', *, query=False):
        def clock():
            self.link._stop = True  # finish this turn, then yield to the test clock
            return now

        self.now = now
        if query:
            self.controller.request_status()
        if packet is None:
            chunks = [b'']  # A peer close differs from an empty non-blocking read.
        elif isinstance(packet, OSError):
            chunks = [packet]
        else:
            chunks = [packet[i:i+4096] for i in range(0, len(packet), 4096)]
        self.socket.recv.side_effect = [*chunks, BlockingIOError]
        self.socket.sendall.reset_mock()
        self.link._stop = False
        self.link._wake.set()
        with patch.object(self.link, 'clock', clock), patch('socket.create_connection', side_effect=AssertionError):
            self.link._serve()
        if self.socket.sendall.called:
            return self.socket.sendall.call_args.args[0].strip().decode('ascii')

    def query_then_brake(self):
        assert self.image(10.035, kmh=4.6) == 'cruise'
        self.controller.throttle = self.controller.throttle_for['cruise']
        assert self.tick(10.05, query=True) == protocol.STATUS.text
        assert self.image(10.085, 'WAIT', occupied=True, blocked=True, kmh=4.6) == 'hold'
        assert self.tick(10.17) == protocol.throttle(self.controller.released).text
        assert self.tick(10.29) == protocol.brake(self.controller.hold_brake).text

    def brake_then_query(self):
        assert self.image(10.04, 'WAIT', occupied=True, blocked=True, kmh=4.6) == 'hold'
        assert self.tick(10.05) == protocol.brake(self.controller.hold_brake).text
        assert self.tick(10.17, query=True) == protocol.STATUS.text

    def reconnect(self, now):
        self.now = now
        with patch.object(self.link, '_thread', Mock(is_alive=Mock(return_value=True))):
            self.link.connect()


@pytest.mark.parametrize('prefix', [status_line(40, 4.6), b'STA G=D Y=254 X=0\r\n'], ids=['repeat', 'summary'])
def test_unmatched_extra_reply_cannot_turn_prebrake_query_into_new_measurement(tmp_path, prefix):
    run = WireRun(tmp_path)
    run.query_then_brake()
    run.tick(10.31, prefix + status_line(41, 4.6))
    assert run.image(10.40, kmh=4.6) == 'hold'
    assert run.image(10.51, kmh=4.6) == 'hold'
    assert run.tick(10.54) != protocol.START.text


@pytest.mark.parametrize('first_frame', [40, 41])
def test_two_queries_across_brake_can_be_answered_in_one_tcp_read(tmp_path, first_frame):
    run = WireRun(tmp_path)
    run.query_then_brake()
    run.tick(10.31)
    assert run.tick(10.41, query=True) == protocol.STATUS.text
    # A new server response can have the same camera frame as the prior response.
    run.tick(10.50, status_line(first_frame, 4.6, stamp=4100) + status_line(42))
    assert run.image(10.55) == 'hold'
    assert run.image(10.62) == 'cruise'
    assert run.tick(10.66) == protocol.START.text


def test_replayed_server_stamp_cannot_consume_another_query(tmp_path):
    run = WireRun(tmp_path)
    run.query_then_brake()
    run.tick(10.31)
    assert run.tick(10.41, query=True) == protocol.STATUS.text
    # The first line exactly repeats the reply already received on connection.
    run.tick(10.50, status_line(40, 4.6) + status_line(41, 4.6))
    assert run.image(10.55, kmh=4.6) == 'hold'
    assert run.image(10.62, kmh=4.6) == 'hold'
    assert run.tick(10.67, query=True) == protocol.STATUS.text
    run.tick(10.76, status_line(42))
    assert run.image(10.82) == 'hold'
    assert run.image(10.92) == 'cruise'
    assert run.tick(10.96) == protocol.START.text


def test_status_rejection_completes_only_its_own_query(tmp_path):
    run = WireRun(tmp_path)
    run.query_then_brake()
    run.tick(10.31, b'ERR AT+STA device unavailable\r\n')
    assert run.tick(10.41, query=True) == protocol.STATUS.text
    run.tick(10.50, status_line(41))
    assert run.image(10.55) == 'hold'
    assert run.image(10.62) == 'cruise'
    assert run.tick(10.66) == protocol.START.text


def test_query_overflow_cannot_shift_a_prebrake_batch_past_emergency_stop(tmp_path):
    run = WireRun(tmp_path)
    run.brake_then_query()
    # Feed 64 status requests before the next read. The sender prioritises
    # commands, including an emergency stop, over a due network read.
    for i in range(1, 64):
        assert run.tick(10.17 + .11*i, query=True) == protocol.STATUS.text
    assert run.image(17.12, 'STOP', occupied=True, blocked=True) == 'estop'
    assert run.tick(17.14) == protocol.EMERGENCY_STOP.text
    run.tick(17.26, query=True)
    run.tick(17.33, b''.join(status_line(frame) for frame in range(41, 105)))
    if run.controller.engaged:
        assert run.image(17.40) == 'hold'
        assert run.image(17.52) == 'hold'


@pytest.mark.parametrize('arrival', [10.91, 11.17], ids=['expires-before-start', 'expired-on-receipt'])
def test_network_grace_does_not_renew_speed_for_obstacle_restart(tmp_path, arrival):
    run = WireRun(tmp_path)
    run.brake_then_query()
    # The TCP connection can survive these empty reads, but the speed cannot.
    for now in (10.26, 10.40, 10.49, 10.61, 10.71, 10.82):
        run.tick(now)
    if arrival > 11.:
        run.tick(10.91)
        run.tick(11.08)
    run.tick(arrival, status_line(41))
    assert run.image(arrival+.03) == 'hold'
    run.image(arrival+.05)
    assert run.tick(arrival+.11) != protocol.START.text


@pytest.mark.parametrize('packet', [status_line(42, 19.), None, ConnectionResetError(),
                                    status_line(42).replace(b'HIT=0', b'HIT=1'),
                                    status_line(42).replace(b'UPPER=1', b'UPPER=0')],
                         ids=['speed', 'eof', 'reset', 'collision', 'revoked'])
def test_queued_tcp_veto_precedes_start_in_same_send_slot(tmp_path, packet):
    run = WireRun(tmp_path)
    run.brake_then_query()
    run.tick(10.26, status_line(41))
    assert run.tick(10.40, query=True) == protocol.STATUS.text
    assert run.image(10.50) == 'hold'
    assert run.image(10.51) == 'cruise'
    assert run.tick(10.52, packet) != protocol.START.text
    assert run.controller.motion != 'rolling'


@pytest.mark.parametrize('state,kmh,zebra,expected', [
    ('CRUISE', 12., False, 'coast'), ('SLOW', 9., False, 'coast'),
    ('CRUISE', 9.7, True, 'slow'), ('CRUISE', 11., True, 'coast'),
])
def test_speed_limit_in_start_slot_matches_feedback_before_exposure(tmp_path, state, kmh, zebra, expected):
    for early in (True, False):
        run = WireRun(tmp_path)
        run.brake_then_query()
        run.tick(10.26, status_line(41))
        assert run.tick(10.40, query=True) == protocol.STATUS.text
        if early:
            run.tick(10.49, status_line(42, kmh))
        assert run.image(10.50, state, crosswalk=zebra) == 'hold'
        run.image(10.51, state, crosswalk=zebra)
        c = run.controller
        clocks = c._target_time, c._steer_time, c._target.valid_until
        sent = run.tick(10.52, b'' if early else status_line(42, kmh))
        assert run.link.target.mode == c._target.mode == expected
        assert (c._target_time, c._steer_time, c._target.valid_until) == clocks
        if expected == 'coast':
            assert sent != protocol.START.text
            assert run.tick(10.66, query=True) == protocol.STATUS.text
            assert run.tick(10.78, status_line(43, 0.)) != protocol.START.text
            assert c._target.mode == 'coast'
        else:
            assert c._target.throttle_floor >= 219


def test_missing_start_ack_then_veto_cannot_assume_brake_stayed_on(tmp_path):
    run = CameraRun(tmp_path, PROFILES[1])
    c = run.controller
    assert run.image(10.04, 'WAIT', source='live_operator', kmh=4.6) == 'hold'
    assert run.send(10.05) == protocol.brake(c.hold_brake)
    assert run.image(10.17, source='live_operator', kmh=4.6) == 'cruise'
    assert c.poll(10.20) == protocol.START
    c.failed(10.22)
    assert run.image(10.23, source='live_operator', kmh=4.6) == 'hold'
    assert run.send(10.78) == protocol.throttle(c.released)
    assert run.send(10.91) == protocol.brake(c.hold_brake)


def test_blocked_status_write_cannot_freshen_a_reply_sampled_during_send(tmp_path):
    run = WireRun(tmp_path)
    assert run.image(10.04, 'WAIT', occupied=True, blocked=True, kmh=4.6) == 'hold'
    assert run.tick(10.05) == protocol.brake(run.controller.hold_brake).text
    run.controller.request_status()
    assert run.controller.poll(10.17).kind == 'status'
    run.controller.sent(11.17)
    run.now = 11.27
    run.link._consume_reply(status_line(41).decode(), False)
    assert run.link._camera_feedback(run.now).veto
    assert run.image(11.35) == run.image(11.46) == 'hold'
    assert run.tick(11.48) != protocol.START.text


@pytest.mark.parametrize('pause', [True, False])
@pytest.mark.parametrize('success', [True, False])
def test_veto_while_start_is_being_sent_requires_release_and_brake(tmp_path, pause, success):
    run = CameraRun(tmp_path)
    c = run.controller
    assert run.image(10.04, 'WAIT', kmh=4.6) == 'hold'
    assert run.send(10.05) == protocol.brake(c.hold_brake)
    run.feedback(10.10, 41)
    assert run.image(10.17) == 'cruise'
    assert c.poll(10.20) == protocol.START
    if pause:
        run.now = 10.21
        run.link.hold('pause')
    else:
        assert run.image(10.21, 'WAIT') == 'hold'
    assert run.image(10.215) == 'hold'
    (c.sent if success else c.failed)(10.22)
    run.feedback(10.25, 43)
    assert run.image(10.28, kmh=4.6) == 'hold'
    assert run.send(10.78) == protocol.throttle(c.released)
    assert run.send(10.91) == protocol.brake(c.hold_brake)
    run.feedback(10.94, 44)
    assert run.image(10.96, stamp=10.89) == 'hold'
    assert run.image(11.03) == 'cruise'


def test_ordinary_camera_cannot_restart_while_rechecking_connection(tmp_path):
    run = CameraRun(tmp_path, PROFILES[1])
    assert run.image(10.04, 'WAIT', source='live_operator', kmh=9.) == 'hold'
    assert run.send(10.05) == protocol.brake(run.controller.hold_brake)
    with patch.object(run.link, '_thread', Mock(is_alive=Mock(return_value=True))):
        run.link.connect()
    assert run.link.connection == 'checking'
    for t in (10.20, 10.30):
        assert run.image(t, source='live_operator', kmh=9.) == 'hold'
    assert run.send(10.43) != protocol.START


def test_rechecking_an_active_connection_cancels_an_unsent_start(tmp_path):
    run = WireRun(tmp_path)
    run.brake_then_query()
    run.tick(10.26, status_line(41))
    assert run.image(10.31) == 'hold'
    assert run.image(10.34) == 'cruise'
    run.reconnect(10.37)
    assert run.tick(10.50) != protocol.START.text
    assert run.controller.motion != 'rolling'


@pytest.mark.parametrize('failure', ['eof', 'read', 'write'])
def test_tcp_disconnect_does_not_carry_a_speed_sample_to_a_new_connection(tmp_path, failure):
    run = WireRun(tmp_path)
    run.brake_then_query()
    run.tick(10.26, status_line(41))
    if failure == 'write':
        run.socket.sendall.side_effect = ConnectionResetError()
        run.tick(10.40, query=True)
    else:
        assert run.tick(10.40, query=True) == protocol.STATUS.text
        run.tick(10.49, None if failure == 'eof' else ConnectionResetError())
    assert run.link.transport.sock is None
    assert run.link._camera_feedback(run.now).veto
    assert not run.controller.engaged


@pytest.mark.parametrize('stamp', [4100, 4200], ids=['replayed-stamp', 'new-query-same-frame'])
def test_contradictory_speed_on_same_frame_cannot_lift_a_veto(tmp_path, stamp):
    run = WireRun(tmp_path)
    run.brake_then_query()
    run.tick(10.26, status_line(41, 19.))
    assert run.tick(10.40, query=True) == protocol.STATUS.text
    run.tick(10.49, status_line(41, 0., stamp=stamp))
    assert run.image(10.55) == 'hold'
    assert run.image(10.63) == 'hold'
    assert run.tick(10.68, query=True) == protocol.STATUS.text
    run.tick(10.77, status_line(42, stamp=4300))
    assert run.image(10.82) == 'hold'
    assert run.image(10.94) == 'cruise'
    assert run.tick(10.97) == protocol.START.text


def test_tcp_line_fragments_cannot_leave_fresh_speed_permanently_behind(tmp_path):
    run = WireRun(tmp_path)
    run.brake_then_query()
    tail = b''
    for i in range(6):
        now = 10.17 + .22*i
        if i:
            assert run.tick(now, query=True) == protocol.STATUS.text
        line = status_line(41 + i)
        # Read the previous line's tail and part of the next one. After
        # four split replies, return one complete line per query again.
        cut = 45 if i < 4 else len(line)
        run.tick(now + .09, tail + line[:cut])
        tail = line[cut:]
    assert run.image(11.42) == 'hold'
    assert run.image(11.53) == 'cruise'
    assert run.tick(11.58) == protocol.START.text


@pytest.mark.parametrize('requery', [False, True])
def test_active_reconnect_cannot_relabel_queued_reply_as_postbrake(tmp_path, requery):
    run = WireRun(tmp_path)
    run.query_then_brake()
    run.reconnect(10.30)
    if requery:
        run.tick(10.42)
    run.tick(10.52 if requery else 10.31, status_line(41))
    if run.controller.engaged:
        assert run.image(10.55) == 'hold'
        assert run.image(10.62) == 'hold'
    assert run.tick(10.67) != protocol.START.text


@pytest.mark.parametrize('state', ['CRUISE', 'WAIT', 'STOP'])
def test_old_all_clear_cannot_renew_caution_or_hide_a_stop(tmp_path, state):
    run = WireRun(tmp_path)
    assert run.image(10.10, 'SLOW', occupied=True, blocked=True, kmh=4.6) == 'slow'
    original = run.link.target
    assert run.image(10.20, kmh=4.6, stamp=10.08) == 'slow'
    assert run.link.target == original
    mode = run.image(10.25, state, kmh=4.6, stamp=10.05)
    if state == 'CRUISE':
        assert mode == 'slow' and run.link.target == original
        assert run.tick(10.70) == protocol.brake(run.controller.hold_brake).text
    elif state == 'WAIT':
        assert mode == 'hold'
        assert run.tick(10.31) == protocol.brake(run.controller.hold_brake).text
    else:
        assert mode == 'estop'
        assert run.tick(10.31) == protocol.EMERGENCY_STOP.text
