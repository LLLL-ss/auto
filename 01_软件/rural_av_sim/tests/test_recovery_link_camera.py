"""Replay a camera stop and restart against the AT protocol, with no I/O."""
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.types import RoadGuidanceOutput, TrafficSignal
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.simulator import SimulatedVehicle
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_vehicle_link import fresh_camera_frame


def replay(path, tmp_path, interrupt=None):
    cfg = profile(path)
    cfg['vehicle']['transport']['dry_run'] = True
    vehicle = SimulatedVehicle()
    now = 0.
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path, clock=lambda: now)
    carla = carla_live_vehicle(link.options)
    controller = link.controller
    pending = []
    unexpected_holds = []

    def reply(tick):
        status = vehicle.status().partition(' V=')[0] + ' UPPER=1 CTRL=NET'
        if carla:
            status += (f' V={vehicle.speed_mps*3.6:.1f} SER=SIM CARLA=1 NAV=0 LANE=1'
                       f' HIT=0 BLOCK=none VTL=14 FRAME={tick}')
        link._consume_reply(status, visible=False, query_completed=True)

    reply(0)
    link.set_auto(True)
    for tick in range(1, 501):
        now = tick / 50.
        vehicle.advance(now)
        if pending and now >= pending[0]:
            pending.pop(0)
            if not (interrupt == 'no_reply' and now >= 6.):
                reply(tick)
        if tick == 300:
            if interrupt == 'manual':
                controller.emergency_stop(now)
            if interrupt == 'takeover':
                controller.take_over(now)
            if interrupt == 'disconnect':
                controller.link_lost()
        if tick % 6 == 0:
            # STOP for a passing car, then WAIT for new pavement observations.
            # Only the simulator reports measured standstill.
            state = 'STOP' if 3. <= now < 4.44 else 'WAIT' if 4.44 <= now < 6. else 'CRUISE'
            status = link._fresh_carla_status() if carla else None
            speed = (status.speed_kmh if status else None) if carla else 7.9
            frame = fresh_camera_frame(tick, now, state, kmh=speed, angle=65. if now >= 6. else 0.)
            if speed is not None:
                frame.prediction.speed_source = 'carla_telemetry' if carla else 'live_operator'
            frame.lane_capture_time = now - .08
            frame.road_guidance = RoadGuidanceOutput(valid=state == 'CRUISE', vehicle_anchored=True,
                                                     restart_path_verified=True)
            frame.signal = TrafficSignal()
            if now >= 6. and interrupt == 'stale':
                frame.lane_capture_time -= 1.
            if now >= 6. and interrupt == 'red':
                frame.signal = TrafficSignal(raw_state='red', state='red')
            link.update(frame)
            if state == 'CRUISE' and link.target.mode == 'hold':
                unexpected_holds.append((now, link.target.reason))
        command = controller.poll(now)
        if command is not None:
            vehicle.handle(command.text, now)
            controller.sent(now)
            if command.kind == 'status':
                pending.append(now + link.return_delay)
    assert not vehicle.violations and not vehicle.warnings
    return vehicle.received, unexpected_holds


@pytest.mark.parametrize('path', PROFILES)
def test_camera_restart_keeps_status_fresh_through_gear_and_steering_waits(path, tmp_path):
    commands, holds = replay(path, tmp_path)
    assert not holds
    starts = [t for t, cmd in commands if cmd == 'AT+C200']
    assert len(starts) == 2 and starts[0] < 3. and starts[1] > 6.
    assert (3., 'AT+B1') in commands
    for i, start in enumerate(starts):
        neutral = [t for t, cmd in commands if cmd == 'AT+B249'][i]
        drive = [t for t, cmd in commands if cmd == 'AT+D249'][i]
        assert .6 - 1e-9 <= drive - neutral < .66 and start - drive >= .6 - 1e-9
        assert any(neutral < t < start and cmd == 'AT+STA' for t, cmd in commands)


@pytest.mark.parametrize('interrupt', ['manual', 'takeover', 'disconnect', 'stale', 'red', 'no_reply'])
def test_rechecking_status_never_authorizes_a_blocked_restart(interrupt, tmp_path):
    commands, _ = replay(PROFILES[-1], tmp_path, interrupt)
    assert (3., 'AT+B1') in commands
    assert not any(t > 3. and cmd == 'AT+C200' for t, cmd in commands)
