"""Replay a stop on a bend. The steering actuator may centre itself on AT+B1."""
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.types import RoadGuidanceOutput, TrafficSignal
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.simulator import SimulatedVehicle
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_vehicle_link import fresh_camera_frame


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('turn, auto_center', [(15, True), (-15, True), (15, False)])
def test_obstacle_clears_on_bend_and_steering_is_reestablished_before_restart(path, turn, auto_center, tmp_path):
    cfg = profile(path)
    cfg['vehicle']['transport']['dry_run'] = True
    now = 0.
    link = VehicleLink(cfg, DryRunTransport(), clock=lambda: now, log_dir=tmp_path)
    measured = carla_live_vehicle(link.options)
    car = SimulatedVehicle()
    car.gear, car.steer, car.throttle, car.brake = 'D', turn, 180, 0
    car.speed_mps = 7.9 / 3.6

    def report(tick):
        line = car.status().partition(' V=')[0] + ' UPPER=1 CTRL=NET'
        if measured:
            line += (f' V={car.speed_mps*3.6:.1f} SER=SIM CARLA=1 NAV=0 LANE=1'
                     f' HIT=0 BLOCK=none VTL=14 FRAME={tick}')
        link._consume_reply(line, visible=False, query_completed=True)

    report(0)
    link.set_auto(True)
    c = link.controller
    c.motion, c.gear, c.steer, c.throttle, c.brake = 'rolling', 'D', turn, 180, 0
    angle = turn * 15. / link.options['steering']['units_per_front_wheel_deg']
    for tick in range(6, 451):
        now = tick / 50.
        car.advance(now)
        if tick % 6 == 0:
            # A passing vehicle first occludes the road, then leaves. Keep the
            # road unavailable for longer than the automatic stop-release delay.
            state = 'STOP' if tick < 72 else 'WAIT' if tick < 222 else 'CRUISE'
            clear = state == 'CRUISE'
            f = fresh_camera_frame(tick, now, state, angle=angle, valid=clear,
                                   kmh=car.speed_mps*3.6 if measured else 7.9)
            f.prediction.speed_source = 'carla_telemetry' if measured else 'live_operator'
            f.lane_capture_time = now - .08
            f.signal = TrafficSignal()
            f.road_guidance = RoadGuidanceOutput(valid=clear, vehicle_anchored=clear,
                                                 restart_path_verified=clear)
            link.update(f)
        command = c.poll(now)
        if command is None:
            continue
        if command is protocol.START:
            assert car.steer == turn == c.steer_goal
        car.handle(command.text, now)
        c.sent(now)
        if command is protocol.EMERGENCY_STOP and auto_center:
            # The recorded stop returned G=N, T=M after T=L15. The protocol
            # simulator itself normally preserves the pre-brake angle.
            car.steer = 0
        elif command.kind == 'status':
            report(tick)

    actions = [(t, cmd) for t, cmd in car.received if cmd != 'AT+STA']
    assert actions[0] == (.12, 'AT+B1')
    assert [cmd for t, cmd in actions if t < 4.44] == ['AT+B1'] * c.estop_repeat
    assert [cmd for _, cmd in actions if cmd in ('AT+B249', 'AT+D249', 'AT+C200')] == [
        'AT+B249', 'AT+D249', 'AT+C200']
    start = next(t for t, cmd in actions if cmd == 'AT+C200')
    turns = [(t, protocol.parse(cmd).value) for t, cmd in actions if t < start and cmd.startswith('AT+T')]
    assert turns[0][1] == 0 and turns[-1][1] == turn
    assert all(tb - ta >= c.steer_interval - 1e-9 and abs(b - a) <= c.steer_step
               for (ta, a), (tb, b) in zip(turns, turns[1:]))
    assert c.motion == 'rolling' and not car.violations and not car.warnings
