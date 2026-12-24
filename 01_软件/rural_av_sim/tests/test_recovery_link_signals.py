"""The same visible stop bar must produce the same AT command from either detector."""
import numpy as np
import pytest

from ruralav.config import carla_live_vehicle
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, RoadGuidanceOutput, StopTarget, TrafficSignal
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_camera_stop_stability import PROFILES, profile
from test_vehicle_link import fresh_camera_frame


def drive(path, tmp_path, kind, *, speed=8.6, current=None, distance=8.2, source=None, color='red', defect=None):
    cfg = profile(path)
    cfg['vehicle']['transport']['dry_run'] = True
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path, clock=lambda: 10.)
    sim = carla_live_vehicle(link.options)
    measured = current if current is not None else speed
    if sim:
        link._consume_reply(f'STA G=D Y=170 X=0 T=M V={measured} SER=SIM UPPER=1 CTRL=NET '
                            'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=40 VTL=14', visible=False)
    else:
        link.connection = 'dry_run'
    link.set_auto(True)
    controller = link.controller
    controller.motion, controller.gear, controller.throttle, controller.steer = 'rolling', 'D', 170, 0
    f = fresh_camera_frame(1, .125, kmh=speed)
    f.calibrated = True
    f.lane_capture_time = 9.9
    f.prediction.speed_source = source or ('carla_telemetry' if sim else 'live_operator')
    f.road.status = 'ok'
    band = np.array([[2., -1.], [9., -1.], [9., 1.], [2., 1.]])
    f.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, polygon_ground=band)
    if kind == 'zebra':
        f.signal = TrafficSignal()
    elif kind == 'miss':
        f.signal = TrafficSignal(state='red', raw_state='none', observation_age_s=.2,
                                 stop=VisualStop('none', approach=True, coast_range_m=32.))
    elif kind == 'crossing':
        f.signal = TrafficSignal(state=color, raw_state=color,
                                 stop=VisualStop('crosswalk', distance, approach=True))
    elif kind == 'pair':
        f.signal = TrafficSignal(state=color, raw_state=color, stop=VisualStop('none', approach=True),
                                 light_distance_m=32.)
    else:
        if kind == 'tracked':
            stop = VisualStop('stop_line', distance, approach=True)
        else:
            stop = StopTarget('lead_vehicle' if kind == 'queue' else 'stop_line', distance)
        f.signal = TrafficSignal(state=color, raw_state=color, stop=stop, stop_measured=kind == 'measured')
    if kind == 'cut_in':
        f.obstacles = [Obstacle(234, 'car', .92, (240., 200., 420., 430.),
                                zone='near', in_corridor=True, x_m=1.7)]
    f.advisory = AdvisoryFSM(cfg).update(f.road, f.obstacles, f.t_s, True, f.signal,
                                          speed/3.6, corridor_verified=True)
    f.advisory.crosswalk = True
    if kind == 'zebra':
        f.advisory.state, f.advisory.crosswalk_only = 'SLOW', True
    if defect == 'expired':
        f.lane_capture_time = 9.
    elif defect == 'missing_band':
        f.road_guidance.polygon_ground = None
    elif defect == 'cached_guide':
        f.road_guidance.observation_age_s = .2
    elif defect == 'stale_lamp':
        f.signal.observation_age_s = .2
    elif defect == 'bad_speed':
        f.prediction.raw_speed_mps = float('nan')
    elif defect == 'unconfirmed_range':
        f.signal.stop_measured = False
    link.update(f)
    commands = []
    for now in (10., 10.12):
        command = controller.poll(now)
        if command is not None:
            if command.kind != 'status':
                commands.append(command.text)
            controller.sent(now)
    return link.target, commands


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('kind', ['miss', 'crossing'])
def test_one_miss_only_coasts_and_zebra_needs_measured_vehicle_speed(path, kind, tmp_path):
    target, commands = drive(path, tmp_path, kind, speed=4.5, distance=15.)
    if path in PROFILES[:2]:
        assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']
    elif kind == 'miss':
        assert target.mode == 'coast' and commands == ['AT+Y254']
    else:
        assert target.mode == 'slow' and not target.throttle_floor
    target, commands = drive(path, tmp_path, kind, speed=4.5, distance=15., current=0.)
    assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('kind', ['tracked', 'measured', 'pair'])
@pytest.mark.parametrize('color', ['red', 'yellow'])
def test_hold_without_speed_feedback_or_coast_to_a_measured_bar(path, kind, color, tmp_path):
    target, commands = drive(path, tmp_path, kind, color=color)
    if path in PROFILES[:2]:
        # The live camera has an operator setting, not a calibrated speed sensor.
        assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']
    else:
        assert target.mode == 'coast' and commands == ['AT+Y254']
        assert target.valid_until == pytest.approx(10.5)


@pytest.mark.parametrize('kind', ['tracked', 'measured'])
def test_low_speed_approach_does_not_use_zebra_throttle_or_restart_from_rest(kind, tmp_path):
    target, commands = drive(PROFILES[-1], tmp_path, kind, speed=4.5)
    assert target.mode == 'slow' and not target.throttle_floor
    target, commands = drive(PROFILES[-1], tmp_path, kind, speed=4.5, current=0.)
    assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']
    target, commands = drive(PROFILES[-1], tmp_path, kind, speed=4.5, source='live_operator')
    assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']


@pytest.mark.parametrize('kind', ['tracked', 'measured'])
def test_faster_feedback_while_processing_rechecks_stopping_distance(kind, tmp_path):
    # A 4 m gap is acceptable at 4.5 km/h but insufficient at 10 km/h.
    target, commands = drive(PROFILES[-1], tmp_path, kind, speed=4.5, current=10., distance=4.)
    assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']


@pytest.mark.parametrize('defect', ['expired', 'missing_band', 'cached_guide', 'stale_lamp', 'bad_speed',
                                    'unconfirmed_range'])
def test_stop_approach_requires_current_path_speed_and_lamp(defect, tmp_path):
    target, commands = drive(PROFILES[-1], tmp_path, 'measured', defect=defect)
    assert target.mode == 'hold' and commands == ['AT+Y254', 'AT+B200']


@pytest.mark.parametrize('kind,expected', [('queue', 'hold'), ('cut_in', 'estop'),
                                           ('zebra', 'slow'), ('measured', 'hold')])
def test_stop_bar_does_not_override_crossing_or_obstacle_response(kind, expected, tmp_path):
    target, commands = drive(PROFILES[-1], tmp_path, kind, distance=2.3)
    assert target.mode == expected
    if kind == 'zebra':
        assert target.throttle_floor >= 219
    else:
        assert commands == (['AT+B1'] if expected == 'estop' else ['AT+Y254', 'AT+B200'])
