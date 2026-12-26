"""Local CARLA lane following, with synthetic camera images and a disconnected transport."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ruralav import config
from ruralav.perception.local_lane import LaneCamera
from ruralav.planning.local_cruise import LocalCruise
from ruralav.types import Advisory, FrameResult, Obstacle, PredictionOutput, RoadGeometry, SteeringOutput, TrafficSignal
from ruralav.vehicle.carla_status import parse_carla_status
from ruralav.vehicle.link import VehicleLink


PROFILE = Path(__file__).resolve().parents[3] / 'CARLA' / 'client_lane.yaml'
REPLY = 'STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 HIT=0 BLOCK=none FRAME=12 LANE=1 VTL=14'


def road_image(curvature=0., sides=(-1, 1)):
    image = np.full((480, 640, 3), 45, dtype=np.uint8)
    for pixel_row in range(258, 430):
        depth = 1.35 * 268.511 / (pixel_row - 240)
        for side in sides:
            center = 320 + 268.511 * (1.75 * side + curvature * depth**2) / depth
            radius = max(1, round(268.511 * .06 / depth))
            cv2.line(image, (round(center)-radius, pixel_row), (round(center)+radius, pixel_row), (225, 225, 225))
    return image


def frame(index, state='CRUISE', **kwargs):
    return FrameResult(index, index * .2, RoadGeometry(status='ok'), SteeringOutput(),
                       advisory=Advisory(state, state),
                       prediction=PredictionOutput(raw_speed_mps=0., speed_source='carla_telemetry'), **kwargs)


def confirmed(follower, image):
    frames = [follower.update(image, frame(index), 20., True) for index in range(3)]
    assert [result.advisory.state for result in frames[:2]] == ['WAIT', 'WAIT']
    assert frames[2].steering_wheel_turn.valid
    return frames[2]


@pytest.mark.parametrize('bend', [-.017, 0., .017])
def test_camera_turn_and_direction(bend):
    image = road_image(bend)
    lane = LaneCamera().estimate(image)
    assert lane.valid and lane.center(7.) == pytest.approx(49 * bend, abs=.1)
    result = confirmed(LocalCruise(), image)
    assert result.road_guidance.target_y_m == pytest.approx(-49 * bend, abs=.1)
    if bend:
        assert result.steering_wheel_turn.angle_deg * bend < 0


def test_shared_camera_steering_confirms_three_fresh_samples_at_4_4_hz():
    """The real camera and CARLA share a 0.7-second low-speed observation window."""
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    from ruralav.planning.marked_lane import MarkedLane
    from ruralav.geometry.camera import CameraModel

    cfg = config.load_config()
    cam = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
    lane = MarkedLane(cfg, cam, {})
    estimator = CorridorSteeringEstimator(cfg)
    image = road_image(.017)
    results = []
    for t in (0., .228, .456):
        guide = lane.update(image, np.ones((480, 640), np.float32), t, 1.4, False)
        motion = replace(frame(round(t*100), 'CRUISE').prediction,
                         valid=True, speed_mps=1.4, raw_speed_mps=1.4,
                         confidence=.9, motion_observation_status='observed',
                         yaw_rate_deg_s=-1., yaw_rate_std_deg_s=.05,
                         speed_source='osd_csv_causal')
        results.append(estimator.update(motion, t, guide))
    assert not results[0].valid and not results[1].valid
    assert results[2].valid and results[2].source == 'steering_wheel_corridor'


@pytest.mark.parametrize('image', [None, np.zeros((360, 640, 3), np.uint8), road_image(sides=()),
                                    road_image(sides=(1,)), road_image(sides=(-1,))])
def test_invalid_camera_frame_clears_confirmation(image):
    follower = LocalCruise()
    confirmed(follower, road_image())
    result = follower.update(image, frame(3), 10., True)
    assert result.advisory.state == 'WAIT' and not result.steering_wheel_turn.valid
    assert follower.update(road_image(), frame(4), 10., True).advisory.state == 'WAIT'


@pytest.mark.parametrize('age,playing,index', [(801., True, 3), (float('nan'), True, 3), (-1., True, 3),
                                              (20., False, 3), (20., True, 2), (20., True, 6)])
def test_stale_or_discontinuous_video_brakes(age, playing, index):
    follower = LocalCruise()
    confirmed(follower, road_image())
    assert follower.update(road_image(), frame(index), age, playing).advisory.state == 'WAIT'


@pytest.mark.parametrize('state', ['WAIT', 'STOP', 'PASS', 'LOST'])
def test_no_override_of_stop_and_uncertainty(state):
    follower = LocalCruise()
    confirmed(follower, road_image())
    result = follower.update(road_image(), frame(3, state), 20., True)
    assert result.advisory.state == ('STOP' if state == 'STOP' else 'WAIT')
    assert not result.steering_wheel_turn.valid


@pytest.mark.parametrize('kind', ['person', 'car', 'bicycle', 'truck'])
def test_near_target_stops_and_clear_requires_confirmation(kind):
    follower = LocalCruise()
    confirmed(follower, road_image())
    obstacle = Obstacle(7, kind, .9, (270, 200, 370, 345))
    result = follower.update(road_image(), frame(3, obstacles=[obstacle]), 10., True)
    assert result.advisory.state == 'WAIT' and kind in result.advisory.reason
    assert [follower.update(road_image(), frame(index), 10., True).advisory.state
            for index in (4, 5, 6)] == ['WAIT', 'WAIT', 'CRUISE']


@pytest.mark.parametrize('signal', ['red', 'yellow'])
def test_visual_signal_holds(signal):
    follower = LocalCruise()
    confirmed(follower, road_image())
    result = follower.update(road_image(), frame(3, signal=TrafficSignal(state=signal)), 5., True)
    assert result.advisory.state == 'WAIT'


@pytest.mark.parametrize('bad', ['NAV=0', 'LANE=1', 'HIT=0', 'FRAME=12', 'SER=SIM', 'CTRL=NET', 'UPPER=1', 'V=0',
                                 'BLOCK=none'])
def test_incomplete_handshake_denies_control(bad):
    assert not parse_carla_status(REPLY.replace(bad, '')).local_lane_ready


@pytest.mark.parametrize('extra', ['GUIDE=0', 'HD=0', 'LAT=1', 'YAW=10', 'FRAME=2', 'V=10', 'HIT=1 HIT=0'])
def test_mixed_or_conflicting_telemetry_denies_local_control(extra):
    assert not parse_carla_status(f'{REPLY} {extra}').local_lane_ready


def test_camera_preview_and_stop_display(monkeypatch):
    from ruralav.viz.render import C_CENTER, Renderer
    camera = road_image(.017)
    follower = LocalCruise()
    result = confirmed(follower, camera)
    renderer = Renderer(config.load_config(PROFILE))
    labels = []
    monkeypatch.setattr(renderer.tp, 'panel', lambda out, rect, lines, **kw: labels.extend(row[2] for row in lines))
    rendered = renderer.draw(camera, result, {'hud': False})
    assert any('本车道相机跟线' in label and '预瞄 7 m' in label for label in labels)
    target_col = round(320. - 268.511 * result.road_guidance.target_y_m / 7.)
    assert tuple(rendered[292, target_col]) == C_CENTER
    assert np.array_equal(camera, road_image(.017))
    labels.clear()
    stopped = follower.update(road_image(sides=()), frame(3), 0., True)
    rendered = renderer.draw(camera, stopped, {'hud': False})
    assert any('未见车道线' in label for label in labels)
    assert np.array_equal(rendered[292], camera[292])


def camera_frame(bend=0.):
    """Feed the link the real shared lane fit and corridor steering output."""
    from ruralav.geometry.camera import CameraModel
    from ruralav.planning.marked_lane import MarkedLane
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator

    cfg = config.load_config(PROFILE)
    cam = CameraModel(640, 480, 268.511, 268.511, 320., 240., 0., 0., 1.35, True)
    lane = MarkedLane(cfg, cam, {})
    image = road_image(bend)
    for t in (0., .228, .456):
        guide = lane.update(image, np.ones((480, 640), np.float32), t, .9, False)
    assert guide.valid
    result = frame(2)
    prediction = replace(result.prediction, speed_mps=1.4, raw_speed_mps=1.4,
                         confidence=.9, motion_observation_status="observed",
                         yaw_rate_deg_s=-1., yaw_rate_std_deg_s=.05,
                         speed_source="osd_csv_causal")
    turn = CorridorSteeringEstimator(cfg).update(prediction, t, guide)
    result.prediction = prediction
    return replace(result, t_s=t, road_guidance=guide, steering_wheel_turn=turn)


def test_local_link_requires_camera_capture_and_current_mode(tmp_path):
    now = [100.]
    link = VehicleLink(config.load_config(PROFILE), SimpleNamespace(kind='tcp'), clock=lambda: now[0], log_dir=tmp_path)
    link._consume_reply(REPLY.replace('NAV=0', 'NAV=1') + ' GUIDE=4', False)
    with pytest.raises(RuntimeError, match='无导航'):
        link.set_auto(True)
    link._consume_reply(REPLY, False)
    link.set_auto(True)
    legacy = replace(confirmed(LocalCruise(), road_image(.017)), frame_idx=1, t_s=.2, lane_capture_time=99.9)
    link.update(legacy)
    assert link.target.mode == 'hold'
    result = replace(camera_frame(.017), lane_capture_time=99.9)
    link.update(result)
    # Re-analysing the legacy exposure cannot release its hold, even if
    # the new pipeline has a valid steering estimate and another frame ID.
    assert link.target.mode == 'hold'
    result = replace(result, frame_idx=3, t_s=.5, lane_capture_time=now[0])
    link.update(result)
    assert link.target.mode in ('cruise', 'slow') and link.target.steer_units < 0
    now[0] += .81
    link.update(replace(result, frame_idx=4, t_s=.6))
    assert link.target.mode == 'hold'
    link._consume_reply(REPLY + ' GUIDE=-4', False)
    link.update(replace(result, frame_idx=5, t_s=.8, lane_capture_time=now[0]))
    assert link.target.mode == 'hold'


def test_frame_expires_during_shift_before_start_can_be_sent(tmp_path):
    now = [100.]
    link = VehicleLink(config.load_config(PROFILE), SimpleNamespace(kind='tcp'), clock=lambda: now[0], log_dir=tmp_path)
    link._consume_reply(REPLY, False)
    link.set_auto(True)
    control = link.controller
    control.gear, control.motion, control.throttle, control.steer = 'D', 'braked', 254, 0
    control._t_gear = 99.48
    sample = camera_frame()
    # The image used a rolling speed, but the current chassis reply is zero.
    # Supply a verified start corridor to isolate expiry during the shift.
    sample.road_guidance = replace(sample.road_guidance, restart_path_verified=True)
    link.update(replace(sample, lane_capture_time=99.45))
    assert link.target.mode == 'cruise'
    now[0] = 100.31
    command = control.poll(now[0])
    assert command is None or command.kind == 'status'
    assert control.watchdog_active
    if command:
        control.sent(now[0])
    now[0] += .2
    link.update(replace(sample, frame_idx=3, t_s=.6, lane_capture_time=now[0]))
    assert control.poll(now[0]).kind == 'start'


def test_rolling_sample_without_near_ground_cannot_start_after_standstill(tmp_path):
    link = VehicleLink(config.load_config(PROFILE), SimpleNamespace(kind='tcp'), clock=lambda: 100., log_dir=tmp_path)
    link._consume_reply(REPLY, False)
    link.set_auto(True)
    control = link.controller
    control.gear, control.motion, control.throttle, control.steer = 'D', 'braked', 254, 0
    sample = camera_frame()
    assert sample.prediction.raw_speed_mps > 0. and not sample.road_guidance.restart_path_verified
    link.update(replace(sample, lane_capture_time=99.9))
    command = control.poll(100.)
    assert link.target.mode == 'hold' and (command is None or command.kind == 'status')


def test_frozen_status_does_not_extend_speed_lifetime(tmp_path):
    from ruralav.gui.vehicle_panel import _fresh_carla_status, carla_measurement_text
    now = [100.]
    transport = SimpleNamespace(kind='tcp', describe=lambda: 'simulation')
    link = VehicleLink(config.load_config(PROFILE), transport, clock=lambda: now[0], log_dir=tmp_path)
    link._consume_reply(REPLY, False)
    assert '无导航' in carla_measurement_text(link.snapshot())
    now[0] += .81
    link._consume_reply(REPLY, False)
    assert _fresh_carla_status(link.snapshot())[2]
    assert '已过期' in carla_measurement_text(link.snapshot())
    with pytest.raises(RuntimeError, match='无导航'):
        link.set_auto(True)
    link._consume_reply(REPLY.replace('FRAME=12', 'FRAME=13'), False)
    link.set_auto(True)
    link.update(replace(camera_frame(), lane_capture_time=now[0]))
    assert link.target.mode == 'cruise'
    link._consume_reply(REPLY, False)
    assert link.target.mode == 'hold'


def test_local_settings_isolation():
    options = config.load_config(PROFILE)['vehicle']
    assert options['carla_local_lane'] and not options['carla_navigation']
    assert config.vehicle_settings_path_for_config(PROFILE) not in (config.vehicle_settings_path(),
                                                                    config.carla_vehicle_settings_path())
    with pytest.raises(config.ConfigError):
        config.save_vehicle_settings({'carla_local_lane': True})
    for override in ({'transport': {'host': '10.0.0.1'}}, {'carla_navigation': True},
                     {'advisory_map': {'LOST': 'slow'}}, {'advisory_map': {'WAIT': 'cruise'}}):
        with pytest.raises(config.ConfigError):
            config.load_config(PROFILE, {'vehicle': override})
