"""The default simulator uses the camera decision path and an isolated actuator."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ruralav import config, live
from ruralav.carla_session import CAMERA_URL, SESSION_ENV, MapSession
from ruralav.speed import SpeedSource
from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
from ruralav.vehicle.link import VehicleLink
from test_live_mode_gui import app, fakes, until

PROFILE = Path(__file__).resolve().parents[3] / 'CARLA' / 'client_vision.yaml'
REPLY = 'STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 HIT=0 BLOCK=none FRAME=12 LANE=1 VTL=14'


@pytest.mark.parametrize(('reply', 'age', 'expected', 'frame'), [
    (REPLY, .1, 0., 12),
    (REPLY.replace(' T=M V=0 ', ' T=M V=7.5 ').replace('FRAME=12', 'FRAME=13'), .1, 7.5, 13),
    (REPLY, .81, None, None),
])
def test_worker_feeds_only_fresh_carla_speed_into_visual_pipeline(reply, age, expected, frame):
    from ruralav.gui.worker import update_carla_speed

    source = SpeedSource(live.live_config(config.load_config(PROFILE), {'speed_kmh': 12.}))
    snapshot = dict(last_reply=reply, usable=True, carla_local_lane=True,
                    lane_status_age_s=age, reply_age_s=age)
    update_carla_speed(source, snapshot)
    observed, origin = source.observed_at(1.)
    if expected is None:
        assert origin == 'unavailable'
        assert source.observation_key_at(1.) is None
    else:
        assert observed == pytest.approx(expected / 3.6)
        assert origin == 'carla_telemetry'
        assert source.observation_key_at(1.) == frame


@pytest.mark.parametrize('backend', ['segformer', 'twinlitenet'])
def test_camera_algorithms_match_and_settings_are_separate(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(config, 'load_live_road_model', lambda: backend)
    monkeypatch.setattr(config, 'vehicle_settings_path', lambda: tmp_path / 'vehicle_adjustment.json')
    camera, sim = [live.live_config(config.load_config(p), {'speed_kmh': 12.})
                   for p in (config.LIVE_VEHICLE_CONFIG, PROFILE)]
    camera, _ = config.apply_camera_profile(camera, live.session_name({}, 0))
    sim, _ = config.apply_camera_profile(sim, live.session_name(sim['live'], CAMERA_URL))
    assert camera['camera']['detect_side_opening'] == sim['camera']['detect_side_opening']
    assert {k for k, v in sim['road'].items() if camera['road'][k] != v} == {'roi_bottom_ratio'}
    for key in ('segmentation', 'obstacles', 'motion_tracking',
                'prediction', 'advisory', 'reference_path'):
        assert sim[key] == camera[key], key
    assert sim['wiper'] == camera['wiper']
    assert sim['road_guidance'] == camera['road_guidance']
    wheel = sim['steering_wheel']
    assert wheel == camera['steering_wheel']
    assert sim['segmentation']['backend'] == backend and sim['segmentation']['refinement']['enabled']
    assert not config.carla_lane_detector(sim)
    assert sim['vehicle']['advisory_map'] == camera['vehicle']['advisory_map']
    source = SpeedSource(sim)
    assert source.observed_at(1.)[1] == 'unavailable'
    source.set_carla_speed(12., 42)
    assert source.observed_at(1.) == (12. / 3.6, 'carla_telemetry')
    assert source.observation_key_at(1.) == 42
    assert SpeedSource(camera).observed_at(1.) == (12. / 3.6, 'live_operator')
    config.save_vehicle_settings({'throttle': {'slow': 220}}, PROFILE)
    assert config.load_config(PROFILE)['vehicle']['throttle']['slow'] == 220
    assert config.load_config(config.LIVE_VEHICLE_CONFIG)['vehicle']['throttle']['slow'] == camera['vehicle']['throttle']['slow']
    assert [p.name for p in tmp_path.iterdir()] == ['vehicle_carla_vision_adjustment.json']


def test_shared_model_switch_and_rollback(tmp_path, monkeypatch):
    path = tmp_path / 'live_road_model.json'
    monkeypatch.setattr(config, 'live_road_model_path', lambda: path)
    profiles = (None, config.DEFAULT_CONFIG, config.LIVE_VEHICLE_CONFIG, PROFILE,
                PROFILE.with_name('client_lane.yaml'), PROFILE.with_name('client_carla.yaml'),
                config.PROJECT_ROOT / 'configs' / 'vehicle_ascend.yaml')
    assert all(config.load_config(p)['segmentation']['backend'] == 'segformer' for p in profiles)
    original = [config.load_config(p) for p in profiles]
    explicit = tmp_path / 'experiment.yaml'
    explicit.write_text('segmentation: {backend: segformer}', encoding='utf8')
    original_explicit = config.load_config(explicit)
    for backend in ('twinlitenet', 'segformer'):
        config.save_live_road_model(backend)
        for p, baseline in zip(profiles, original):
            assert config.load_config(p) == config.deep_merge(baseline, {'segmentation': {'backend': backend}})
        assert config.load_config(explicit) == original_explicit
        assert config.load_config(PROFILE, {'segmentation': {'backend': 'segformer'}})['segmentation']['backend'] == 'segformer'
    with pytest.raises(config.ConfigError):
        config.save_live_road_model('unknown')
    assert config.load_live_road_model() == 'segformer'
    path.write_text('{"backend": "unknown"}', encoding='utf-8')
    with pytest.raises(config.ConfigError):
        config.load_config(PROFILE)


def test_saved_physical_camera_does_not_override_other_camera_inputs(tmp_path, monkeypatch):
    path = tmp_path / 'live_adjustment.json'
    monkeypatch.setattr(config, 'live_settings_path', lambda: path)
    profiles = (PROFILE, PROFILE.with_name('client_lane.yaml'), PROFILE.with_name('client_carla.yaml'))
    original = [config.load_config(p) for p in profiles]
    config.save_live_settings(dict(name='E29729_2', source=4, pipelined=True, backend='dshow', width=320))
    assert config.load_config()['live']['name'] == 'E29729_2'
    for p, expected in zip(profiles, original):
        cfg = config.load_config(p)
        assert cfg['live'] == expected['live']
        camera, _ = config.apply_camera_profile(cfg, live.session_name(cfg['live'], CAMERA_URL))
        assert camera['segmentation'] == expected['segmentation']
        assert camera['road'] == expected['road']
        assert cfg['vehicle']['timing']['watchdog_s'] == config.load_config()['vehicle']['timing']['watchdog_s']


@pytest.mark.parametrize('override', [
    {'carla_navigation': True}, {'carla_local_lane': False}, {'carla_live_vision': False},
    {'transport': {'host': '192.0.2.1'}}, {'transport': {'control_api_host': '192.0.2.1'}},
    {'transport': {'control_api_port': 8090}}, {'advisory_map': {'LOST': 'cruise'}}])
def test_vision_only_uses_local_non_navigation_adapter(override):
    with pytest.raises(config.ConfigError):
        config.load_config(PROFILE, {'vehicle': override})


def test_visual_steering_and_hold_conditions(tmp_path):
    link = VehicleLink(config.load_config(PROFILE), SimpleNamespace(kind='tcp'), clock=lambda: 100., log_dir=tmp_path)
    link._consume_reply(REPLY, False)
    link.set_auto(True)
    def send(i, source='steering_wheel_corridor', *, speed=10., age=.05, state='CRUISE'):
        turn = VehicleTurn(valid=True, source=source, measurement_kind='suggested', steering_ratio=15.,
                           angle_deg=20., filter_target_deg=60.)
        link.update(FrameResult(i, i*.1, RoadGeometry(), SteeringOutput(), advisory=Advisory(state, state),
                                lane_capture_time=100.-age, steering_wheel_turn=turn,
                                prediction=PredictionOutput(raw_speed_mps=speed/3.6, speed_source='live_operator')))
        return link.target
    target = send(1)
    assert target.mode == 'cruise' and target.steer_units == pytest.approx(4*3.214286)
    assert send(2, 'carla_local_lane').mode == 'hold'
    assert send(3, 'carla_front_wheel').mode == 'hold'
    assert send(4, age=.81).mode == 'hold'
    assert send(5, speed=0.).mode == 'hold'
    assert send(6, state='LOST').mode == 'hold'
    assert send(7, state='STOP').mode == 'estop'
    link._consume_reply(REPLY + ' GUIDE=-4', False)
    assert send(8).mode == 'hold'


def test_switch_to_vision_reuses_camera_window(app, fakes, tmp_path, monkeypatch):
    from ruralav.gui.main_window import MainWindow
    from test_live_mode_gui import FakeSpeed
    monkeypatch.setattr(FakeSpeed, 'set_carla_speed', lambda *_: None, raising=False)
    monkeypatch.setenv(SESSION_ENV, str(tmp_path))
    session = MapSession(tmp_path)
    state = dict(id='', map_name='Town07', maps=['Town07'], local_lane=True, ready=True,
                 error='', vehicles=0, walkers=0)
    session.publish(**state)
    win = MainWindow(str(PROFILE.with_name('client_lane.yaml')))
    monkeypatch.setattr(win.vehicle, 'connect_link', lambda: None)
    win.show()
    try:
        win._live_overrides.update(source=CAMERA_URL, record=False, pipelined=False)
        win._rebuild_live_options()
        win.open_video(live.live_path(CAMERA_URL))
        assert until(app, lambda: win.meta and not win._loading)
        bar = win.carla_maps
        bar.mode.setCurrentIndex(bar.mode.findData('vision'))
        assert bar.apply.isEnabled()
        bar.apply.click()
        assert until(app, lambda: (tmp_path / 'request.json').exists())
        request = session.take_request()
        assert request['live_vision'] and request['local_lane']
        session.publish(**{**state, **request})
        assert until(app, lambda: win.worker and win.meta and not win._loading)
        assert win.worker.lane_follower is None and win._carla_preview is None
        assert win.worker.cfg['vehicle']['carla_live_vision'] and not win.live_speed.isVisible()
        assert win._vision_preview.analysis_only
        assert not win._vision_preview.navigation
        assert until(app, lambda: win._vision_preview.last_painted > 1)
        assert '识别画面' in win.time_label.text()
        assert win.view.findChild(object, "analysisInset") is None and win.view._fit_image
        win._send('pause')
        assert until(app, lambda: not win.worker.playing)
        win.layer_boxes['mask'].click()
        assert win.view.findChild(object, "analysisInset") is None
        win._send('play')
        assert until(app, lambda: '识别画面' in win.time_label.text())
        assert bar.selection() == bar.current == ('Town07', 'vision')
        assert not bar.apply.isEnabled()
        options = dict(win._live_overrides)
        speed = win.worker.live_options.get('speed_kmh')
        win.live_speed.setValue(8.)
        # Also cover a queued operator command after a profile switch.
        win._send('live_speed', 18.)
        win._send('pause')
        assert until(app, lambda: not win.worker.playing and win.worker.cmds.empty())
        assert win._live_overrides == options
        assert win.worker.live_options.get('speed_kmh') == speed
    finally:
        win.close()
        assert until(app, lambda: win.worker is None and not win.isVisible())


def test_tl14_reference_and_unpaired_server(tmp_path):
    from ruralav.vehicle.mapping import steer_units
    cfg = config.load_config(PROFILE)
    turn = VehicleTurn(valid=True, source='steering_wheel_corridor', measurement_kind='suggested',
                       angle_deg=65.22, filter_target_deg=65.22, steering_ratio=15.)
    result = FrameResult(1, .1, RoadGeometry(), SteeringOutput(), steering_wheel_turn=turn)
    assert round(steer_units(result, cfg['vehicle'], 15.)) == 14
    link = VehicleLink(cfg, SimpleNamespace(kind='tcp'), clock=lambda: 10., log_dir=tmp_path)
    link._consume_reply(REPLY.replace(' VTL=14', ''), False)
    with pytest.raises(RuntimeError, match='标尺'):
        link.set_auto(True)


def test_remote_carla_reply_supersedes_local_commands_and_expires(tmp_path):
    from ruralav.gui.vehicle_panel import _motion_text, _sent_steer_text, carla_route_text
    now = [10.]
    transport = SimpleNamespace(kind='tcp', describe=lambda: 'test')
    link = VehicleLink(config.load_config(PROFILE), transport, clock=lambda: now[0], log_dir=tmp_path)
    link.controller.steer = 2
    link.controller.remote = True
    link._consume_reply(REPLY.replace('G=N Y=254 X=200 T=M V=0', 'G=D Y=180 X=0 T=M V=14.5'), False)
    s = link.snapshot()
    assert (s['gear'], s['throttle'], s['brake'], s['steer'], s['motion']) == ('D', 180, 0, 0, 'rolling')
    assert _sent_steer_text(s['steer'], s) == '服务端回报 AT+TM（协议指令）'
    assert '遥控中' in carla_route_text(s) and _motion_text(s) == '行驶'
    assert link.controller.steer == 2
    now[0] += 1.
    link._consume_reply(REPLY, False)  # same frozen frame
    stale = link.snapshot()
    assert stale['report_stale'] and stale['gear'] == '?' and stale['brake'] is None


def test_light_flat_scrap_filter_rejects_rocks_and_large_shapes():
    import numpy as np
    from ruralav.perception.hazards import simulator_paper
    img = np.full((480, 640, 3), 105, np.uint8)
    img[341:348, 304:326] = 230
    box = (300, 338, 330, 352)
    assert simulator_paper(img, box, 'object', .34)
    for name in ('rock', 'debris', 'person', 'car'):
        assert not simulator_paper(img, box, name, .34)
    assert not simulator_paper(img, box, 'object', .95)
    assert not simulator_paper(img, (300, 330, 355, 370), 'object', .34)
    img[348:351, 304:326] = 30
    assert not simulator_paper(img, box, 'object', .34)


def test_camera_and_simulator_use_the_same_hazard_proposals():
    import numpy as np
    from test_hazard_detector import _detector
    img = np.full((480, 640, 3), 105, np.uint8)
    img[341:348, 304:326] = 230
    detector = _detector()
    detector.model.rows = [[300, 338, 330, 352, .65, 2], [300, 338, 330, 352, .40, 0]]
    assert detector.detect(img, 0.)[0].cls == 'object'
    detector.reset()
    first = detector.detect(img, .1)
    assert first and first[0].cls == 'object'
    detector.model.rows = [[300, 338, 330, 352, .65, 0]]
    assert detector.detect(img, .5)[0].cls == 'rock'


def test_usb_and_sim_use_same_preview_without_route(app, fakes, monkeypatch):
    from ruralav.gui.main_window import MainWindow
    from ruralav.gui.carla_preview import CameraPreview
    from test_live_mode_gui import open_live
    win = MainWindow(str(config.LIVE_VEHICLE_CONFIG))
    monkeypatch.setattr(win.vehicle, 'connect_link', lambda: pytest.fail('unexpected connection'))
    win.show()
    try:
        worker = open_live(app, win)
        assert win.live_speed_label.text() == '设定车速'
        assert 'CARLA' not in win.vehicle_status.text()
        assert type(win._live_preview) is CameraPreview
        assert not win._live_preview.navigation and not worker.special_perception
        assert win._live_preview.analysis_only
        win._send('play')
        assert until(app, lambda: win._live_preview.last_painted > 2)
        win._send('pause')
        assert until(app, lambda: not worker.playing)
        assert not win._live_preview.timer.isActive()
        assert win.view.findChild(object, "analysisInset") is None
    finally:
        win.close()
        assert until(app, lambda: win.worker is None and not win.isVisible())
