"""Exercise the actual daily launcher command without starting a GPU process."""
from pathlib import Path
import struct
import sys
import time

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '09_模拟软件' / 'CARLA'))
sys.path.insert(0, str(ROOT / '车载服务端'))
sys.path.insert(0, str(ROOT / '01_软件' / 'rural_av_sim'))
from traffic import start
from vserver.carla_adapter import CarlaSerialDevice
from ruralav import carla_camera, live
from ruralav.carla_camera import decode_frame
from ruralav.live import LiveSource


def _jpeg_with_comment(comment):
    jpeg = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    packet = jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(comment) + 2) + comment + jpeg[2:]
    return np.frombuffer(packet, dtype=np.uint8)


@pytest.mark.parametrize('argv, engine_fps, sensor_tick', [
    ([], 30, 0.),
    # No-navigation camera mode uses the same latest-frame cadence as live vision.
    (['--local-lane'], 30, 1 / 30),
    (['--live-vision'], 30, 1 / 30),
    (['--live-vision', '--camera-fps', '0'], 30, 0.),
    (['--live-vision', '--fps', '24'], 24, 1 / 24),
    (['--live-vision', '--fps', '24', '--camera-fps', '15'], 24, 1 / 15),
    (['--fps', '5'], 5, .2),
    (['--fps', '12'], 12, 1 / 12),
    (['--fps', '24'], 24, 1 / 24),
    (['--fps', '30'], 30, 1 / 30),
    (['--fps', '30', '--camera-fps', '0'], 30, 0.),
    (['--camera-fps', '20'], 30, .05),
    (['--fps', '24', '--camera-fps', '10'], 24, .1),
])
def test_launcher_applies_frame_rate_to_engine_and_camera(monkeypatch, argv, engine_fps, sensor_tick):
    runtime = start.Runtime()
    monkeypatch.setattr(runtime, '_spawn', lambda command, **kwargs: (command, kwargs['env']))
    args = start.parse_args(argv)
    env = {'OTHER': 'unchanged'}
    command, engine_env = runtime.start_engine(Path('engine.exe'), args, env)
    assert f'-fps={engine_fps}' in command
    assert f'-ExecCmds=t.MaxFPS {engine_fps}' in command
    assert f'-ini:Engine:[SystemSettings]:t.MaxFPS={engine_fps}' in command
    _, server_env = runtime.start_server(args, env)
    assert env == engine_env == {'OTHER': 'unchanged'}
    monkeypatch.setenv('RURALAV_CAMERA_FPS', server_env['RURALAV_CAMERA_FPS'])
    monkeypatch.setenv('RURALAV_CARLA_SUPERSAMPLE', server_env['RURALAV_CARLA_SUPERSAMPLE'])
    attrs = {}
    from types import SimpleNamespace as NS
    camera = NS(listen=lambda callback: None)
    library = NS(find=lambda _: NS(set_attribute=attrs.__setitem__))
    world = NS(get_blueprint_library=lambda: library, spawn_actor=lambda *a, **kw: camera)
    device = NS(world=world, carla=NS(Transform=lambda p: p, Location=NS), vehicle=None, _on_image=None)
    assert CarlaSerialDevice._spawn_camera(device) is camera
    assert float(attrs['sensor_tick']) == pytest.approx(sensor_tick)
    assert (attrs['image_size_x'], attrs['image_size_y']) == ('1280', '960')


@pytest.mark.parametrize('mode', ['--live-vision', '--route', '--local-lane'])
@pytest.mark.parametrize('scale', [1, 2])
def test_camera_supersampling_only_scales_sensor_grid(monkeypatch, mode, scale):
    from types import SimpleNamespace as NS

    runtime = start.Runtime()
    monkeypatch.setattr(runtime, '_spawn', lambda command, **kwargs: kwargs['env'])
    args = start.parse_args([mode, '--camera-supersample', str(scale)])
    env = runtime.start_server(args, {})
    assert env['RURALAV_CARLA_SUPERSAMPLE'] == str(scale)
    monkeypatch.setenv('RURALAV_CARLA_SUPERSAMPLE', env['RURALAV_CARLA_SUPERSAMPLE'])
    attrs = {}
    camera = NS(listen=lambda callback: None)
    library = NS(find=lambda _: NS(set_attribute=attrs.__setitem__))
    world = NS(get_blueprint_library=lambda: library, spawn_actor=lambda *a, **kw: camera)
    device = NS(world=world, carla=NS(Transform=lambda p: p, Location=NS), vehicle=None, _on_image=None)
    assert CarlaSerialDevice._spawn_camera(device) is camera
    assert (attrs['image_size_x'], attrs['image_size_y']) == (str(640*scale), str(480*scale))
    assert attrs['fov'] == '100'
    assert device.camera_supersample == scale


@pytest.mark.parametrize('override', [None, 1, 2])
def test_map_switch_preserves_explicit_camera_sampling_and_limits_epic_default(monkeypatch, override):
    runtime = start.Runtime()
    monkeypatch.setattr(runtime, '_spawn', lambda command, **kwargs: kwargs['env'])
    args = start.parse_args([] if override is None else ['--camera-supersample', str(override)])
    for town, default in [('Town10HD_Opt', 2), ('Town03', 1), ('Town02', 2)]:
        args.carla_map = town
        assert runtime.start_server(args, {})['RURALAV_CARLA_SUPERSAMPLE'] == str(override or default)


@pytest.mark.parametrize('town, quality', [('Town03', 'Epic'), ('Town02_Opt', 'Low'), ('Town10HD_Opt', 'Low')])
def test_town03_uses_working_shader_profile_without_changing_other_towns(monkeypatch, town, quality):
    runtime = start.Runtime()
    monkeypatch.setattr(runtime, '_spawn', lambda args, **kwargs: args)
    command = runtime.start_engine(Path('engine.exe'), start.parse_args(['--map', town]), {})
    assert [arg for arg in command if arg.startswith('-quality-level=')] == [f'-quality-level={quality}']
    assert '-d3d12' in command and f'/Game/Carla/Maps/{town}' in command


@pytest.mark.parametrize('option, bad_value', [
    ('--fps', '0'), ('--fps', '4'), ('--fps', '31'), ('--camera-fps', '-1'),
    ('--camera-fps', '4'), ('--camera-fps', '31'), ('--camera-fps', 'nan'),
    ('--camera-supersample', '0'), ('--camera-supersample', '3'), ('--camera-supersample', '1.5'),
])
def test_invalid_rates_fail_before_starting_the_engine(option, bad_value):
    with pytest.raises(SystemExit) as error:
        start.parse_args([option, bad_value])
    assert error.value.code == 2


def test_route_metadata_with_one_forward_waypoint_does_not_break_camera_decode():
    header = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 1.84)
    # The camera origin is already beyond the plan's first two points.
    points = np.asarray([(-.5, 0., -1.35), (.25, 0., -1.35),
                         (1.25, 0., -1.35)], dtype='>f4').tobytes()
    frame = decode_frame(_jpeg_with_comment(header + points))
    assert frame is not None and frame.shape == (480, 640, 3)
    assert frame.carla_path is None


def test_route_decoder_failure_keeps_the_decoded_camera_frame(monkeypatch):
    comment = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 1.84)

    def fail_route(*_):
        raise IndexError('bad route comment')

    monkeypatch.setattr(carla_camera, 'decode_path', fail_route)
    frame = decode_frame(_jpeg_with_comment(comment))
    assert frame is not None and frame.shape == (480, 640, 3)
    assert frame.carla_path is None


def test_live_capture_continues_after_a_route_decoder_error(monkeypatch):
    route = struct.pack('>12sHHff', b'CARLA-PATH-1', 640, 480, 100., 1.84)
    raw = _jpeg_with_comment(route).reshape(1, -1)
    plain = _jpeg_with_comment(b'').reshape(1, -1)

    def fail_route(*_):
        raise IndexError('bad route comment')

    monkeypatch.setattr(carla_camera, 'decode_path', fail_route)

    class PacketCamera:
        def __init__(self, *_):
            self.frames = 0

        def isOpened(self):
            return True

        def set(self, prop, value):
            return True

        def get(self, prop):
            return 30. if prop == cv2.CAP_PROP_FPS else 0.

        def read(self):
            time.sleep(.01)
            self.frames += 1
            return True, raw if self.frames == 1 else plain

        def release(self):
            pass

    # Route mode deliberately uses the raw-JPEG reader instead of OpenCV's
    # VideoCapture so JPEG comments survive. Replace that boundary directly.
    monkeypatch.setattr(live, '_CarlaMjpegPackets', PacketCamera)
    source = LiveSource('http://127.0.0.1:18080/video', {'carla_navigation': True, 'record': False})
    try:
        first, frame = source.read()
        time.sleep(.08)
        second, latest = source.read()
        assert first == 0 and second == 1
        assert frame.shape == latest.shape == (480, 640, 3)
        assert source.grabbed >= 4
        assert source.dropped >= 2
        assert source.error == ''
    finally:
        source.close()
