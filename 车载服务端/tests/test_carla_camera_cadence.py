"""Check per-device camera settings and monitoring without CARLA or a socket."""
from types import SimpleNamespace

import pytest

from test_carla_adapter import FakeCarla, FakeBlueprint
from vserver import carla_adapter


@pytest.mark.parametrize('value, tick', [
    (None, 1 / 30), ('', 1 / 30), ('nan', 1 / 30), ('bad', 1 / 30),
    ('0', 0.), ('1', .2), ('5', .2), ('25', .04), ('100', 1 / 30),
])
def test_camera_monitor_reports_configured_tick_and_real_frame_progress(monkeypatch, value, tick):
    if value is None:
        monkeypatch.delenv('RURALAV_CAMERA_FPS', raising=False)
    else:
        monkeypatch.setenv('RURALAV_CAMERA_FPS', value)
    attrs = {}
    monkeypatch.setattr(carla_adapter, '_load_carla', lambda: FakeCarla)
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, '_start_stream', lambda self: None)
    monkeypatch.setattr(FakeBlueprint, 'set_attribute', lambda self, key, val: attrs.update({key: val}))
    device = carla_adapter.CarlaSerialDevice(spawn_index=0)
    try:
        assert float(attrs['sensor_tick']) == pytest.approx(tick)
        assert not device.snapshot()['backend_ok']
        image = SimpleNamespace(width=2, height=2, raw_data=bytes(16))
        for _ in range(12):
            device.camera.callback(image)
        state = device.snapshot()
        assert state['camera_sensor_tick_s'] == pytest.approx(tick)
        assert state['backend_ok'] and state['frame_sequence'] == 12
        with device._frames.condition:
            device._frames.last_frame_at -= 4.
        assert not device.snapshot()['backend_ok']
    finally:
        device.shutdown()
