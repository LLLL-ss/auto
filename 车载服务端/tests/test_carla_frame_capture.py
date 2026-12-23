"""Keep a slow capture disk out of the simulator's live camera callback."""
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from test_carla_adapter import FakeCarla
from vserver import carla_adapter


@pytest.fixture
def capture_device(monkeypatch, tmp_path):
    monkeypatch.setattr(carla_adapter, '_load_carla', lambda: FakeCarla)
    monkeypatch.setattr(carla_adapter.CarlaSerialDevice, '_start_stream', lambda self: None)
    return carla_adapter.CarlaSerialDevice(capture_dir=tmp_path, spawn_index=0)


def image(frame):
    return SimpleNamespace(width=8, height=4, frame=frame, raw_data=bytes([frame % 256] * 128))


def test_live_stream_advances_while_disk_stalls_and_shutdown_flushes_jpegs(capture_device, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    write = Path.write_bytes

    def delayed_write(path, data):
        if path.parent == tmp_path and path.name.startswith('0000000023.'):
            entered.set()
            release.wait(5.)
        return write(path, data)

    monkeypatch.setattr(Path, 'write_bytes', delayed_write)
    device = capture_device
    first = Thread(target=device.camera.callback, args=(image(23),))
    first.start()
    try:
        assert entered.wait(2.)
        first.join(1.)
        assert not first.is_alive(), 'the simulator cannot send the next image while the callback is blocked'
        seq, jpeg1 = device._frames.after(0)
        device.camera.callback(image(41))
        seq2, jpeg2 = device._frames.after(seq)
        assert (seq, seq2) == (1, 2) and jpeg1 != jpeg2
    finally:
        release.set()
        first.join(2.)
        device.shutdown()
    assert (tmp_path / '0000000023.jpg').read_bytes() == jpeg1
    assert (tmp_path / '0000000041.jpg').read_bytes() == jpeg2


def test_recording_error_is_reported_and_next_image_still_saved(capture_device, tmp_path):
    device = capture_device
    (tmp_path / '0000000005.jpg').mkdir()
    try:
        device.camera.callback(image(5))
        device.camera.callback(image(8))
        seq, jpeg = device._frames.after(0)
        assert seq == 2
    finally:
        device.shutdown()
    assert (tmp_path / '0000000008.jpg').read_bytes() == jpeg
    assert device.snapshot()['capture_dropped'] == 1
    assert {p.name for p in tmp_path.iterdir()} == {'0000000005.jpg', '0000000008.jpg'}


def test_interrupted_write_never_exposes_a_partial_jpeg(capture_device, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    write = Path.write_bytes

    def fail_mid_write(path, data):
        write(path, data[:10])
        entered.set()
        release.wait(5.)
        raise OSError('recording device disconnected')

    monkeypatch.setattr(Path, 'write_bytes', fail_mid_write)
    device = capture_device
    try:
        device.camera.callback(image(63))
        assert entered.wait(2.)
        assert not list(tmp_path.glob('*.jpg'))
    finally:
        release.set()
        device.shutdown()
    assert not list(tmp_path.iterdir())
    assert device.snapshot()['capture_dropped'] == 1


def test_disk_backlog_is_bounded_and_every_published_frame_is_accounted_for(capture_device, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    write = Path.write_bytes

    def paused_write(path, data):
        entered.set()
        release.wait(5.)
        return write(path, data)

    monkeypatch.setattr(Path, 'write_bytes', paused_write)
    device = capture_device
    try:
        device.camera.callback(image(1))
        assert entered.wait(2.)
        for frame in range(2, 301):
            device.camera.callback(image(frame))
        state = device.snapshot()
        assert state['frame_sequence'] == 300
        assert state['capture_pending'] == 256
        assert state['capture_dropped'] == 44
        assert state['capture_pending'] + state['capture_dropped'] == state['frame_sequence']
    finally:
        release.set()
        device.shutdown()
    state = device.snapshot()
    assert state['capture_pending'] == 0
    assert state['capture_dropped'] == 44
    assert sorted(int(p.stem) for p in tmp_path.glob('*.jpg')) == list(range(1, 257))
