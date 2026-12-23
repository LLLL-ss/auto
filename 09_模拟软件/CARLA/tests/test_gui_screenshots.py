"""Exercise the live harness's capture boundary without a CARLA server."""
from pathlib import Path
import sys
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gui_run


def test_capture_detaches_in_gui_and_joins_background_png_writer(tmp_path, monkeypatch):
    gui = get_ident()
    released = Event()
    work = []

    def gui_call():
        assert get_ident() == gui
        return widget

    widget = SimpleNamespace(grab=gui_call, toImage=gui_call, copy=gui_call)

    def encode(image, path):
        assert get_ident() != gui
        assert released.wait(timeout=3.)
        work.append(path.name)

    monkeypatch.setattr(gui_run, '_write_screenshot', encode)
    with gui_run._Screenshots(tmp_path) as writer:
        writer.capture(widget, 'start.png')
        writer.capture(widget, 'start-panel.png')
        assert not work
        released.set()
    assert work == ['start.png', 'start-panel.png']


def test_background_failure_reaches_runner_and_drains_pending_panel(tmp_path, monkeypatch):
    completed = []

    def encode(image, path):
        if path.name == 'left.png':
            raise OSError('disk full')
        completed.append(path.name)

    widget = SimpleNamespace(grab=lambda: SimpleNamespace(toImage=lambda: bgr))
    bgr = bytearray(3)
    monkeypatch.setattr(gui_run, '_write_screenshot', encode)
    with pytest.raises(OSError, match='disk full'):
        with gui_run._Screenshots(tmp_path) as writer:
            writer.capture(widget, 'left.png')
            writer.capture(widget, 'left-panel.png')
    assert completed == ['left-panel.png']


def test_png_preserves_pixels_on_unicode_paths_and_cleans_failed_write(tmp_path, monkeypatch):
    qt = pytest.importorskip('PyQt5.QtGui')
    pytest.importorskip('cv2')
    image = qt.QImage(11, 7, qt.QImage.Format_RGB32)
    image.fill(qt.QColor(12, 56, 222))
    path = tmp_path / '车辆.png'
    gui_run._write_screenshot(image, path)
    readback = qt.QImage(str(path))
    assert readback.size() == image.size()
    assert readback.pixelColor(0, 0) == qt.QColor(12, 56, 222)
    original = path.read_bytes()

    def fail_publish(*args):
        raise OSError('file busy')

    monkeypatch.setattr(Path, 'replace', fail_publish)
    with pytest.raises(OSError, match='file busy'):
        gui_run._write_screenshot(image, path)
    assert path.read_bytes() == original
    assert not path.with_suffix('.png.tmp').exists()
