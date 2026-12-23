"""CPU-only CARLA preview timing. The simulated camera never opens a device."""
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from test_live_mode_gui import FakeCamera, app, fakes, until, window
from ruralav.gui.carla_preview import CarlaPreview
from ruralav.live import LiveSource
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput


def test_overdue_visible_frame_reaches_qt_before_replacement(app, window):
    exposures = iter((3896, 3897))
    source = SimpleNamespace(capture_fps=lambda: 60.,
                             preview_after=lambda seq: (next(exposures), time.perf_counter(),
                                                       np.zeros((48, 64, 3), np.uint8)))
    preview = CarlaPreview(window, False)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview.analysis = (time.perf_counter() - .5, FrameResult(1, .1, RoadGeometry(), SteeringOutput()), 200., 5.)
    try:
        preview.timer.start(60000)
        preview.refresh()
        assert preview.current[0] == 3896 and not preview.last_painted
        preview._paint_deadline = time.perf_counter() - .03
        preview.refresh()
        assert preview.current[0] == 3897 and preview.last_painted == 3896
        app.processEvents()
        assert preview.last_painted == 3897 and len(preview.painted) == 2
    finally:
        preview.close()
        window.worker = None


def test_delayed_visible_frame_at_76ms(app, window, monkeypatch):
    clock = time.perf_counter()
    # The timer deadline is 33ms after the update. Simulate the 5B yellow-light gap.
    monkeypatch.setattr('ruralav.gui.carla_preview.time', SimpleNamespace(perf_counter=lambda: clock))
    exposures = iter((2747, 2748))
    frame = np.zeros((48, 64, 3), np.uint8)
    source = SimpleNamespace(capture_fps=lambda: 60., preview_after=lambda seq: (next(exposures), clock, frame))
    preview = CarlaPreview(window, False)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview.analysis = (clock - .5, FrameResult(1, .1, RoadGeometry(), SteeringOutput()), 200., 5.)
    try:
        preview.timer.start(60000)
        preview.refresh()
        clock += .076
        preview.refresh()
        assert preview.last_painted == 2747
        app.processEvents()
        assert preview.last_painted == 2748
    finally:
        preview.close()
        window.worker = None


def test_burst_wakes_preview_once_before_next_timer_without_consuming_the_capture(
        app, window, monkeypatch):
    """Delaying Qt for several arrivals must not enqueue one callback per frame."""
    frames = queue.Queue()

    def read(_):
        value = frames.get(timeout=10.)
        return (False, None) if value is None else (True, np.full((48, 64, 3), value, np.uint8))

    monkeypatch.setattr(FakeCamera, 'read', read)
    frames.put(1)
    source = LiveSource('fake-camera')
    preview = CarlaPreview(window, False)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview.analysis = (time.perf_counter() - .5, FrameResult(1, .1, RoadGeometry(), SteeringOutput()), 200., 5.)
    calls = []
    refresh = preview.refresh

    def record():
        calls.append(threading.get_ident())
        refresh()

    monkeypatch.setattr(preview, 'refresh', record)

    def burst(first, last):
        for value in range(first, last + 1):
            frames.put(value)
        with source._cond:
            assert source._cond.wait_for(lambda: source.grabbed == last, timeout=2.)

    closed = False
    try:
        preview.play()
        preview.timer.setInterval(60000)  # A busy Qt timer must not delay new exposures.
        burst(2, 10)
        assert not calls
        assert until(app, lambda: preview.last_painted == 10, 2.)
        assert calls == [threading.get_ident()]
        assert window.view._img.pixelColor(10, 10).red() == 10
        assert source.next_idx == source.dropped == 0 and source.read()[1][0, 0, 0] == 10

        burst(11, 14)
        preview.pause()  # The capture notification is queued but Qt hasn't received it yet.
        burst(15, 16)
        app.processEvents()
        assert len(calls) == 1 and preview.last_painted == 10
        preview.play()
        preview.timer.setInterval(60000)
        burst(17, 24)
        assert until(app, lambda: preview.last_painted == 24, 2.)
        assert calls == [threading.get_ident()] * 2

        # Releasing a viewer must leave the latest-frame stream usable.
        preview.close()
        closed = True
        burst(25, 25)
        app.processEvents()
        assert source.read()[1][0, 0, 0] == 25
        assert len(calls) == 2
    finally:
        if not closed:
            preview.close()
        source.interrupt()
        frames.put(None)
        source.close()
        window.worker = None
