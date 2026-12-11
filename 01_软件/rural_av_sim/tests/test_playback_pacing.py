"""Playback must keep frame order and respond without an artificial per-frame wait."""
import os
import queue
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401 (torch before Qt on Windows)
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from ruralav.gui import worker as worker_module  # noqa: E402
from ruralav.gui.widgets import AnglePlot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def playback(monkeypatch, process_s, speed=1., speed_change=None):
    clock = SimpleNamespace(now=0.)

    class Commands:
        def __init__(self):
            self.events = [(0., ("play",))]
            if speed_change is not None:
                self.events.append(speed_change)

        def get(self, timeout=0.):
            end = clock.now + timeout
            if self.events and self.events[0][0] <= end:
                at, command = self.events.pop(0)
                clock.now = max(clock.now, at)
                return command
            clock.now = end
            raise queue.Empty

        def get_nowait(self):
            return self.get()

    class Source:
        width, height, fps, frame_count = 640, 360, 16., 100

        def __init__(self, *_):
            self.closed = False

        def close(self):
            self.closed = True

    class Pipe:
        def __init__(self, cfg, *_args, **_kwargs):
            self.cfg, self.cam = cfg, None

        def describe(self):
            return {}

    monkeypatch.setattr(worker_module.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(worker_module, "VideoSource", Source)
    monkeypatch.setattr(worker_module, "Pipeline", Pipe)
    monkeypatch.setattr(worker_module, "Renderer", lambda *_: None)
    current = worker_module.PlaybackWorker({}, "test.mp4")
    current.speed = speed
    current.cmds = Commands()
    starts, frames = [], []

    def advance():
        starts.append(clock.now)
        clock.now += process_s
        frames.append(len(frames))
        if len(frames) == 6:
            current._quit = True
        return True

    monkeypatch.setattr(current, "_advance", advance)
    failures = []
    current.failed.connect(failures.append)
    current.run()
    assert not failures
    assert current.src.closed
    assert frames == list(range(6))  # No source frames skipped to meet a deadline.
    return starts


def test_inference_bound_playback_has_no_extra_queue_delay(app, monkeypatch):
    starts = playback(monkeypatch, .1)
    assert [b-a for a, b in zip(starts[1:], starts[2:])] == pytest.approx([.1]*4)


@pytest.mark.parametrize("speed", [.25, 1., 4.])
def test_fast_inference_stays_at_selected_playback_rate(app, monkeypatch, speed):
    starts = playback(monkeypatch, .001, speed=speed)
    assert [b-a for a, b in zip(starts[1:], starts[2:])] == pytest.approx([1/(16*speed)]*4)


def test_speed_change_interrupts_the_old_slow_playback_deadline(app, monkeypatch):
    starts = playback(monkeypatch, .01, speed=.25, speed_change=(.03, ("speed", 4.)))
    assert starts[2] == pytest.approx(.03)
    assert starts[3] - starts[2] == pytest.approx(1/64)


def result(index, t=None):
    return SimpleNamespace(frame_idx=index, t_s=index/16 if t is None else t,
        vehicle_turn=SimpleNamespace(angle_deg=float(index), confidence=.9, valid=True, source='road_preview_heading'))


def test_plot_window_matches_full_history_after_seek_and_replacement(app):
    plot = AnglePlot(window_s=3.)
    for index in range(1000):
        plot.add(result(index))
    plot.add(result(150, t=10.3))
    plot.add(result(160))  # Revisiting a frame must not duplicate the time index.
    for start in (0., 9., 10.3, 57.5):
        expected = sorted((row for row in plot.data.values() if start <= row[0] <= start+3.),
                          key=lambda row: row[0])
        assert plot._visible_rows(start) == expected
    assert len(plot._time_keys) == len(plot.data)
    plot.clear()
    assert not plot._visible_rows(0.)


def test_plot_history_pruning_keeps_time_index_consistent(app):
    plot = AnglePlot()
    for index in range(40001):
        plot.add(result(index))
    assert len(plot._time_keys) == len(plot.data) == 30001
    assert not plot._visible_rows(0.)
    expected = [row for row in plot.data.values() if 2490. <= row[0] <= 2520.]
    assert plot._visible_rows(2490.) == expected


def test_plot_history_pruning_keeps_the_frame_being_shown(app):
    """A recording longer than the history, watched again from the start: the oldest frame numbers are the current ones."""
    plot = AnglePlot()
    for index in range(40001):
        plot.add(result(index))
    for index in range(10000):
        plot.add(result(index))
        assert plot.cur in plot.data
    assert len(plot._time_keys) == len(plot.data) == 30001
    assert all(index in plot.data for index in range(9968, 10032))          # what is on screen around the current frame
    plot.resize(400, 120)
    assert not plot.grab().isNull()                  # painting reads the current sample
