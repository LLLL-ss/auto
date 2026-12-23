"""A complete camera clock drives playback and [start, end) selection together."""
import csv
import json
import queue
from types import SimpleNamespace

import pytest

from ruralav import config, export, pipeline
from ruralav.gui import main_window, worker
from ruralav.vehicle import cli
from ruralav.video import VideoSource
from test_live_mode_gui import FakePipe, FakeRenderer, app, until
from test_recorded_camera_timing import recording, _sidecar


@pytest.fixture
def recorded(recording, monkeypatch):
    video, times = recording
    _sidecar(times)
    monkeypatch.setattr(FakePipe, "wiper", SimpleNamespace(describe=lambda: {}), raising=False)
    for module in (pipeline, export, worker):
        monkeypatch.setattr(module, "Pipeline", FakePipe)
    for module in (export, worker):
        monkeypatch.setattr(module, "Renderer", FakeRenderer)
    return video


def test_playback_uses_the_next_capture_gap_at_the_selected_speed(app, recorded, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(worker, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    class Commands:
        pending = [("speed", 2.), ("play",)]

        def get(self, timeout=0.):
            if self.pending:
                return self.pending.pop(0)
            clock.now += timeout
            if clock.now > 3.:
                raise AssertionError("Unexpected playback delay")
            raise queue.Empty

        def get_nowait(self):
            return self.get()

    current = worker.PlaybackWorker(config.load_config(), str(recorded))
    times, ratios, errors = [], [], []

    def display(packet):
        times.append(clock.now)
        ratios.append(packet["playback_ratio"])
        if len(times) == 5:
            current._quit = True

    current.cmds = Commands()
    current.frame_ready.connect(display)
    current.failed.connect(errors.append)
    current.run()
    assert not errors
    assert times == pytest.approx([0., .05, .42, .45, .50])
    assert ratios[-1] == pytest.approx(2.)


def test_relative_jump_respects_gaps_and_lands_on_the_requested_side(app, recorded):
    current = worker.PlaybackWorker(config.load_config(), str(recorded))
    current.src = VideoSource(recorded)
    current.pipe = FakePipe(current.cfg, str(recorded), 64, 48)
    current.rend = FakeRenderer()
    try:
        current.cur = 1
        current._handle(("jump", .5))
        assert current.cur == 2
        current._handle(("jump", -.5))
        assert current.cur == 1
        current._handle(("jump", 5.))
        assert current.cur == 4
        current._handle(("jump", -5.))
        assert current.cur == 0
    finally:
        current.src.close()


def test_wait_for_a_distant_frame_is_interruptible(app, recorded):
    table = recorded.with_name(recorded.stem + "_times.csv")
    table.write_text("record_frame,t_s\n0,0\n1,1000000000000\n2,1000000000001\n3,1000000000002\n4,1000000000003\n")
    current = worker.PlaybackWorker(config.load_config(), str(recorded))
    errors = []
    current.failed.connect(errors.append)
    current.start()
    try:
        assert until(app, lambda: current.cur == 0)
        current.send("play")
        assert until(app, lambda: current.playing)
        current.send("pause")
        assert until(app, lambda: not current.playing, 1.)
        assert current.cur == 0 and current.isRunning()
        current.send("play")
        assert until(app, lambda: current.playing)
    finally:
        current.stop()
        assert current.wait(1000)
    assert not errors


def test_gui_drag_hover_and_export_use_the_same_frame_and_duration(app, recorded, monkeypatch):
    table = recorded.with_name(recorded.stem + "_times.csv")
    table.write_text("record_frame,t_s\n0,0\n1,0.1\n2,1.840123456\n3,1.9\n4,2.011234567\n")
    window = main_window.MainWindow()
    window.open_video(str(recorded))
    window.show()
    try:
        assert until(app, lambda: window.meta and not window._loading)
        window.slider.setSliderDown(True)
        window.slider.setSliderPosition(2)
        assert "00:01.840 / 00:02" in window.time_label.text()
        assert "00:01.840" in window.seek_hint.text()
        window.slider.setSliderDown(False)
        assert until(app, lambda: window._seek_target is None)
        assert "00:01 / 00:02" in window.time_label.text()
        defaults = []

        def inspect(dialog):
            defaults.extend(dialog.values()[:2])
            return dialog.Rejected

        monkeypatch.setattr(main_window.ExportDialog, "exec_", inspect)
        window.export()
        assert defaults == pytest.approx([1.840123456, 2.111234567], abs=1e-9, rel=0.)
    finally:
        window.close()
        assert until(app, lambda: window.worker is None and not window.isVisible())


def test_export_uses_capture_boundaries_including_nonzero_recording_origins(recorded, tmp_path):
    folder, summary = export.export_session(config.load_config(), recorded, tmp_path, .84, 1., False)
    assert summary["frames"] == 2
    assert json.loads((folder / "meta.json").read_bytes())["frame_range"] == [2, 4]
    with (folder / "frames.csv").open(encoding="utf-8-sig") as stream:
        assert [(int(row["frame"]), float(row["t_s"])) for row in csv.DictReader(stream)] == [(2, .84), (3, .9)]


@pytest.mark.parametrize("start,end", [(1.5, None), (.2, .7)])
def test_empty_recorded_intervals_never_export_a_neighbouring_frame(recorded, tmp_path, start, end):
    _, summary = export.export_session(config.load_config(), recorded, tmp_path, start, end, False)
    assert summary["frames"] == 0


def test_vehicle_rehearsal_waits_before_each_dry_run_observation(recorded, monkeypatch):
    clock = SimpleNamespace(now=0.)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda delay: setattr(clock, "now", clock.now + delay)
    deliveries = []

    class OfflineLink:
        def __init__(self, cfg, log_dir):
            assert cfg["vehicle"]["transport"]["dry_run"]

        def connect(self):
            pass

        def set_auto(self, enabled):
            pass

        def snapshot(self):
            return dict(connection="dry_run", events=[], event_total=0, sent=0, failed=0, log_path="",
                        reason="", mode_text="hold", note="")

        def update(self, result):
            deliveries.append((result.frame_idx, clock.now, result.lane_capture_time))

        def close(self):
            pass

    monkeypatch.setattr(cli, "VehicleLink", OfflineLink)
    monkeypatch.setattr(cli, "time", clock)
    args = SimpleNamespace(action="run", config=None, auto_id=None, transport=None, host=None, port=None,
                           live=False, dry_run=False, video=str(recorded), start=.1, end=1.)
    assert cli.cmd_run(args) == 0
    assert [i for i, _, _ in deliveries] == [1, 2, 3]
    assert [wall for _, wall, _ in deliveries] == pytest.approx([0., .74, .80])
    assert all(captured is None for _, _, captured in deliveries)
