"""Local camera preview tests. No network, simulator, vehicle link or inference model."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_live_mode_gui import (FakePipe, app, fakes, open_live, until, window, worker_module)
from ruralav import live
from ruralav.carla_camera import _CarlaFrame
from ruralav.carla_path import apply_path, decode_path
from ruralav.carla_session import CAMERA_URL
from ruralav.gui.carla_preview import CarlaPreview
from ruralav.speed import SpeedSource
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.viz.render import DEFAULT_LAYERS
from test_carla_path import packet


@pytest.mark.parametrize(('frame_delta', 'analysis_age', 'expected'),
                         ((0., .08, True), (.05, .08, False), (0., .25, False)))
def test_preview_layers_require_the_current_unexpired_analysis_frame(
        window, monkeypatch, frame_delta, analysis_age, expected):
    """A recent result cannot move to another camera exposure or survive expiry."""
    preview = CarlaPreview(window, True)
    now = time.perf_counter()
    analysis_clock = now - analysis_age
    current_clock = analysis_clock + frame_delta
    source = SimpleNamespace(
        preview_after=lambda _sequence: (2, current_clock, np.zeros((12, 16, 3), np.uint8)),
        capture_fps=lambda: 20.,
    )
    window.worker = SimpleNamespace(src=source, playing=True)
    result = FrameResult(1, .1, RoadGeometry(), SteeringOutput())
    preview.analysis = (analysis_clock, result, 20., 3.8)
    painted = []
    monkeypatch.setattr(preview, 'draw',
                        lambda frame, layers, aspect, fresh: painted.append(fresh)
                        or np.zeros((12, 16, 3), np.uint8))
    try:
        preview.play()
        preview.refresh()
        assert painted == [expected]
    finally:
        preview.close()
        window.worker = None


def test_paused_preview_can_show_the_matching_analysis_frame(window, monkeypatch):
    """Pausing restores its exact analyzed image with the usual layers."""
    preview = CarlaPreview(window, True)
    now = time.perf_counter()
    frame = np.zeros((12, 16, 3), np.uint8)
    clock = now - .08
    window.worker = SimpleNamespace(
        src=SimpleNamespace(preview_after=lambda _sequence: None, capture_fps=lambda: 20.),
        playing=True,
    )
    preview.current = (2, clock, frame)
    preview.analysis = (clock, FrameResult(1, .1, RoadGeometry(), SteeringOutput()), 20., 3.8)
    painted = []
    monkeypatch.setattr(preview, 'draw',
                        lambda image, layers, aspect, fresh: painted.append(fresh)
                        or np.zeros((12, 16, 3), np.uint8))
    try:
        preview.play()
        preview.pause()
        preview.refresh(redraw=True)
        assert painted == [True]
    finally:
        preview.close()
        window.worker = None


def test_late_analysis_stays_on_its_own_frame_and_pauses_at_full_size(app, window):
    """The analysed exposure is inspectable while new camera frames keep arriving."""
    preview = CarlaPreview(window, navigation=False)
    worker = worker_module.PlaybackWorker(window.cfg, 'unused')
    worker.live = worker.carla_live = worker.preview_active = worker.playing = True
    worker.rend = worker_module.Renderer(window.cfg)
    clock = time.perf_counter() - .5
    camera = np.full((720, 1280, 3), 18, np.uint8)
    worker.src = SimpleNamespace(
        fps=20., capture_fps=lambda: 20., capture_clock=lambda idx: clock,
        preview_after=lambda seq: (seq + 1, time.perf_counter(), camera))
    window.worker = worker
    worker.frame_ready.connect(lambda d: preview.receive({**d, 'result': d['display_result']}))
    view = window.view
    try:
        preview.play()
        for idx, brightness in [(7, 90), (8, 140)]:
            image = np.full((480, 640, 3), brightness, np.uint8)
            result = FrameResult(idx, idx / 10, RoadGeometry(), SteeringOutput(),
                                 road_mask=np.ones((240, 320), np.uint8),
                                 obstacles=[Obstacle(3, 'car', .95, (400., 220., 510., 340.))])
            worker.last = (image, result, 200.)
            worker._emit()
            assert until(app, lambda: preview.current and not preview.overlay)
            assert until(app, lambda: preview._snapshot and preview._snapshot[0].result.frame_idx == idx)
            assert view.findChild(object, "analysisInset") is None
            snapshot = preview._snapshot[1]
            assert snapshot.width() / snapshot.height() == pytest.approx(4 / 3, abs=.02)
            road = snapshot.pixelColor(snapshot.width() // 2, snapshot.height() * 2 // 3)
            assert road.green() > road.red() and road.green() > brightness
            previous = preview.current[0]
            assert until(app, lambda: preview.current[0] > previous + 2)
            assert view._img.pixelColor(640, 360).getRgb() == (18, 18, 18, 255)
            assert preview._snapshot[1] is snapshot

        preview.pause()
        assert view.findChild(object, "analysisInset") is None and '分析帧 8' in window.time_label.text()
        assert view._img.width() / view._img.height() == pytest.approx(4 / 3)
        assert view.pixmap().width() / view.pixmap().height() == pytest.approx(4 / 3, abs=.02)
        assert view._img.pixelColor(640, 640).green() > brightness
        assert view._img.pixelColor(800, 550).getRgb() != view._img.pixelColor(640, 550).getRgb()
        window.layer_boxes['mask'].setChecked(False)
        preview.refresh(redraw=True)
        assert view._img.pixelColor(640, 640).getRgb() == (140, 140, 140, 255)
        preview.play()
        assert view.findChild(object, "analysisInset") is None
    finally:
        preview.close()
        window.worker = None
    assert view.findChild(object, "analysisInset") is None


def test_layer_change_during_analysis_render_keeps_newest_exposure(app, window):
    preview = CarlaPreview(window, navigation=False)
    source = SimpleNamespace(preview_after=lambda seq: None,
                             capture_clock=lambda idx: time.perf_counter() - .5)
    window.worker = SimpleNamespace(src=source, playing=True)

    def submit(idx, value, playing):
        result = FrameResult(idx, idx / 10, RoadGeometry(), SteeringOutput(),
                             road_mask=np.ones((240, 320), np.uint8))
        preview.receive(dict(result=result, proc_ms=200., fps=5., playing=playing,
                             analysis_frame=np.full((480, 640, 3), value, np.uint8)))

    try:
        submit(1, 50, False)
        preview.play()
        submit(2, 120, True)
        window.layer_boxes['mask'].setChecked(False)
        preview.refresh(redraw=True)
        assert until(app, lambda: preview._drawing is None, 2.)
        preview.pause()
        assert '分析帧 2' in window.time_label.text()
        assert window.view._img.pixelColor(640, 640).getRgb() == (120, 120, 120, 255)
    finally:
        preview.close()
        window.worker = None


def test_preview_borrows_latest_capture_without_consuming_analysis_or_recording_slots():
    source = live.LiveSource.__new__(live.LiveSource)
    source._cond = threading.Condition()
    source._stop = False
    source._latest = (10, 2., np.zeros((8, 12, 3), np.uint8))
    source._taken, source.dropped, source.next_idx = 4, 1, 3
    assert source.preview_after(9) is source._latest
    assert source.preview_after(10) is None
    assert (source._taken, source.dropped, source.next_idx) == (4, 1, 3)
    source.interrupt()
    assert source.preview_after(9) is None


def test_no_map_projection_on_expired_camera_analysis(window):
    preview = CarlaPreview(window, True)
    frame = np.zeros((480, 640, 3), np.uint8).view(_CarlaFrame)
    frame.carla_path = decode_path(packet([(x, 0., -1.5) for x in range(2, 31)]), 640, 480)
    result = FrameResult(2, .1, RoadGeometry(), SteeringOutput())
    preview.analysis = (0., result, 200., 5.)
    layers = dict(DEFAULT_LAYERS, centerline=True)
    stale = preview.draw(frame, layers, 4/3, False)
    assert not stale.any()
    assert stale.shape[:2] == (960, 1280)
    assert not frame.any()
    preview.navigation = False
    assert not preview.draw(frame, layers, 4/3, False).any()
    preview.navigation = True
    frame.carla_path = None
    assert not preview.draw(frame, layers, 4/3, False).any()
    preview.close()


def test_camera_preview_ignores_map_annotations_and_keeps_a_consistent_crop(window):
    """A delayed analysis must not make the Qt preview jump between 4:3 and 16:9."""
    preview = CarlaPreview(window, True)
    frame = np.zeros((480, 640, 3), np.uint8).view(_CarlaFrame)
    frame.carla_path = decode_path(packet([(x, 0., -1.5) for x in range(2, 31)]), 640, 480)
    result = FrameResult(2, .1, RoadGeometry(), SteeringOutput())
    preview.analysis = (0., result, 200., 5.)
    layers = dict(DEFAULT_LAYERS, centerline=True)
    fresh = preview.draw(frame, layers, 16/9, True)
    stale = preview.draw(frame, layers, 16/9, False)
    assert fresh.shape == stale.shape == (720, 1280, 3)
    plain = preview.draw(np.zeros((480, 640, 3), np.uint8),
                         layers, 16/9, True)
    assert np.array_equal(fresh, plain) and not stale.any()
    # The surface, stop signal, and obstacle were observed on an older frame.
    # They must never be copied to the independently captured current image.
    from ruralav.types import Obstacle, TrafficSignal
    result.obstacles = [Obstacle(5, 'car', .9, (20., 110., 90., 200.))]
    result.signal = TrafficSignal(state='red', raw_state='red')
    contaminated = preview.draw(frame, layers, 16/9, False)
    np.testing.assert_array_equal(contaminated, stale)
    preview.close()


def test_live_preview_paints_directly_and_keeps_the_camera_crop(window, monkeypatch):
    from PyQt5.QtGui import QImage
    preview = CarlaPreview(window, True)
    view = window.view
    calls = []
    original = view.setPixmap
    monkeypatch.setattr(view, 'setPixmap', lambda p: calls.append(p) or original(p))
    try:
        preview.play()
        frame = QImage(80, 80, QImage.Format_RGB32)
        frame.fill(0xff804011)
        for x in range(frame.width()):
            frame.setPixel(x, 0, 0xff0000ff)
        view.set_image(frame)
        live = view.grab().toImage()
        assert live.pixelColor(live.width() // 2, 0).getRgb() == (128, 64, 17, 255)
        assert not calls
        preview.pause()
        view.set_image(frame)
        assert calls and view.pixmap().size() == view.size()
    finally:
        preview.close()


def test_preview_marks_expired_startup_frame_and_restores_on_new_analysis(app, window):
    from ruralav.gui.carla_preview import CameraPreview
    preview = CameraPreview(window)
    source = SimpleNamespace(preview_after=lambda seq: None,
                             capture_fps=lambda: 20., capture_clock=lambda idx: time.perf_counter() - (14. if idx == 1 else .3))
    window.worker = SimpleNamespace(src=source, playing=True)

    def submit(idx):
        preview.receive(dict(result=FrameResult(idx, .1, RoadGeometry(), SteeringOutput()),
                             proc_ms=300., fps=3., playing=idx > 1,
                             analysis_frame=np.full((480, 640, 3), 100, np.uint8)))

    try:
        submit(1)
        preview.play()
        assert window.view.findChild(object, "analysisInset") is None
        assert until(app, lambda: '已过期' in window.time_label.text())
        submit(2)
        assert until(app, lambda: preview.last_painted == 2)
        assert '帧 2' in window.time_label.text() and '已过期' not in window.time_label.text()
    finally:
        preview.close()
        window.worker = None


def test_refresh_before_qt_paint_coalesces_requests_and_then_borrows_the_latest(window, monkeypatch):
    from PyQt5.QtCore import QEvent

    preview = CarlaPreview(window, False)
    frame = np.zeros((12, 16, 3), np.uint8)
    newest = 1
    drawn = []
    clock = time.perf_counter()
    monkeypatch.setattr('ruralav.gui.carla_preview.time', SimpleNamespace(perf_counter=lambda: clock))
    source = SimpleNamespace(preview_after=lambda seq: (newest, clock, frame) if newest > seq else None,
                             capture_fps=lambda: 30.)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview.analysis = (clock - .6, FrameResult(1, .1, RoadGeometry(), SteeringOutput()), 200., 4.)
    monkeypatch.setattr(preview, 'draw', lambda *args: drawn.append(preview.current[0]) or frame)
    try:
        preview.play()
        preview.refresh()
        newest = 2
        preview.refresh()
        assert drawn == [1]
        preview.eventFilter(window.view, QEvent(QEvent.Paint))
        preview.eventFilter(window.view, QEvent(QEvent.Paint))
        assert len(preview.painted) == 1 and preview.last_painted == 1
        newest = 3
        preview.refresh()
        assert drawn == [1, 3]
        # A minimized or occluded window must recover without receiving a Paint.
        newest = 4
        clock += .15
        preview.refresh()
        assert drawn == [1, 3, 4]
        assert len(preview.painted) == 1
    finally:
        preview.close()
        window.worker = None


def test_analysis_cannot_mutate_the_camera_frame_borrowed_by_live_preview(monkeypatch):
    """A drawing/inference transform must not race with the preview's borrowed latest JPEG."""
    worker = worker_module.PlaybackWorker({}, 'not-opened')
    worker.live, worker.carla_live, worker.preview_active = True, True, True
    worker.playing, worker._ahead = False, None
    camera_frame = np.full((8, 12, 3), 17, np.uint8).view(_CarlaFrame)
    camera_frame.carla_path = object()
    camera_frame.carla_signal = ('red', 1.2)

    class Source:
        dropped, grabbed, recorded, record_error, record_dropped = 0, 1, 0, '', 0

        def read(self):
            return 3, camera_frame

        def time_of(self, _):
            return .3

        def capture_age_ms(self, _):
            return 0.

        def capture_fps(self):
            return 20.

    class MutatingPipe:
        def process(self, idx, t, img):
            img[:] = 91
            return FrameResult(idx, t, RoadGeometry(), SteeringOutput())

    worker.src, worker.pipe, worker.live_options, worker.lane_follower = Source(), MutatingPipe(), {}, None
    worker._emit = lambda *_: None
    assert worker._advance()
    assert worker.last[0] is not camera_frame
    assert type(worker.last[0]) is np.ndarray
    np.testing.assert_array_equal(worker.last[0], 91)
    np.testing.assert_array_equal(camera_frame, 17)




def test_analysis_only_preview_stays_on_completed_frame_and_never_drives_vehicle(app, window, monkeypatch):
    from ruralav.gui import main_window

    class SlowPipe(FakePipe):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            self.speed = SpeedSource(cfg)

        def reset(self):
            super().reset()
            # Drop the hidden live-model warm-up frame from this test's
            # completed-analysis history before the first displayed sample.
            self.processed.clear()

        def process(self, idx, *args):
            # Let the initial displayed exposure finish, then hold the next
            # result while the analysis-only view stays on the completed one.
            if self.processed:
                entered.set()
                release.wait()
            return super().process(idx, *args)

    release = threading.Event()
    entered = threading.Event()
    failures = []
    monkeypatch.setattr(main_window.QMessageBox, 'critical', lambda *args: failures.append(args[-1]))
    monkeypatch.setattr(worker_module, 'Pipeline', SlowPipe)
    calls = []
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda result, live: calls.append((result.frame_idx, live)))
    window.cfg['vehicle']['carla_navigation'] = True
    window._live_overrides.update(record=False, pipelined=False)
    window._rebuild_live_options()
    window.open_video(live.live_path(CAMERA_URL))
    try:
        loaded = until(app, lambda: window.meta and not window._loading)
        assert loaded, {'failures': failures, 'status': window.statusBar().currentMessage(),
                        'worker': window.worker, 'loading': window._loading}
        preview = window._carla_preview
        center = window.layer_boxes['centerline']
        assert center.isChecked() and center.text() == '中线识别'
        assert not preview.navigation
        assert not preview.timer.isActive()
        first_frame = preview.analysis[1].frame_idx
        window._send('toggle')
        assert until(app, entered.is_set)
        # A later capture is being analysed in the worker. The camera view
        # remains paired to the last completed result until this one finishes.
        assert preview.current[0] == first_frame and window.view._fit_image
        assert window.view.findChild(object, "analysisInset") is None
        assert preview.analysis[1].frame_idx == first_frame
        assert calls == [(first_frame, False)]
        assert window.worker.cur == first_frame
        assert window.worker.pipe.processed == [first_frame]
        window._send('pause')
        frozen = preview.current
        center.click()
        assert not preview.timer.isActive() and preview.current is frozen
        release.set()
        assert until(app, lambda: not window.worker.playing and len(calls) >= 2)
        assert calls[0] == (first_frame, False)
        assert calls[1][0] > first_frame and calls[1][1] is False
        window._send('play')
        assert until(app, lambda: preview.current is not None and preview.current[0] > frozen[0])
        window.cfg['vehicle']['carla_navigation'] = False
        open_live(app, window)
        assert window._carla_preview is None and center.text() == '中线识别' and not center.isChecked()
    finally:
        release.set()
