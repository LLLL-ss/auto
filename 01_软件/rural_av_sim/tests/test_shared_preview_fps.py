"""CPU-only rendering regressions for both live camera preview sources."""
import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from ruralav import pipeline  # noqa: F401  Import model libraries before Qt on Windows.
from ruralav.config import load_config
from ruralav.gui.carla_preview import _display_image
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput
from ruralav.viz.render import C_CORR, C_ROAD, Renderer
from test_live_mode_gui import app, fakes, until, window  # noqa: F401  Qt and fake camera fixtures.


@pytest.mark.parametrize('shift', [0., -170., 520.])
def test_local_blends_match_full_frame_including_clipping_and_occlusion(monkeypatch, shift):
    renderer = Renderer(load_config())
    monkeypatch.setattr(renderer.tp, 'panel', lambda *args, **kwargs: None)
    rng = np.random.default_rng(37)
    frame = rng.integers(0, 256, (359, 641, 3), dtype=np.uint8)
    original = frame.copy()
    mask = np.zeros((179, 320), np.uint8)
    mask[92:155, 24:245] = 1
    mask[100, 57:89] = 0
    polygon = np.array([[120.5, 320.3], [162.2, 198.1], [252.7, 180.8], [327.6, 368.4]])
    polygon[:, 0] += shift
    box = (178.5, 182.7, 238.8, 284.2)
    result = FrameResult(2, .1, RoadGeometry(), SteeringOutput(),
                         road_mask=mask, corridor_px=polygon,
                         obstacles=[Obstacle(2, 'car', .92, box)])

    # Independent full-size reference. Mask values are binary selectors, not alpha.
    selected = cv2.resize(mask, (641, 359), interpolation=cv2.INTER_NEAREST)
    expected = frame.copy()
    tint = cv2.addWeighted(frame, 1 - renderer.alpha, np.full_like(frame, C_ROAD), renderer.alpha, 0)
    cv2.copyTo(tint, selected, expected)
    outline = np.rint(polygon * 16).astype(np.int32)
    overlay = expected.copy()
    cv2.fillPoly(overlay, [outline], C_CORR, cv2.LINE_AA, shift=4)
    painted = cv2.addWeighted(overlay, .14, expected, .86, 0)
    cv2.polylines(painted, [outline], True, (35, 35, 35), 3, cv2.LINE_AA, shift=4)
    cv2.polylines(painted, [outline], True, C_CORR, 1, cv2.LINE_AA, shift=4)
    visible = np.full(frame.shape[:2], 255, np.uint8)
    x1, y1, x2, y2 = np.rint(box).astype(int)
    cv2.rectangle(visible, (x1, y1), (x2, y2), 0, -1)
    cv2.copyTo(painted, visible, expected)
    # Suppress text and HUD icons so the entire output is comparable.
    calls = []
    blend = cv2.addWeighted

    def count_blend(src, *args, **kwargs):
        calls.append(src.shape[:2])
        return blend(src, *args, **kwargs)

    monkeypatch.setattr(cv2, 'addWeighted', count_blend)
    actual = renderer.draw(frame, result, {'obstacles': False, 'hud': False})
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(frame, original)
    assert frame.shape[:2] not in calls, 'local overlays should not blend the entire frame'


def test_live_analysis_paints_full_frame_directly_and_centers_it(app):
    from ruralav.gui.widgets import VideoView

    view = VideoView()
    view.resize(640, 360)
    view.set_realtime_preview(True)
    frame = np.full((480, 640, 3), (20, 60, 197), np.uint8)
    frame[:20] = (7, 23, 229)
    frame[-20:] = (10, 222, 11)
    view.set_image(_display_image(frame), fit=True)
    assert view.pixmap() is None or view.pixmap().isNull()
    for width, height in ((640, 360), (480, 480)):
        view.resize(width, height)
        image = view.grab().toImage()
        left, top = (width-480)//2, (height-360)//2
        assert image.pixelColor(width//2, top+5).red() == 229
        assert image.pixelColor(width//2, height-top-5).green() == 222
        assert image.pixelColor(left+3, height//2).red() == 197
        assert image.pixelColor(1, 1).red() < 75
    view.set_realtime_preview(False)
    assert view.pixmap() and not view.pixmap().isNull()


@pytest.mark.parametrize("fit", [True, False])
def test_live_preview_interpolates_only_display_pixels(app, fit):
    from ruralav.gui.widgets import VideoView

    view = VideoView()
    view.resize(640, 360)
    view.set_realtime_preview(True)
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:, 160:] = 255
    source = _display_image(frame)
    key = source.cacheKey()
    view.set_image(source, fit=fit)
    painted = view.grab().toImage()
    x, y = painted.width() // 2, painted.height() // 2
    assert 0 < painted.pixelColor(x-1, y).red() < painted.pixelColor(x, y).red() < 255
    assert view._img.cacheKey() == key
    assert source.pixelColor(159, 120).red() == 0 and source.pixelColor(160, 120).red() == 255
    assert view.pixmap() is None or view.pixmap().isNull()
    view.deleteLater()


def test_camera_only_crop_shares_pixels_until_qt_conversion():
    from types import SimpleNamespace
    from ruralav.gui.carla_preview import CarlaPreview

    preview = SimpleNamespace(timer=SimpleNamespace(isActive=lambda: True), navigation=False)
    frame = np.zeros((36, 64, 3), np.uint8)
    frame[:, 14] = (3, 7, 91)
    crop = CarlaPreview.draw(preview, frame, {}, 1., False)
    assert crop.shape == (36, 36, 3) and np.shares_memory(frame, crop)
    image = _display_image(crop)
    frame[:] = 0
    assert image.pixelColor(0, 0).getRgb() == (91, 7, 3, 255)


def test_display_image_owns_opaque_pixels_even_for_strided_crops():
    frame = np.random.default_rng(12).integers(0, 256, (27, 63, 3), dtype=np.uint8)
    crop = frame[:, 3:50]
    expected = crop.copy()
    image = _display_image(crop)
    frame[:] = 0
    for x, y in [(0, 0), (19, 23), (46, 26)]:
        assert image.pixelColor(x, y).getRgb() == (*expected[y, x, ::-1], 255)


def test_repeated_text_reuses_only_glyphs_and_keeps_current_background(monkeypatch):
    painter = Renderer(load_config()).tp
    font = painter.font(16)
    if not hasattr(font, 'getmask2'):
        pytest.skip('Pillow bitmap font')
    text = '帧 27 · 道路建议 +3.71°'
    masks = []
    rasterize = font.getmask2

    def count_mask(*args, **kwargs):
        masks.append(args[0])
        return rasterize(*args, **kwargs)

    rng = np.random.default_rng(5)
    frames = [rng.integers(0, 256, (48, 310, 3), dtype=np.uint8) for _ in range(2)]
    for i, frame in enumerate(frames):
        x, color = 7 + 9 * i, (60, 200, 220 - 130 * i)
        expected = Image.fromarray(frame[:, :, ::-1])
        ImageDraw.Draw(expected).text((x, 9), text, font=font, fill=color[::-1])
        with monkeypatch.context() as patch:
            patch.setattr(font, 'getmask2', count_mask)
            painter.panel(frame, (0, 0, 310, 48), [(x, 9, text, 16, color)], alpha=0.)
        np.testing.assert_array_equal(frame, np.asarray(expected)[:, :, ::-1])
    assert masks == [text]


@pytest.mark.parametrize('simulated', [False, True])
def test_raw_camera_switch_keeps_analysis_and_controls_on_the_original_exposure(
        app, window, monkeypatch, simulated):
    import time
    from types import SimpleNamespace

    from ruralav.gui.carla_preview import CameraPreview

    captured = []
    source = SimpleNamespace(capture_clock=lambda _: clock, capture_fps=lambda: 30.,
                             set_preview_wakeup=captured.append,
                             preview_after=lambda i: latest if i < latest[0] else None)
    window.worker = SimpleNamespace(playing=True, src=source)
    preview = CameraPreview(window)
    if simulated:
        window._carla_preview = preview
    else:
        window._vision_preview = preview
    window.controls.setEnabled(True)
    window._apply_mode(True)
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda *a, **kw: pytest.fail('preview drove controls'))
    original = np.full((360, 640, 3), 51, np.uint8)
    result = FrameResult(4, .2, RoadGeometry(), SteeringOutput(), road_mask=np.ones((90, 160), np.uint8))
    clock = time.perf_counter()
    latest = (97, clock, original)
    try:
        preview.receive(dict(result=result, proc_ms=145., fps=5., analysis_frame=original, playing=False))
        preview.play()
        assert preview.analysis_only and window.view.findChild(object, "analysisInset") is None
        assert window.raw_camera.isVisible() and not window.raw_camera.isChecked()
        annotated = window.view._img
        assert annotated.pixelColor(annotated.width() // 2, annotated.height() * 2 // 3).green() > 51
        window.raw_camera.click()
        assert until(app, lambda: preview.last_painted == 97 and window.view.findChild(object, "analysisInset") is None)
        assert captured[-1] and preview.analysis[1] is result
        # Even when the analysis has the exact same exposure, raw mode stays unpainted.
        assert window.view._img.pixelColor(200, 260).getRgb() == (51, 51, 51, 255)
        assert preview._snapshot[0].result.frame_idx == 4
        latest = (98, time.perf_counter(), np.full_like(original, 122))
        captured[-1]()
        assert until(app, lambda: preview.last_painted == 98)
        assert window.view._img.pixelColor(200, 260).getRgb() == (122, 122, 122, 255)
        assert preview.fps(time.perf_counter()) > 0 and '分析 5.0' in window.time_label.text()
        assert preview.analysis_count == 1 and preview.paint_count == 2
        for idx in (4, 9):  # Re-display the same result, then a nonconsecutive one.
            preview.receive(dict(result=FrameResult(idx, .4, RoadGeometry(), SteeringOutput()),
                                 proc_ms=145., fps=5., analysis_frame=original, playing=True))
        assert preview.analysis_count == 2
        window.raw_camera.click()
        assert captured[-1] is None and window.view.findChild(object, "analysisInset") is None
        assert until(app, lambda: preview.last_painted == 9 and preview.current[2] is original)
        img = window.view._img
        assert window.view._fit_image and img.pixelColor(img.width() // 2, img.height() * 2 // 3).green() == 51
        window.raw_camera.click()
        preview.pause()
        assert captured[-1] is None and window.view.findChild(object, "analysisInset") is None
        assert '分析帧 9' in window.time_label.text()
        assert window.view._fit_image and not preview.timer.isActive()
    finally:
        window._close_carla_preview()
        window.worker = None


def test_raw_camera_keeps_painting_while_worker_waits_without_delivering_extra_controls(
        app, window, monkeypatch):
    from threading import Event
    from test_live_mode_gui import FakePipe, open_live, open_recording, worker_module

    blocked, release = Event(), Event()

    class SlowAnalysis(FakePipe):
        def reset(self):
            self.processed.clear()

        def process(self, idx, *args):
            if self.processed and not release.is_set():
                blocked.set()
                release.wait(5.)
            return super().process(idx, *args)

    controls = []
    monkeypatch.setattr(worker_module, 'Pipeline', SlowAnalysis)
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda result, live: controls.append((result.frame_idx, live)))
    window.cfg['vehicle']['live_camera'] = True
    worker = open_live(app, window, pipelined=False)
    try:
        first = worker.cur
        assert window.raw_camera.isVisible()
        window.raw_camera.click()
        window._send('play')
        assert until(app, blocked.is_set)
        preview = window._live_preview
        assert until(app, lambda: len(preview.painted) >= 3)
        assert window.view.findChild(object, "analysisInset") is None
        assert worker.cur == first and controls == [(first, False)]
        window._send('pause')
        assert window.view.findChild(object, "analysisInset") is None and window.view._fit_image
        release.set()
        assert until(app, lambda: not worker.playing and len(controls) == 2)
        assert not controls[-1][1]
        open_recording(app, window)
        assert not window.raw_camera.isVisible() and not window.raw_camera.isChecked()
    finally:
        release.set()


@pytest.mark.parametrize(('raw', 'step'), [(True, False), (False, False), (True, True)])
def test_quick_resume_rejects_inflight_analysis_from_before_pause(app, window, monkeypatch, raw, step):
    from threading import Event
    from test_live_mode_gui import FakePipe, open_live, worker_module

    entered, release = Event(), Event()

    class DelayedAnalysis(FakePipe):
        def reset(self):
            self.processed.clear()

        def process(self, idx, *args):
            if len(self.processed) == 1:
                self.old = idx
                entered.set()
                release.wait(5.)
            return super().process(idx, *args)

    monkeypatch.setattr(worker_module, 'Pipeline', DelayedAnalysis)
    controls = []
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda result, live: controls.append((result.frame_idx, live)))
    window.cfg['vehicle']['live_camera'] = True
    worker = open_live(app, window, pipelined=False)
    try:
        window.raw_camera.setChecked(raw)
        if step:
            window._send('step', 1)
        else:
            window._send('play')
        assert until(app, entered.is_set)
        old = worker.pipe.old
        if not step:
            window._send('pause')
        window._send('play')
        release.set()
        assert until(app, lambda: any(idx > old and live for idx, live in controls))
        assert all(idx != old for idx, live in controls)
    finally:
        release.set()


def test_raw_stale_capture_warning_resizes_and_paints_once_per_exposure(app, window, monkeypatch):
    import time
    from types import SimpleNamespace
    from ruralav.gui import carla_preview

    now = time.perf_counter()
    monkeypatch.setattr(carla_preview, 'time', SimpleNamespace(perf_counter=lambda: now))
    image = np.full((360, 640, 3), 101, np.uint8)
    latest = 17, now, image
    source = SimpleNamespace(capture_clock=lambda idx: now, capture_fps=lambda: 30.,
                             preview_after=lambda i: latest if latest[0] > i else None)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview = window._vision_preview = carla_preview.CameraPreview(window)
    try:
        preview.receive(dict(result=FrameResult(3, .1, RoadGeometry(), SteeringOutput()),
                             proc_ms=20., fps=5., analysis_frame=image, playing=False))
        preview.set_raw_camera(True)
        preview.play()
        preview.refresh()
        assert until(app, lambda: preview.last_painted == 17)
        window.resize(1050, 650)
        window.view.repaint()
        assert preview.last_painted == 17
        now += 2.5
        preview.refresh()
        assert '已过期' in window.time_label.text()
        assert window.view.findChild(object, "analysisInset") is None
        assert preview.paint_count == 1
        latest = 26, now, np.full_like(image, 201)
        preview.refresh()
        assert until(app, lambda: preview.last_painted == 26)
        assert preview.paint_count == 2
        assert '已过期' not in window.time_label.text()
        assert window.view._img.pixelColor(5, 5).blue() == 201
        preview.pause()
        preview.play()
        now += .4
        preview.refresh()
        assert '等待' in window.time_label.text() and window.view.findChild(object, "analysisInset") is None
    finally:
        window._close_carla_preview()
        window.worker = None


def test_switching_modes_during_a_layer_change_discards_the_previous_render(app, window, monkeypatch):
    import time
    from threading import Event
    from types import SimpleNamespace
    from ruralav.gui.carla_preview import CameraPreview

    entered, release, waiting, finish = Event(), Event(), Event(), Event()
    camera = np.full((360, 640, 3), 75, np.uint8)
    clock = time.perf_counter()
    source = SimpleNamespace(capture_clock=lambda _: clock, capture_fps=lambda: 30.,
                             preview_after=lambda i: (44, clock, camera) if i < 44 else None)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview = window._vision_preview = CameraPreview(window)

    def draw(frame, result, layers, ms, aspect):
        if layers['mask']:
            entered.set()
            release.wait(5.)
        else:
            waiting.set()
            finish.wait(5.)
        return np.full_like(camera, 100 if layers['mask'] else 190)

    def submit(idx, playing):
        preview.receive(dict(result=FrameResult(idx, .1, RoadGeometry(), SteeringOutput()),
                             proc_ms=20., fps=5., analysis_frame=camera, playing=playing))

    try:
        submit(1, False)
        monkeypatch.setattr(preview._analysis_renderer, 'draw', draw)
        preview.play()
        submit(2, True)
        assert until(app, entered.is_set)
        window.layer_boxes['mask'].setChecked(False)
        preview.set_raw_camera(True)
        release.set()
        assert until(app, waiting.is_set)
        assert preview._snapshot[0].result.frame_idx == 1
        finish.set()
        assert until(app, lambda: preview._drawing is None)
        assert preview._snapshot[0].result.frame_idx == 2
        assert preview._snapshot[1].pixelColor(1, 1).red() == 190
    finally:
        release.set()
        finish.set()
        window._close_carla_preview()
        window.worker = None


def test_camera_loss_recovery_and_source_change_drop_queued_raw_wakes(app, window, monkeypatch):
    import time
    from test_live_mode_gui import FakeCamera, open_live

    def initialize(self, source, api=None):
        self.brightness = 35 if source == 0 else 164

    def read(self):
        time.sleep(.02)
        if self.fail:
            return False, None
        return True, np.full((120, 200, 3), self.brightness, np.uint8)

    monkeypatch.setattr(FakeCamera, '__init__', initialize)
    monkeypatch.setattr(FakeCamera, 'read', read)
    window.cfg['vehicle']['live_camera'] = True
    worker = open_live(app, window, pipelined=False)
    window.raw_camera.click()
    window._send('play')
    current = window._live_preview
    assert until(app, lambda: current.paint_count > 1)
    FakeCamera.fail = True
    try:
        assert until(app, lambda: '实时画面中断' in window.holds, 4.)
        assert not current.timer.isActive() and worker.src._preview_wakeup is None
        assert window.view._fit_image and window.view.findChild(object, "analysisInset") is None
        frozen = current.paint_count
    finally:
        FakeCamera.fail = False
    window._send('play')
    assert until(app, lambda: current.paint_count > frozen + 1)
    assert window.view._img.pixelColor(9, 9).red() == 35
    worker.src._preview_wakeup()  # Qt has not handled the old capture event yet.
    window.open_video('live:1')
    assert worker.src._preview_wakeup is None
    assert until(app, lambda: window.worker is not worker and window.meta and not window._loading)
    assert not window.raw_camera.isChecked() and window.view.findChild(object, "analysisInset") is None
    window.raw_camera.click()
    window._send('play')
    assert until(app, lambda: window._live_preview.paint_count > 2)
    assert window.view._img.pixelColor(9, 9).red() == 164


def test_stalled_gui_skips_superseded_displays_but_preserves_all_controls(app, window, monkeypatch):
    from threading import Event
    from test_live_mode_gui import FakePipe, open_live, worker_module

    blocked, release = Event(), Event()

    class Burst(FakePipe):
        def reset(self):
            self.processed.clear()

        def process(self, idx, *args):
            # Freeze the next analysis once six complete packets are in Qt.
            if len(self.processed) == 7:
                blocked.set()
                release.wait(5.)
            return super().process(idx, *args)

    controls, panels = [], []
    monkeypatch.setattr(worker_module, 'Pipeline', Burst)
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda r, live: controls.append((r.frame_idx, live)))
    monkeypatch.setattr(window.panel, 'update_result', panels.append)
    window.cfg['vehicle']['live_camera'] = True
    worker = open_live(app, window, pipelined=False)
    try:
        window._send('play')
        assert blocked.wait(3.)
        assert until(app, lambda: controls[-1][0] == worker.cur)
        frames = worker.pipe.processed
        assert controls == [(idx, i > 0) for i, idx in enumerate(frames)]
        assert window._live_preview.analysis_count == len(frames)
        assert [d['result'].frame_idx for d in panels] == [frames[0], frames[-1]]
        last = panels[-1]
        assert 0 <= last['live_queue_ms'] <= last['live_latency_ms']
        assert 0 <= last['live_analysis_ms'] <= last['proc_ms']
        assert 0 <= last['live_read_ms'] <= last['proc_ms']
    finally:
        release.set()


@pytest.mark.parametrize('simulated', [False, True])
def test_sustained_slow_analysis_keeps_single_annotated_view_until_explicit_switch(
        app, window, monkeypatch, simulated):
    from types import SimpleNamespace
    import time
    from ruralav.gui.carla_preview import CameraPreview

    frame = np.full((120, 200, 3), 71, np.uint8)
    now = time.perf_counter()
    source = SimpleNamespace(capture_clock=lambda i: now, capture_fps=lambda: 30.,
                             preview_after=lambda i: (88, now, frame) if i < 88 else None)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview = CameraPreview(window)
    if simulated:
        window._carla_preview = preview
    else:
        window._vision_preview = preview
    window.controls.setEnabled(True)
    window._apply_mode(True)
    monkeypatch.setattr(window.vehicle, 'on_frame', lambda *a, **kw: pytest.fail('preview drove controls'))

    def submit(i, fps=5., **kw):
        result = FrameResult(i, i*.2, RoadGeometry(), SteeringOutput())
        preview.receive(dict(result=result, proc_ms=1000./fps, fps=fps,
                             analysis_frame=frame, playing=True), **kw)

    try:
        preview.play()
        for i in range(1, 6):
            submit(i, 25.)
        for _ in range(5):
            submit(6)
        submit(7, superseded=True)
        assert preview.analysis_only
        for i in range(8, 12):
            submit(i)
        assert preview.analysis_only and not window.raw_camera.isChecked()
        assert until(app, lambda: preview.last_painted == 11)
        assert window.view._fit_image and preview.current[0] == 11
        window.raw_camera.click()
        assert until(app, lambda: preview.last_painted == 88)
        assert window.view.findChild(object, "analysisInset") is None
        window.raw_camera.click()
        for i in range(12, 20):
            submit(i)
        assert preview.analysis_only and not window.raw_camera.isChecked()
        assert until(app, lambda: preview.last_painted == 19)
    finally:
        window._close_carla_preview()
        window.worker = None


def test_autoplay_uses_capture_rate_without_changing_the_analysis_source(app, window):
    from test_live_mode_gui import open_live
    window.autoplay_live = True
    worker = open_live(app, window, pipelined=False)
    assert not window.raw_camera.isChecked() and not window._live_preview.raw_camera
    assert window._live_preview.analysis_only
    assert until(app, lambda: worker.playing and window._live_preview.paint_count >= 2)
    window.raw_camera.click()
    assert window._live_preview.raw_camera and not window._live_preview.analysis_only
    assert until(app, lambda: window._live_preview.paint_count >= 4)
    window.raw_camera.click()
    assert not window._live_preview.raw_camera and window._live_preview.analysis_only
    assert until(app, lambda: window._live_preview.paint_count >= 6)
    assert worker.playing
