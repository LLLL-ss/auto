"""Check actual Qt damage regions and unique preview paints without a simulator."""
from types import SimpleNamespace
import time

import numpy as np
from test_live_mode_gui import app, fakes, window
from PyQt5.QtCore import QEvent, QObject, QPoint, Qt

from ruralav.gui.carla_preview import CarlaPreview
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput


def test_live_pixels_skip_parent_repaint_until_pause_or_close(app, window):
    view = window.view
    parent = view.parentWidget()
    opaque_before = view.testAttribute(Qt.WA_OpaquePaintEvent)
    repaint = []

    class Background(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Paint:
                if event.region().contains(view.mapToParent(view.rect().center())):
                    repaint.append(True)
            return False

    background = Background()
    parent.installEventFilter(background)
    preview = CarlaPreview(window, False)
    clock = time.perf_counter()
    seq = 1
    source = SimpleNamespace(
        preview_after=lambda previous: (seq, clock, np.full((64, 96, 3), 53*seq, np.uint8))
        if seq > previous else None,
        capture_fps=lambda: 30., capture_clock=lambda idx: clock-1.)
    window.worker = SimpleNamespace(src=source, playing=True)
    preview.receive(dict(result=FrameResult(1, .1, RoadGeometry(), SteeringOutput()), fps=4.,
                         proc_ms=250., analysis_frame=np.zeros((64, 96, 3), np.uint8)))
    try:
        preview.play()
        preview.refresh()
        app.processEvents()
        repaint.clear()
        seq = 2
        preview.refresh()
        app.processEvents()
        assert preview.last_painted == 2
        assert view._img.pixelColor(QPoint(1, 1)).blue() == 106
        assert not repaint
        preview.pause()
        assert view.testAttribute(Qt.WA_OpaquePaintEvent) == opaque_before
        preview.play()
        seq = 3
        preview.refresh()
        app.processEvents()
        assert preview.last_painted == 3
    finally:
        preview.close()
        parent.removeEventFilter(background)
        window.worker = None
    assert view.testAttribute(Qt.WA_OpaquePaintEvent) == opaque_before


def test_resume_does_not_count_the_paused_snapshot_as_an_unpainted_camera_frame(app, window):
    preview = CarlaPreview(window, False)
    clock = time.perf_counter()
    frame = np.full((64, 96, 3), 111, np.uint8)
    source = SimpleNamespace(preview_after=lambda seq: (9, clock, frame) if seq < 9 else None,
                             capture_clock=lambda idx: clock-1., capture_fps=lambda: 30.)
    window.worker = SimpleNamespace(src=source, playing=True)
    try:
        preview.receive(dict(result=FrameResult(1, .1, RoadGeometry(), SteeringOutput()), fps=4.,
                             proc_ms=250., analysis_frame=np.zeros_like(frame)))
        preview.play()
        preview.refresh()  # The camera queued an update but Qt has not painted it yet.
        preview.pause()
        preview.play()
        window.view.repaint()
        assert preview.last_painted == 0 and not preview.painted
    finally:
        preview.close()
        window.worker = None
