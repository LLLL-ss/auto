"""Timeline user flows, stale-result protection and actual preview decoding."""
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from ruralav import pipeline  # noqa: E402,F401 (torch before Qt on Windows)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtCore import QEvent, QObject, QPoint, QPointF, Qt, pyqtSignal  # noqa: E402
from PyQt5.QtGui import QColor, QImage, QMouseEvent  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from ruralav.gui import main_window, seek as seek_module  # noqa: E402
from ruralav.gui.seek import SeekPreviewWorker, SeekSlider  # noqa: E402
from ruralav.gui.worker import PlaybackWorker  # noqa: E402
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput  # noqa: E402
from test_gui_loading import ControlledWorker, metadata  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def spin(app, predicate, timeout=3000):
    deadline = time.monotonic() + timeout/1000
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(5)
    assert predicate(), 'Timed out waiting for asynchronous preview'


class RecordingWorker(ControlledWorker):
    def __init__(self, *args):
        super().__init__(*args)
        self.commands = []

    def send(self, *command):
        self.commands.append(command)


class ControlledPreview(QObject):
    ready = pyqtSignal(int, int, object)
    failed = pyqtSignal(int, str)
    finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.requests = []
        self.running = False

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def request(self, *args):
        self.requests.append(args)

    def cancel(self):
        pass

    def stop(self):
        self.running = False
        self.finished.emit()


def packet(index):
    image = QImage(320,180,QImage.Format_RGB32)
    image.fill(QColor('black'))
    return dict(image=image, bev=image,
                result=FrameResult(index,index/16,RoadGeometry(),SteeringOutput()),
                proc_ms=10.,fps=16.)


@pytest.fixture
def window(app, monkeypatch):
    monkeypatch.setattr(main_window, 'PlaybackWorker', RecordingWorker)
    monkeypatch.setattr(main_window, 'SeekPreviewWorker', ControlledPreview)
    window = main_window.MainWindow()
    window.open_video('test.mp4')
    window.show()
    app.processEvents()
    window.worker.opened.emit(metadata())
    window.worker.frame_ready.emit(packet(0))
    yield window
    if window.worker:
        window.worker.finish()
    window.close()
    app.processEvents()


def test_click_anywhere_jumps_to_pointer_instead_of_one_page(app):
    slider = SeekSlider()
    slider.resize(1000,30)
    slider.setRange(0,1000)
    slider.show()
    app.processEvents()
    released = []
    slider.sliderReleased.connect(lambda: released.append(slider.value()))
    try:
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(750,15))
        assert 740 <= slider.value() <= 760
        assert released == [slider.value()]
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(0,15))
        assert slider.value() == 0
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(999,15))
        assert slider.value() == 1000
    finally:
        slider.close()


def test_drag_updates_before_release_and_preserves_handle_grab_offset(app):
    slider = SeekSlider()
    slider.resize(1000,30)
    slider.setRange(0,1000)
    slider.setValue(200)
    slider.show()
    app.processEvents()
    moved, released = [], []
    slider.sliderMoved.connect(moved.append)
    slider.sliderReleased.connect(lambda:released.append(slider.value()))
    try:
        _,_,handle = slider._parts()
        QTest.mousePress(slider,Qt.LeftButton,pos=handle.center()+QPoint(3,0))
        assert abs(slider.value()-200) <= 1
        # Offscreen Qt does not consistently deliver cursor-warp mouse moves.
        QApplication.sendEvent(slider,QMouseEvent(QEvent.MouseMove,QPointF(800,15),
                                                   Qt.NoButton,Qt.LeftButton,Qt.NoModifier))
        assert 790 <= slider.value() <= 810
        assert moved and not released and slider.isSliderDown()
        QTest.mouseRelease(slider,Qt.LeftButton,pos=QPoint(800,15))
        assert released == [slider.value()]
    finally:
        slider.close()


def test_right_to_left_slider_and_single_frame_are_bounded(app):
    slider = SeekSlider()
    slider.resize(500,30)
    slider.setRange(0,100)
    slider.setLayoutDirection(Qt.RightToLeft)
    slider.show()
    app.processEvents()
    try:
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(0,15))
        assert slider.value() == 100
        slider.setRange(0,0)
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(250,15))
        assert slider.value() == 0
    finally:
        slider.close()


@pytest.mark.parametrize('playing',[False,True])
def test_drag_time_and_image_follow_target_without_old_frame_overwrite(app,window,playing):
    window.worker.playing = playing
    window.slider.setSliderDown(True)
    window.slider.setSliderPosition(96)
    assert window.user_seeking
    assert '00:06.000' in window.time_label.text() and '帧 96' in window.time_label.text()
    assert window.panel.vals['turn'].text() == '—'
    assert window.panel.vals['range_scale'].text() != '—'
    assert window.panel.calib.text()
    assert window.worker.commands == [('pause',)]
    window._preview_timer.stop()
    window._dispatch_preview()
    previewer = window._previewer
    token = window._preview_token
    image = QImage(320,180,QImage.Format_RGB32)
    image.fill(QColor('green'))
    previewer.ready.emit(token,96,image)
    assert window.view._img.pixelColor(0,0) == QColor('green')
    window.worker.frame_ready.emit(packet(1))
    assert window.view._img.pixelColor(0,0) == QColor('green')
    assert '帧 96' in window.time_label.text()
    window.slider.setSliderDown(False)
    assert window.worker.commands[:2] == [('pause',),('seek',96)]
    assert (('play',) in window.worker.commands) == playing
    window.worker.frame_ready.emit(packet(40))
    assert window._seek_target == 96 and '帧 96' in window.time_label.text()
    window.worker.frame_ready.emit(packet(96))
    assert window._seek_target is None and '预览' not in window.time_label.text()
    assert '帧 96' in window.time_label.text()
    previewer.ready.emit(token,96,image)
    assert window.view._img.pixelColor(0,0) == QColor('black')


def test_rapid_requests_and_video_switch_ignore_stale_previews(app,window):
    window.slider.setSliderDown(True)
    window.slider.setSliderPosition(16)
    first = window._preview_token
    window.slider.setSliderPosition(32)
    latest = window._preview_token
    window._preview_timer.stop()
    window._dispatch_preview()
    assert window._previewer.requests[-1] == ('test.mp4',32,latest)
    image = QImage(10,10,QImage.Format_RGB32)
    image.fill(QColor('red'))
    window._previewer.ready.emit(first,16,image)
    assert window.view._img.pixelColor(0,0) == QColor('black')
    decoder = window._previewer
    window.open_video('second.mp4')
    decoder.ready.emit(latest,32,image)
    assert window.view.loading and window.view._img is None


def test_keyboard_home_end_commits_exact_position(app,window):
    window.slider.setFocus()
    QTest.keyClick(window.slider,Qt.Key_End)
    assert ('seek',159) in window.worker.commands
    assert window._seek_target == 159
    QTest.keyClick(window.slider,Qt.Key_Home)
    assert window.worker.commands[-1] == ('seek',0)
    assert window._seek_target == 0


@pytest.mark.parametrize('fraction',[0.,.5,1.])
def test_hover_shows_pointer_time_above_timeline_without_seeking(app,window,fraction):
    original_value=window.slider.value()
    original_text=window.time_label.text()
    original_image=window.view._img.cacheKey()
    x=round(fraction*(window.slider.width()-1))
    frame=window.slider.value_at(x)
    QApplication.sendEvent(window.slider,QMouseEvent(QEvent.MouseMove,QPointF(x,8),
                                                     Qt.NoButton,Qt.NoButton,Qt.NoModifier))
    assert window.seek_hint.isVisible()
    assert f'帧 {frame}' in window.seek_hint.text()
    assert main_window._mmss_precise(frame/16) in window.seek_hint.text()
    assert window.seek_hint.geometry().bottom()<window.slider.mapTo(window,QPoint(0,0)).y()-8
    assert 0<=window.seek_hint.x() and window.seek_hint.geometry().right()<window.width()
    assert window.slider.value()==original_value
    assert window.time_label.text()==original_text
    assert window.view._img.cacheKey()==original_image
    assert not window.worker.commands and window._previewer is None
    assert not window.slider.toolTip()
    # Normal playback does not dismiss the time under a stationary cursor.
    window.worker.frame_ready.emit(packet(1))
    assert window.seek_hint.isVisible() and f'帧 {frame}' in window.seek_hint.text()
    QApplication.sendEvent(window.slider,QEvent(QEvent.Leave))
    assert not window.seek_hint.isVisible()


def test_hover_during_pending_seek_survives_target_analysis(app,window):
    window.slider.setSliderDown(True)
    window.slider.setSliderPosition(96)
    window.slider.setSliderDown(False)
    window._seek_hovered(120,window.slider.width()-10)
    window.worker.frame_ready.emit(packet(96))
    assert window._seek_target is None
    assert window.seek_hint.isVisible() and '帧 120' in window.seek_hint.text()


def test_preview_label_does_not_resize_timeline_under_pointer(app,window):
    app.processEvents()
    before=window.slider.width()
    window.slider.setSliderDown(True)
    window.slider.setSliderPosition(120)
    app.processEvents()
    assert window.slider.width()==before
    window.slider.setSliderDown(False)
    app.processEvents()
    assert window.slider.width()==before


def test_queued_old_seeks_are_skipped_and_in_progress_seek_yields_to_latest():
    worker = PlaybackWorker({'gui':{'seek_warmup_frames':2}},'test.mp4')
    frames, resets = [], []

    class Source:
        frame_count = 100
        next_idx = 0
        def seek(self,index):
            self.next_idx = index
        def read(self):
            index=self.next_idx
            self.next_idx += 1
            return index,object()
        def time_of(self,index):
            return index/16

    worker.src = Source()
    def process(index,*_):
        frames.append(index)
        if index == 48:
            worker.send('seek',80)
    worker.pipe = SimpleNamespace(reset=lambda:resets.append(True),process=process)
    shown = []
    worker._advance = lambda:shown.append(worker.src.next_idx)
    worker.send('seek',10)
    worker.send('seek',50)
    worker._handle(worker.cmds.get_nowait())
    assert not resets  # request10 is already obsolete before it starts
    worker._handle(worker.cmds.get_nowait())
    assert frames == [48] and not shown
    worker._handle(worker.cmds.get_nowait())
    assert shown == [80] and frames == [48,78,79]


def test_preview_decodes_exact_frames_and_closes_on_stop(app,tmp_path):
    video = tmp_path/'preview.avi'
    output = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),16.,(160,90))
    assert output.isOpened()
    for index in range(40):
        frame = np.zeros((90,160,3),np.uint8)
        frame[:]=[20,index*5,200-index*3]
        output.write(frame)
    output.release()
    decoder = SeekPreviewWorker()
    ready, failed = [], []
    decoder.ready.connect(lambda *args:ready.append(args))
    decoder.failed.connect(lambda *args:failed.append(args))
    # Several requests before the thread starts must collapse to the newest.
    decoder.request(video,5,1)
    decoder.request(video,10,2)
    decoder.request(video,30,3)
    decoder.start()
    try:
        spin(app,lambda:bool(ready or failed))
        assert not failed and [r[:2] for r in ready] == [(3,30)]
        color=ready[-1][2].pixelColor(80,45)
        assert color.green() == pytest.approx(150,abs=5)
        decoder.request(video,0,4)
        spin(app,lambda:len(ready)==2)
        assert ready[-1][:2] == (4,0)
        assert ready[-1][2].pixelColor(80,45).green() < 5
    finally:
        decoder.stop()
        assert decoder.wait(3000)


def test_preview_discards_in_flight_result_after_newer_request(app,monkeypatch):
    reading, proceed = threading.Event(),threading.Event()
    sources=[]

    class Source:
        frame_count=100
        def __init__(self,*_):
            self.target=0
            self.closed=False
            sources.append(self)
        def seek(self,target):
            self.target=target
        def read(self):
            if self.target==10:
                reading.set()
                assert proceed.wait(2.)
            return self.target,np.zeros((20,20,3),np.uint8)
        def close(self):
            self.closed=True

    monkeypatch.setattr(seek_module,'VideoSource',Source)
    decoder=SeekPreviewWorker()
    received=[]
    decoder.ready.connect(lambda *args:received.append(args))
    decoder.request('video.mp4',10,1)
    decoder.start()
    try:
        spin(app,reading.is_set)
        decoder.request('video.mp4',80,2)
        proceed.set()
        spin(app,lambda:bool(received))
        assert [r[:2] for r in received]==[(2,80)]
    finally:
        proceed.set()
        decoder.stop()
        assert decoder.wait(3000)
    assert sources[0].closed


def test_closing_stops_preview_without_waiting_in_gui_thread(app,window,monkeypatch):
    window.slider.setSliderDown(True)
    window._dispatch_preview()
    decoder = window._previewer
    # A slow decoder reports finished asynchronously.
    monkeypatch.setattr(decoder,'stop',lambda:None)
    window.close()
    assert window._closing and decoder.isRunning() and window.isVisible()
    window.worker.finish()
    app.processEvents()
    assert window.isVisible()
    decoder.running = False
    decoder.finished.emit()
    app.processEvents()
    assert not window.isVisible()
