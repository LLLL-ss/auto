"""Exercise native Qt timeline gestures with the actual video/model worker."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP))
from ruralav import pipeline  # torch DLLs before Qt on Windows
from ruralav.gui.main_window import MainWindow
from PyQt5.QtCore import QEvent,QPoint,QPointF,Qt,QTimer
from PyQt5.QtGui import QFont,QFontDatabase,QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication,QStyle

RECORD=APP.parents[1]/'07_整理记录/进度条交互优化_v0.9.7_20261108'


def main():
    RECORD.mkdir(exist_ok=True)
    app=QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    app.setFont(QFont('Microsoft YaHei',10))
    app.setStyle('Fusion')
    window=MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen,True)
    window.resize(1600,1000)
    window.show()
    failures=[]
    frame_events=[]
    ticks=[]
    timer=QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda:ticks.append(time.perf_counter()))
    timer.start()

    def until(condition,timeout=55.):
        deadline=time.perf_counter()+timeout
        while not condition() and time.perf_counter()<deadline:
            app.processEvents()
            if failures:
                raise RuntimeError(failures[-1])
            QTest.qWait(5)
        assert condition(), window.statusBar().currentMessage()

    def x_of(frame):
        option,groove,handle=window.slider._parts()
        return groove.x()+handle.width()//2+QStyle.sliderPositionFromValue(
            window.slider.minimum(),window.slider.maximum(),frame,
            groove.width()-handle.width(),option.upsideDown)

    def move(x):
        QApplication.sendEvent(window.slider,QMouseEvent(QEvent.MouseMove,
            QPointF(x,window.slider.height()/2),Qt.NoButton,Qt.LeftButton,Qt.NoModifier))

    def click(frame):
        QTest.mouseClick(window.slider,Qt.LeftButton,
                         pos=QPoint(x_of(frame),window.slider.height()//2))
        return window.slider.value()

    report={}
    try:
        window.open_video(str(APP.parents[1]/'02_原始数据/行车录像/云E29415_1.mp4'))
        until(lambda:window.worker is not None)
        window.worker.failed.connect(failures.append)
        window.worker.frame_ready.connect(lambda data:frame_events.append(data['result'].frame_idx))
        until(lambda:not window._loading and window.meta is not None)
        initial_serial=window.worker._seek_serial
        QTest.mousePress(window.slider,Qt.LeftButton,pos=window.slider._parts()[2].center())
        for frame in [1100,8000,3500,10500,4974]:
            move(x_of(frame))
            assert f'帧 {window.slider.value()}' in window.time_label.text()
        target=window.slider.value()
        request_token=window._preview_token
        previews=[]
        begun=time.perf_counter()
        start_ticks=len(ticks)
        until(lambda:window._previewer is not None)
        window._previewer.ready.connect(lambda *args:previews.append(args))
        until(lambda:any(token==request_token and frame==target for token,frame,_ in previews))
        elapsed=(time.perf_counter()-begun)*1000
        assert window.worker._seek_serial==initial_serial
        assert window.user_seeking and f'帧 {target}' in window.time_label.text()
        assert window.panel.vals['turn'].text()=='—'
        assert len(ticks)>start_ticks
        window.grab().save(str(RECORD/'拖动预览_画面时间帧号.png'))
        report['drag']=dict(target_frame=target,time_s=target/window.meta['fps'],
                            label=window.time_label.text(),latest_preview_ms=elapsed,
                            ui_timer_ticks=len(ticks)-start_ticks,
                            analysis_seek_not_started_before_release=True)
        QTest.mouseRelease(window.slider,Qt.LeftButton,
                           pos=QPoint(x_of(4974),window.slider.height()//2))
        target=window._seek_target
        assert target is not None
        until(lambda:window._seek_target is None)
        assert frame_events[-1]==target and not window.worker.playing
        report['release']=dict(requested_frame=target,received_frame=frame_events[-1],paused_preserved=True)
        target=click(7724)
        until(lambda:window._seek_target is None)
        assert frame_events[-1]==target
        window.grab().save(str(RECORD/'点击进度条_跳转后分析.png'))
        report['click']=dict(requested_frame=target,received_frame=frame_events[-1],
                             label=window.time_label.text())
        # Commit successive seeks while the model is warming the first one.
        requests=[]
        for frame in [1000,12000,9000]:
            requests.append(click(frame))
        until(lambda:window._seek_target is None)
        assert frame_events[-1]==requests[-1]
        report['rapid_clicks']=dict(requests=requests,received_frame=frame_events[-1],latest_wins=True)
        target=click(0)
        until(lambda:window._seek_target is None)
        assert frame_events[-1]==target==0
        target=click(window.slider.maximum())
        until(lambda:window._seek_target is None)
        assert frame_events[-1]==target==window.slider.maximum()
        report['endpoints']=dict(first_frame=0,last_frame=target,exact=True)
        # Move away from EOF before testing resume; playing at EOF immediately
        # ends again and cannot establish a running-playback starting state.
        target=click(1000)
        until(lambda:window._seek_target is None)
        window._send('play')
        until(lambda:window.worker.playing)
        target=click(2000)
        until(lambda:window._seek_target is None)
        until(lambda:window.worker.playing)
        report['resume_playing_after_seek']=True
    finally:
        window.close()
        until(lambda:window.worker is None and window._previewer is None)
        timer.stop()
    report['background_workers_closed']=True
    (RECORD/'real_gui_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
