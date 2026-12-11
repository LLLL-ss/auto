"""Render the recorded real-model turn in native Qt with Windows font support."""
import csv
import json
import math
import os
import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
os.environ.pop('QT_QPA_PLATFORM',None)
from ruralav import pipeline  # torch DLLs before Qt
from ruralav.gui.main_window import MainWindow
from ruralav.gui.worker import to_qimage
from ruralav.types import Advisory,FrameResult,RoadGeometry,SteeringOutput,VisualMotion
from ruralav.viz.render import Renderer
from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont,QFontDatabase
from PyQt5.QtWidgets import QApplication

OUT=PROJECT.parents[1]/'07_整理记录/转向响应与掉线修复'
report=json.loads((OUT/'source_reported_gpu.json').read_text(encoding='utf-8'))
with (OUT/'reported_frames.csv').open(encoding='utf-8-sig',newline='') as f:
    detail={int(r['frame']):r for r in csv.DictReader(f)}
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling,True)
app=QApplication([]);QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
app.setFont(QFont('Microsoft YaHei',10));app.setStyle('Fusion')
win=MainWindow();win.setAttribute(Qt.WA_DontShowOnScreen,True);win.resize(1400,880);win.show()
win.setWindowTitle('云E29729_1.mp4 · v0.3.2 车辆转向角度（实跑数据复查）')
win.panel.set_info({'segmenter':'SegFormer B0','refiner':'SegFormer B2','device':'cuda','profile':'云E29729'})
win.plot.fps=15.994992408704686;win.slider.setRange(0,19200);win.controls.setEnabled(True)
cam=CameraModel(1280,720,2314.65,2314.65,640.,360.,0.,0.)
renderer=Renderer(load_config(),cam)
cap=cv2.VideoCapture(str(OUT/'急弯修复_前后对比.mp4'))
checks=[]
try:
    for row in report['frames']:
        idx=row['frame'];d=detail[idx]
        motion=VisualMotion(valid=row['motion_valid'],direction=row['motion_direction'],
                            yaw_rate_deg_s=row['motion_yaw_rate_deg_s'],turn_angle_deg=row['motion_turn_angle_deg'],
                            confidence=row['vehicle_turn_confidence'],note=row['note'])
        road=RoadGeometry(status=d['status'],confidence=float(d['confidence']),reason=d['reason'])
        r=FrameResult(idx,row['time'],road,SteeringOutput(),motion=motion,
                      advisory=Advisory(d['advisory'],d['advisory_reason']))
        win.plot.add(r)
        if idx not in [7811,7838,7840,7880]:continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx-report['first']);ok,img=cap.read();assert ok
        annotated=img[72:,640:].copy()
        win.view.set_image(to_qimage(annotated))
        win.panel.update_result({'result':r,'bev':to_qimage(renderer.draw_bev(r,(300,300))),
                                 'proc_ms':row['timing_ms']['pipeline'],'fps':0.})
        win.slider.setValue(idx);win.time_label.setText(f'{int(r.t_s)//60:02d}:{int(r.t_s)%60:02d} / 20:01  帧 {idx}')
        win.statusBar().showMessage('使用真实模型逐帧结果复查；视频画面取自同一次实跑标注录像')
        for _ in range(6):app.processEvents()
        assert win.panel.vals['turn'].text()==f'{r.vehicle_turn.angle_deg:+.1f}°'
        assert win.panel.dial.angle==win.plot.data[idx][1]==r.vehicle_turn.angle_deg
        win.grab().save(str(OUT/f'新版界面_帧{idx}.png'))
        checks.append({'frame':idx,'angle':r.vehicle_turn.angle_deg,'native_qt':True,'values_match':True})
finally:
    cap.release();win.close()
(OUT/'native_ui_check.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False,indent=2))
