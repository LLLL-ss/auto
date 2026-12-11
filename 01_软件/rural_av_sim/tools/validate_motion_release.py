"""Run real models, check UI/CSV consistency, and render the reported turn comparison."""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
# Native Windows font rendering is needed for readable hidden-window captures.
os.environ.pop('QT_QPA_PLATFORM',None)
from ruralav import __version__
from ruralav.config import load_config
from ruralav.pipeline import Pipeline  # torch DLLs before Qt
from ruralav.export import FrameCSV, SteeringCSV, VideoOut
from ruralav.gui.main_window import MainWindow
from ruralav.gui.worker import to_qimage
from ruralav.video import VideoSource
from ruralav.viz.render import Renderer
from ruralav.viz.text import TextPainter
from diagnose_motion_response import OUT, baseline_class

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication

ROOT=PROJECT.parents[1]
VIDEO=ROOT/'02_原始数据/行车录像/云E29729_1.mp4'


def run_window(label, first, count, app):
    src=VideoSource(VIDEO)
    pipe=Pipeline(load_config(),VIDEO,src.width,src.height)
    renderer=Renderer(pipe.cfg,pipe.cam)
    baseline=baseline_class()(pipe.cfg,pipe.cam)
    painter=TextPainter(pipe.cfg['render']['fonts'])
    src.seek(first)
    primary=SteeringCSV(OUT/f'{label}_steering.csv')
    detail=FrameCSV(OUT/f'{label}_frames.csv',12)
    comparison=VideoOut(OUT/'急弯修复_前后对比.mp4',src.fps,(1280,432),'mp4v') if label=='reported' else None
    win=MainWindow();win.setAttribute(Qt.WA_DontShowOnScreen,True)
    win.resize(1400,880);win.show()
    win.panel.set_info(pipe.describe());win.plot.fps=src.fps
    win.slider.setRange(0,src.frame_count-1);win.controls.setEnabled(True)
    win.setWindowTitle(f'云E29729_1.mp4 · v{__version__} 转向跟踪')
    rows=[];before_rows=[];checks=[]
    try:
        for _ in range(count):
            idx,img=src.read()
            if img is None:raise RuntimeError(idx)
            r=pipe.process(idx,src.time_of(idx),img)
            old=baseline.update(img,r.t_s,r.obstacles)
            before_rows.append({'frame':idx,'valid':old.valid,'direction':old.direction,
                                'rate':old.yaw_rate_deg_s,'angle':old.turn_angle_deg})
            turn=r.vehicle_turn
            rows.append({'frame':idx,'time':r.t_s,'status':r.road.status,'heading_deg':r.steer.road_heading_deg,
                         'motion_valid':r.motion.valid,'motion_direction':r.motion.direction,
                         'motion_yaw_rate_deg_s':r.motion.yaw_rate_deg_s,'motion_turn_angle_deg':r.motion.turn_angle_deg,
                         'vehicle_turn_angle_deg':turn.angle_deg,'vehicle_turn_valid':turn.valid,
                         'vehicle_turn_direction':turn.direction,'vehicle_turn_confidence':turn.confidence,
                         'note':turn.note,'timing_ms':r.timing_ms})
            primary.write(r);detail.write(r,r.timing_ms);win.plot.add(r)
            if comparison:
                a=renderer.draw(img,replace(r,motion=old),{'hud':True,'bev':False})
                b=renderer.draw(img,r,{'hud':True,'bev':False})
                canvas=np.zeros((432,1280,3),np.uint8)
                canvas[72:]=np.hstack([cv2.resize(a,(640,360)),cv2.resize(b,(640,360))])
                painter.panel(canvas,(0,0,1280,72),[(16,4,'修改前 v0.3.1',22,(255,255,255)),
                                                  (656,4,'修改后 v0.3.2',22,(255,255,255)),
                                                  (16,36,f'时间 {r.t_s:.2f} 秒 · 同一真实模型与原始画面',19,(180,180,180))])
                comparison.write(canvas)
                if idx==7811:cv2.imencode('.jpg',canvas)[1].tofile(str(OUT/'截图位置_前后对比.jpg'))
            if idx in [226,256,7811,7838,7840,7880]:
                win.view.set_image(to_qimage(renderer.draw(img,r,{'hud':False,'bev':False})))
                win.panel.update_result({'result':r,'bev':to_qimage(renderer.draw_bev(r,(300,300))),
                                         'proc_ms':r.timing_ms['pipeline'],'fps':0.})
                win.slider.setValue(idx);win.time_label.setText(f'{int(r.t_s)//60:02d}:{int(r.t_s)%60:02d} / 20:01  帧 {idx}')
                for _ in range(4):app.processEvents()
                assert win.panel.dial.angle==turn.angle_deg or (math.isnan(win.panel.dial.angle) and not turn.valid)
                if turn.valid:
                    assert win.panel.vals['turn'].text()==f'{turn.angle_deg:+.1f}°'
                    assert win.plot.data[idx][1]==turn.angle_deg
                checks.append({'frame':idx,'valid':turn.valid,'angle':turn.angle_deg,'panel_plot_match':True})
                win.grab().save(str(OUT/f'新版界面_帧{idx}.png'))
            if idx%64==0:print(label,'processed',idx,flush=True)
    finally:
        src.close();primary.close();detail.close();win.close()
        if comparison:comparison.close()
    report={'success':True,'version':__version__,'device':pipe.device,'first':first,'count':count,
            'frames':rows,'baseline_motion':before_rows,'ui_checks':checks,
            'valid_frames':sum(r['vehicle_turn_valid'] for r in rows),
            'before_valid_frames':sum(r['valid'] for r in before_rows),
            'scope':'Actual continuous video and B0/B2/YOLO; no cached model inference; no yaw ground truth.'}
    (OUT/f'source_{label}_gpu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['frames','baseline_motion']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(2)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling,True)
    app=QApplication([]);QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    app.setFont(QFont('Microsoft YaHei',10));app.setStyle('Fusion')
    run_window('opening',0,512,app)
    cap=cv2.VideoCapture(str(VIDEO));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    first,last=round(474*fps),round(495*fps)
    run_window('reported',first,last-first,app)
