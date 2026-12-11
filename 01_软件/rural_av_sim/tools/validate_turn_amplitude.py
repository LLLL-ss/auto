"""Verify native Qt presentation and a fresh standard export from real frames."""
from pathlib import Path
import csv
import json
import os
import pickle
import sys

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP))
from ruralav import pipeline  # Initialize torch DLLs before Qt on Windows.
from ruralav.config import load_config
from ruralav.export import export_session
from ruralav.gui.main_window import MainWindow
from ruralav.gui.worker import to_qimage
from ruralav.viz.render import DEFAULT_LAYERS,Renderer
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont,QFontDatabase
from PyQt5.QtWidgets import QApplication
import cv2

RECORD = APP.parents[1]/'07_整理记录/转向幅度优化_v0.9.6_20261108'


def main():
    with (RECORD/'full_pipeline/screenshot_result.pkl').open('rb') as handle:
        data=pickle.load(handle)
    app=QApplication([])
    QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
    app.setFont(QFont('Microsoft YaHei',10))
    app.setStyle('Fusion')
    win=MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen,True)
    win.resize(1600,1000)
    win.show()
    win.setWindowTitle('云E29415_1.mp4 · v0.9.6 短时转向角（实际模型结果）')
    win.panel.set_info(dict(segmenter='SegFormer B0',refiner='SegFormer B2',
                            device='cuda',profile='云E29415'))
    renderer=Renderer(data['cfg'],data['camera'])
    result=data['result']
    win.plot.fps=15.994
    win.slider.setRange(0,19200)
    win.controls.setEnabled(True)
    for r in data['history']:
        win.plot.add(r)
        win.reference_plot.add(r)
    win.view.set_image(to_qimage(renderer.draw(data['image'],result,
                                              {**DEFAULT_LAYERS,'bev':False})))
    win.panel.update_result(dict(result=result,bev=to_qimage(renderer.draw_bev(result,(300,300))),
                                 proc_ms=result.timing_ms.get('pipeline',0.),fps=0.))
    win.slider.setValue(result.frame_idx)
    win.time_label.setText(f'08:02 / 20:01  帧 {result.frame_idx}')
    win.statusBar().showMessage('v0.9.6 · 原始录像逐帧推理；短时角与本次累计偏转分别显示')
    for _ in range(8):
        app.processEvents()
    turn=result.vehicle_turn
    assert win.panel.vals['turn'].text()==f'{turn.angle_deg:+.1f}°'
    assert win.panel.dial.angle==win.plot.data[result.frame_idx][1]==turn.angle_deg
    assert win.panel.vals['cumulative_turn'].text()==f'{result.motion.turn_angle_deg:+.1f}°'
    win.grab().save(str(RECORD/'新版界面_8分02秒.png'))
    win.close()
    # Exercise the public exporter, rather than only directly writing CSV rows.
    folder, summary=export_session(load_config(), APP.parents[1]/
        '02_原始数据/行车录像/云E29415_1.mp4', RECORD/'standard_export',
        start_s=482., end_s=483.5, write_video=True)
    exported={}
    for name in ['frames.csv','steering.csv','steering_reference.csv','obstacles.csv']:
        with (folder/name).open(encoding='utf-8-sig',newline='') as handle:
            rows=list(csv.DictReader(handle))
        assert all(None not in row and all(v is not None for v in row.values()) for row in rows)
        exported[name]=rows
    assert summary['frames']==24, summary
    for short,detail in zip(exported['steering.csv'],exported['frames.csv']):
        assert short['vehicle_turn_angle_deg']==detail['vehicle_turn_angle_deg']
        assert short['cumulative_yaw_angle_deg']==detail['motion_turn_angle_deg']
        assert short['cumulative_yaw_angle_deg']==detail['cumulative_yaw_angle_deg']
        assert short['front_wheel_reference_deg']==''
        assert short['local_turn_horizon_s']=='1.0'
    meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    assert meta['app']=='ruralav 0.9.6'
    assert '1' in str(meta['local_turn_horizon_s'])
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'))
    decoded=0
    while True:
        ok,image=cap.read()
        if not ok:
            break
        assert image.shape[:2]==(720,1280)
        decoded+=1
    cap.release()
    assert decoded==24
    report=dict(native_qt_values_match=True,main_angle_deg=turn.angle_deg,
                cumulative_deg=result.motion.turn_angle_deg,frame=result.frame_idx,
                export_folder=str(folder),export_frames=24,decoded_video_frames=decoded,
                csv_columns_aligned=True,csv_values_consistent=True,
                front_wheel_unavailable_without_calibration=True,
                export_warmup='Independent export begins at482s, therefore its event cumulative differs from continuous450s run.')
    (RECORD/'ui_export_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
