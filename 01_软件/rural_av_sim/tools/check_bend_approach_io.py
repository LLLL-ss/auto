"""Verify actual GUI playback/seek evidence and native CSV/video reconstruction."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from ruralav.geometry.camera import CameraModel
from tools.validate_bend_approach import RECORD


def main():
    checks=RECORD/'release_checks'
    gui=json.loads((checks/'gui.json').read_text(encoding='utf-8'))
    assert gui['success'] and gui['version']=='0.9.4' and gui['worker_stopped']
    assert gui['playback']['backward_seek_completed']
    assert '连接推算' in gui['path_status']
    folders=[folder for folder in (checks/'export_final').iterdir() if (folder/'frames.csv').is_file()]
    assert len(folders)==1
    folder=folders[0]
    with (folder/'frames.csv').open(encoding='utf-8-sig',newline='') as file:
        rows=list(csv.DictReader(file))
    assert rows and all(None not in row for row in rows)
    count=0;approaches=0;max_delta=0.
    for row in rows:
        if row['path_model']!='polyline':continue
        count+=1
        reference=np.asarray(json.loads(row['reference_ground_points_json']),float)
        centre=np.asarray(json.loads(row['center_ground_points_json']),float)
        visible=json.loads(row['center_points_visible_json'])
        assert len(visible)==len(centre)
        assert row['c0']==row['c1']==row['c2']==''
        projection=json.loads(row['path_projection_json'])
        for key in ['H','dist']:
            if projection.get(key) is not None:projection[key]=np.asarray(projection[key],float)
        cam=CameraModel(**projection)
        pixels=np.column_stack(cam.ground_to_image(*reference.T))
        assert np.isfinite(pixels).all()
        if row['corridor_polygon_px_json']:
            polygon=np.asarray(json.loads(row['corridor_polygon_px_json']),np.float32)
            assert Polygon(polygon).is_valid
            assert all(cv2.pointPolygonTest(polygon,tuple(map(float,p)),True)>-1. for p in pixels[1:-1])
        if row['approach_connector']=='1':
            approaches+=1
            assert row['road_geometry_source']=='pavement_supported_approach'
            assert int(row['approach_points'])>=0
            assert row['front_wheel_reference_valid']=='0'
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'));video_frames=int(cap.get(7));cap.release()
    assert video_frames==len(rows)
    assert approaches>0
    report={'gui_success':True,'version':gui['version'],'gui_frame':gui['displayed_frame'],
        'backward_seek_completed':True,'csv_rows':len(rows),'polyline_rows':count,
        'approach_rows':approaches,'video_frames':video_frames,'export_folder':str(folder),
        'reconstruction_and_corridor_checks':True}
    (checks/'io_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
