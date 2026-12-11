"""Check replay/seek consistency, GUI and exact parametric CSV reconstruction."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.diagnose_bend_geometry import PROJECT,RECORD,VIDEO
from ruralav.geometry.camera import CameraModel


def main():
    env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONPATH':str(PROJECT)}
    flags={'cwd':PROJECT,'env':env,'check':True,'timeout':360,
           'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)}
    runner=PROJECT/'tools/run_visible_bend.py'
    subprocess.run([sys.executable,str(runner),'target','--label','validated_target'],**flags)
    continuous=json.loads((RECORD/'validated_target/frames.json').read_text(encoding='utf-8'))
    report={'version':'0.9.3','continuous_frames':len(continuous),'cases':{}}
    for label,start,end,config in [('seek114',114.11,114.5,None),('seek118',118.11,118.5,None),
                                  ('fast118',118.11,118.5,'configs/fast.yaml'),
                                  ('cpu118',118.11,118.25,'configs/cpu.yaml')]:
        args=[sys.executable,str(runner),'target','--label',label,'--start',str(start),'--end',str(end),'--warmup','8']
        if config:args+=['--config',config]
        subprocess.run(args,**flags)
        rows=json.loads((RECORD/label/'frames.json').read_text(encoding='utf-8'))
        runtime=json.loads((RECORD/label/'pipeline.json').read_text(encoding='utf-8'))
        assert runtime['road_tracking']['visible_verge_geometry']
        assert abs(runtime['road_tracking']['stable_geometry_horizon_px']-340.4)<1.
        maximum=0.;matched=0;availability_differences=0
        for row in rows:
            ref=row['reference']
            if row['corridor'] is not None:assert Polygon(row['corridor']).is_valid
            original=next(r for r in continuous if r['frame']==row['frame'])
            if config is None:
                if (ref is None)!=(original['reference'] is None):availability_differences+=1
                elif ref is not None:
                    a,b=np.asarray(ref,float),np.asarray(original['reference'],float)
                    if a.shape==b.shape:maximum=max(maximum,float(np.max(abs(a-b))));matched+=1
        report['cases'][label]={'frames':len(rows),'reference_frames':sum(r['reference'] is not None for r in rows),
            'matched_same_shape':matched,'max_reference_delta_px':maximum,'availability_differences':availability_differences}
        print(label,report['cases'][label],flush=True)
    out=RECORD/'transport_checks';out.mkdir(parents=True,exist_ok=True)
    entry=PROJECT/'packaging/desktop_entry.py'
    subprocess.run([sys.executable,str(entry),'--self-test-loading',str(VIDEO),'--seek-frame','1892',
                    '--playback-frames','12','--out',str(out/'gui.json')],**flags)
    gui=json.loads((out/'gui.json').read_text(encoding='utf-8'))
    assert gui['success'] and gui['worker_stopped'] and gui['playback']['backward_seek_completed']
    assert gui['version']=='0.9.3'
    report['gui']={'success':True,'seek_frame':1892,'backward_seek_completed':True}
    export=out/'export'
    subprocess.run([sys.executable,str(PROJECT/'main.py'),'process',str(VIDEO),'--start','116','--end','120',
                    '--video','on','--out',str(export)],stdout=subprocess.DEVNULL,**flags)
    folders=[p for p in export.iterdir() if p.is_dir() and (p/'meta.json').exists()]
    assert len(folders)==1
    folder=folders[0]
    with (folder/'frames.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert all(None not in r for r in rows)
    parametric=[r for r in rows if r['path_model']=='polyline']
    for r in parametric:
        assert r['c0']==r['c1']==r['c2']==''
        points=np.array(json.loads(r['reference_ground_points_json']))
        projection=json.loads(r['path_projection_json'])
        for key in ['H','dist']:
            if projection.get(key) is not None:projection[key]=np.asarray(projection[key],float)
        camera=CameraModel(**projection)
        projected=np.column_stack(camera.ground_to_image(*points.T))
        assert np.isfinite(projected).all()
        if r['corridor_polygon_px_json']:assert Polygon(json.loads(r['corridor_polygon_px_json'])).is_valid
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'));count=int(cap.get(7));cap.release();assert count==len(rows)
    report['export']={'folder':str(folder),'frames':len(rows),'polyline_rows':len(parametric),'video_frames':count,'success':True}
    (RECORD/'release_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
