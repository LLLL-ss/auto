"""Exercise native source entry, GPU/fast/CPU, GUI seeks and normal exports."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.turn_scene_experiment import PROJECT,RECORD,VIDEO,ROOT


def main():
    env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONPATH':str(PROJECT)}
    report={'version':'0.9.1','cases':{}}
    out=RECORD/'release_checks_final';out.mkdir(parents=True,exist_ok=True)
    entry=PROJECT/'packaging/desktop_entry.py'
    cases=[('default','云E29729_2',1808,48,[]),('fast','云E29729_2',1808,32,['--fast']),
        ('cpu','云E29729_2',1824,4,['--cpu']),('other_29415_1','云E29415_1',8268,24,[]),
        ('other_29415_2','云E29415_2',5860,24,[]),('other_29729_1','云E29729_1',1920,24,[])]
    for name,video,start,count,flags in cases:
        target=out/f'{name}.json'
        subprocess.run([sys.executable,str(entry),'--self-test',str(ROOT/'02_原始数据/行车录像'/f'{video}.mp4'),
            '--start-frame',str(start),'--frames',str(count),'--out',str(target),*flags],cwd=PROJECT,env=env,
            check=True,timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        data=json.loads(target.read_text(encoding='utf-8'))
        assert data['success'] and data['version']=='0.9.1' and len(data['frames'])==count
        for row in data['frames']:
            if row['status']=='fail':assert row['ref_px'] is None and row['corridor_px'] is None
            if row['corridor_px'] is not None:assert np.isfinite(row['corridor_px']).all()
        model=data['pipeline']['segmenter']
        specialist=data['pipeline'].get('turn_specialist')
        assert ('turn-scenes' in (specialist or ''))==(video=='云E29729_2')
        if name=='fast':assert data['pipeline']['refiner'] is None
        report['cases'][name]={'frames':count,'model':model,'specialist':specialist,'success':True,
            'reference_frames':sum(r['ref_px'] is not None for r in data['frames'])}
        print(name,report['cases'][name],flush=True)
    target=out/'gui.json'
    subprocess.run([sys.executable,str(entry),'--self-test-loading',str(VIDEO),'--seek-frame','1828',
        '--playback-frames','12','--out',str(target)],cwd=PROJECT,env=env,check=True,timeout=300,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    gui=json.loads(target.read_text(encoding='utf-8'))
    assert gui['success'] and gui['worker_stopped'] and gui['controls_enabled'] and gui['playback']['backward_seek_completed']
    assert 'turn-scenes' in gui['playback']['runtime']['turn_specialist']
    report['gui']={'success':True,'seek_frame':1828,'playback_frames':12,'backward_seek_completed':True}
    export=out/'export'
    subprocess.run([sys.executable,str(PROJECT/'main.py'),'process',str(VIDEO),'--start','110','--end','116',
        '--video','on','--out',str(export)],cwd=PROJECT,env=env,check=True,timeout=300,
        stdout=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    folders=[p for p in export.iterdir() if p.is_dir() and (p/'meta.json').exists()]
    assert len(folders)==1
    folder=folders[0]
    for name in ['frames.csv','steering.csv','steering_reference.csv','obstacles.csv','meta.json','summary.json','annotated.mp4']:
        assert (folder/name).is_file(),name
    with (folder/'frames.csv').open(encoding='utf-8-sig',newline='') as handle:rows=list(csv.DictReader(handle))
    assert len(rows)>=95
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'));video_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    assert video_count==len(rows)
    meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    report['export']={'folder':str(folder),'frames':len(rows),'video_frames':video_count,'success':True}
    (RECORD/'release_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
