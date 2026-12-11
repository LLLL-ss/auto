"""Verify the exact reported frame after short GUI-style seeks, plus real exports."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.repair_turn_video import PROJECT,RECORD,VIDEO


def main():
    env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONPATH':str(PROJECT)}
    out=RECORD/'release_checks_final';out.mkdir(parents=True,exist_ok=True)
    report={'version':'0.9.2','short_seek':{}}
    for label,config,warmup in [('seek_default',None,8),('seek_fast','configs/fast.yaml',8),
                                ('seek_cpu','configs/cpu.yaml',8),('still_frame',None,0)]:
        args=[sys.executable,str(PROJECT/'tools/repair_turn_video.py'),'replay','--label',label,
              '--start','302.18760421875','--end','302.6','--warmup',str(warmup)]
        if config:args+=['--config',config]
        subprocess.run(args,cwd=PROJECT,env=env,check=True,timeout=300,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        data=json.loads((RECORD/label/'frames.json').read_text(encoding='utf-8'))
        row=next(r for r in data if r['frame']==4833)
        assert row['near_road_fraction']>.95,(label,row['near_road_fraction'])
        if warmup:assert row['reference'] is not None
        report['short_seek'][label]={'frame':4833,'near_road_fraction':row['near_road_fraction'],
            'reference_available':row['reference'] is not None,'warmup_frames':warmup,
            'recovered_fraction':row['timing'].get('near_pavement_recovered_fraction',0)}
        print(label,report['short_seek'][label],flush=True)
    entry=PROJECT/'packaging/desktop_entry.py'
    target=out/'gui.json'
    subprocess.run([sys.executable,str(entry),'--self-test-loading',str(VIDEO),'--seek-frame','4833',
        '--playback-frames','12','--out',str(target)],cwd=PROJECT,env=env,check=True,timeout=300,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    gui=json.loads(target.read_text(encoding='utf-8'))
    assert gui['success'] and gui['worker_stopped'] and gui['controls_enabled'] and gui['playback']['backward_seek_completed']
    assert gui['version']=='0.9.2' and gui['playback']['runtime']['road_tracking']['near_pavement_consensus']
    report['gui']={'success':True,'seek_frame':4833,'backward_seek_completed':True}
    export=out/'export'
    subprocess.run([sys.executable,str(PROJECT/'main.py'),'process',str(VIDEO),'--start','300','--end','305',
        '--video','on','--out',str(export)],cwd=PROJECT,env=env,check=True,timeout=300,
        stdout=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    folders=[p for p in export.iterdir() if p.is_dir() and (p/'meta.json').exists()]
    assert len(folders)==1
    folder=folders[0]
    with (folder/'frames.csv').open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle);rows=list(reader)
        assert 'near_pavement_recovered_fraction' in reader.fieldnames
    assert all(None not in row and row['near_pavement_recovered_fraction'] for row in rows)
    assert len(rows)>=79
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'));count=int(cap.get(7));cap.release()
    assert count==len(rows)
    report['export']={'folder':str(folder),'frames':len(rows),'video_frames':count,
        'repaired_frames':sum(float(row['near_pavement_recovered_fraction'])>0 for row in rows),'success':True}
    (RECORD/'release_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
