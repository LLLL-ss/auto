"""Run the installed EXE and verify frame-by-frame agreement with the source."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT.parents[1]
OUT=ROOT/'07_整理记录/转向响应与掉线修复'
EXE=PROJECT.parent/'自动驾驶视频分析.exe'
VIDEO=ROOT/'02_原始数据/行车录像/云E29729_1.mp4'


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def main():
    checks={'version':'0.3.2','tests_passed':74,'runs':{},'source_vs_exe':{},'primary_csv':{}}
    for name,first,count,args in [('gpu_opening',0,512,[]),('gpu_reported',7582,336,[]),
                                   ('cpu',7792,16,['--cpu']),('fast',7792,64,['--fast'])]:
        path=OUT/f'exe_{name}.json'
        run=subprocess.run([str(EXE),'--self-test',str(VIDEO),'--start-frame',str(first),
                            '--frames',str(count),'--out',str(path),*args],cwd=EXE.parent,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=300)
        assert run.returncode==0,(name,run.returncode)
        data=json.loads(path.read_text(encoding='utf-8'))
        assert data['success'] and data['frozen'] and len(data['frames'])==count
        checks['runs'][name]={'success':True,'exit_code':run.returncode,'frames':count,'device':data['device'],
                              'valid_frames':sum(r['vehicle_turn_valid'] for r in data['frames'])}
        print(name,checks['runs'][name],flush=True)
        if name.startswith('gpu_'):
            label=name.removeprefix('gpu_')
            source=json.loads((OUT/f'source_{label}_gpu.json').read_text(encoding='utf-8'))
            assert len(source['frames'])==len(data['frames'])
            compare={}
            for field in ['frame','status','motion_valid','motion_direction','vehicle_turn_valid','vehicle_turn_direction']:
                mismatch=sum(a[field]!=b[field] for a,b in zip(source['frames'],data['frames']))
                compare[field+'_mismatches']=mismatch
                assert mismatch==0,(name,field,mismatch)
            for field in ['heading_deg','motion_yaw_rate_deg_s','motion_turn_angle_deg',
                          'vehicle_turn_angle_deg','vehicle_turn_confidence']:
                pairs=list(zip(source['frames'],data['frames']))
                assert all(math.isfinite(a[field])==math.isfinite(b[field]) for a,b in pairs)
                diff=max([abs(a[field]-b[field]) for a,b in pairs if math.isfinite(a[field])] or [0.])
                compare[field+'_max_difference']=diff
                assert diff<1e-8,(name,field,diff)
            checks['source_vs_exe'][label]=compare
            with (OUT/f'{label}_steering.csv').open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f);columns=reader.fieldnames;rows=list(reader)
            assert [c for c in columns if c.endswith('_deg')]==['vehicle_turn_angle_deg']
            for a,b in zip(source['frames'],rows):
                assert int(b['valid'])==int(a['vehicle_turn_valid'])
                assert b['direction']==a['vehicle_turn_direction']
                if a['vehicle_turn_valid']:assert abs(float(b['vehicle_turn_angle_deg'])-a['vehicle_turn_angle_deg'])<=.000501
                else:assert b['vehicle_turn_angle_deg']==''
            checks['primary_csv'][label]={'rows':len(rows),'matches_source':True,'columns':columns}
    loading=OUT/'exe_loading.json'
    run=subprocess.run([str(EXE),'--self-test-loading',str(VIDEO),'--out',str(loading)],cwd=EXE.parent,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=120)
    assert run.returncode==0
    data=json.loads(loading.read_text(encoding='utf-8'))
    assert data['success'] and data['worker_stopped'] and data['version']=='0.3.2'
    checks['loading']=data
    checks['embedded_code']=json.loads((OUT/'archive_check.json').read_text(encoding='utf-8'))
    assert all(checks['embedded_code'].values())
    checks['exe_sha256']=digest(EXE)
    assert checks['exe_sha256']==digest(ROOT/'07_整理记录/exe_build/dist/AutoDrive/自动驾驶视频分析.exe')
    checks['resource_config_matches']={}
    for path in (PROJECT/'configs').glob('*.yaml'):
        match=digest(path)==digest(PROJECT.parent/'运行资源/configs'/path.name)
        checks['resource_config_matches'][path.name]=match
        assert match,path.name
    (OUT/'发布验证.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    release={'version':'0.3.2','version_date':'2026-11-06','executable':str(EXE),'bytes':EXE.stat().st_size,
             'sha256':checks['exe_sha256'],'checks':'转向响应与掉线修复/发布验证.json',
             'build_log':'转向响应与掉线修复/构建日志.txt','docs':'../01_软件/rural_av_sim/docs/turn_response_recovery.md',
             'backup':'转向响应与掉线修复/修改前_v0.3.1',
             'runtime_note':'EXE、运行依赖、运行资源需一起保留。转向起始提速；急弯恢复；短暂失效仍显示缺失。',
             'model_weights':'Pretrained segmentation/detection weights unchanged; streaming motion and state handling updated.'}
    for path in [OUT/'EXE发布信息.json',ROOT/'07_整理记录/EXE发布信息.json']:
        path.write_text(json.dumps(release,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Release verified:',checks['exe_sha256'],flush=True)


if __name__=='__main__':main()
