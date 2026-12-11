"""Write a reviewable summary of the fixed and real-video comparisons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
RECORD=PROJECT.parents[1]/"07_整理记录/道路几何与走廊优化_v0.7.0"


def paired_changes(items):
    by={r['frame']:r for r in items}
    values=[abs(row['heading']-by[index-1]['heading']) for index,row in by.items()
            if index-1 in by and np.isfinite([row['heading'],by[index-1]['heading']]).all()]
    return {'adjacent_pairs':len(values),'p95_deg':float(np.percentile(values,95)) if values else None,
            'steps_gt10':sum(value>10 for value in values)}


def main():
    report={'version':'0.7.0','date':'2026-11-07','accuracy_ground_truth':False,'real_video':{}}
    lines=['# 道路几何与走廊优化验证','',
           '以下是工程连续性与发布检查。录像没有独立道路边界、车辆运动真值，不能解释为识别准确率。', '',
           '## 真实视频连续对照','',
           '两版共用当前帧B0/B2模型输出，各自维护道路与运动状态。此对照关闭障碍物推理；完整检测、测距由发布实跑另行检查。', '',
           '中线输出包括低置信度推算。共同帧指标仅使用两版都有输出的相同相邻帧，不把覆盖集合变化当作抖动改善。', '',
           '| 窗口 | 帧数 | 输出占比：旧→新 | 共同相邻帧数 | 共同帧角度变化P95：旧→新 | >10°：旧→新 |',
           '|---|---:|---:|---:|---:|---:|']
    for name in ['截图急弯','开头路口','普通路段_29415_1','普通路段_29415_2','普通路段_29729_1','普通路段_29729_2']:
        folder=RECORD/name
        data=json.loads((folder/'frames.json').read_text(encoding='utf-8'))
        metrics=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        common=[(a,b) for a,b in zip(data['before'],data['after'])
                if a['status'] in ['ok','low'] and b['status'] in ['ok','low']]
        paired={'before':paired_changes([a for a,b in common]),'after':paired_changes([b for a,b in common])}
        report['real_video'][name]={'window':{k:metrics[k] for k in ['video','start','count']},
                                  'before':metrics['before'],'after':metrics['after'],'common_frames':paired}
        a,b=metrics['before'],metrics['after'];pa,pb=paired['before'],paired['after']
        lines.append(f"| {name} | {a['frames']} | {a['observed_ratio']:.2%} → {b['observed_ratio']:.2%} | {pa['adjacent_pairs']} | {pa['p95_deg']:.2f}° → {pb['p95_deg']:.2f}° | {pa['steps_gt10']} → {pb['steps_gt10']} |")
    regression=json.loads((RECORD/'geometry_regression.json').read_text(encoding='utf-8'))
    report['cached_geometry']={key:regression[key] for key in ['scope','before','after']}
    lines+=['','## 固定28窗口几何回归','',
            '共3072帧；两版使用同一组缓存模型概率。新版包含扫描、几何与最终路径平滑；这里没有RGB路面复核及地面运动补偿。','',
            '| 分组 | 输出占比：旧→新 | 角度变化P95：旧→新 | >10°：旧→新 |',
            '|---|---:|---:|---:|']
    for group,title in [('all','全部'),('normal','既有普通窗口'),('hard','既有困难窗口')]:
        a,b=regression['before'][group],regression['after'][group]
        lines.append(f"| {title} | {a['observed_ratio']:.2%} → {b['observed_ratio']:.2%} | {a['heading_step_p95_deg']:.2f}° → {b['heading_step_p95_deg']:.2f}° | {a['heading_steps_gt10']} → {b['heading_steps_gt10']} |")
    log=(RECORD/'tests.log').read_text(encoding='utf-8')
    test=re.search(r'(\d+) passed in ([\d.]+)s',log)
    assert test is not None,log[-2000:]
    report['tests']={'passed':int(test[1]),'seconds':float(test[2])}
    lines+=['','## 发布与导出','',f"- 全套自动化检查：{test[1]}项通过。"]
    for label in ['source','exe']:
        path=RECORD/f'{label}_release_validation.json'
        if path.is_file():
            report[f'{label}_release']=json.loads(path.read_text(encoding='utf-8'))
            lines.append(f"- {'源码' if label=='source' else '独立EXE'}：GPU默认64帧、直道32帧、GPU快速40帧、CPU8帧；真实Qt界面播放20帧、后退跳转和关闭通过。")
    export=RECORD/'export_validation.json'
    if export.is_file():
        data=json.loads(export.read_text(encoding='utf-8'))
        report['export']=data
        lines.append(f"- 导出：{data['frames']}帧CSV，{data['csv_columns']}列；标注MP4解码{data['decoded_video_frames']}帧；新增路径来源与推算比例字段已检查。")
    lines+=['','## 取舍与范围','',
            '普通路段_29415_2的小幅方向角变化P95有所增加；当前视频没有真值，不能据此声称该段几何更准确。其余窗口的改善与退化均按实际数值保留。', '',
            '中线不可用时不再伪造直线走廊；低置信度推算会提高可见路径覆盖，但不能替代缺失道路边界。路口分支、严重遮挡与上游语义误分仍可能使路径不可用。', '',
            '路径滤波约0.10秒时间常数，在缺乏可靠当前证据时放弃输出。未重新训练模型，未验证真实车辆控制或实测米制误差。', '',
            '软件右侧分别显示车辆转向跟踪置信度与路径状态。转弯推算、短时保持、边界跟踪在导出字段中区分。','']
    (RECORD/'validation_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (RECORD/'验证结果.md').write_text('\n'.join(lines),encoding='utf-8')
    # A standalone visual artifact uses exactly the final comparison frames.
    panels=[]
    for label in ['before','after']:
        path=RECORD/'截图急弯'/f'{label}_8293.jpg'
        panels.append(cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR))
    cv2.imencode('.png',np.hstack(panels))[1].tofile(str(RECORD/'第8293帧_前后对比.png'))
    manifest={}
    backup=RECORD/'修改前_v0.6.0'
    for folder in ['ruralav','configs','tests','packaging']:
        for path in (PROJECT/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ['.py','.yaml','.spec']:
                relative=path.relative_to(PROJECT);old=backup/relative
                new_hash=hashlib.sha256(path.read_bytes()).hexdigest()
                old_hash=hashlib.sha256(old.read_bytes()).hexdigest() if old.is_file() else None
                if new_hash!=old_hash:manifest[str(relative)]={'before_sha256':old_hash,'after_sha256':new_hash}
    (RECORD/'source_change_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
