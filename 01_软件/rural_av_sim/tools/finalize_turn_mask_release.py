"""Publish evidence for the reported frame and the final v0.9.2 regression."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Polygon

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.repair_turn_video import PROJECT,ROOT,RECORD,VIDEO


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def metrics(rows):
    return {'frames':len(rows),'status':dict(Counter(r['status'] for r in rows)),
        'reference_frames':sum(r['reference'] is not None for r in rows),
        'corridor_frames':sum(r['corridor'] is not None for r in rows),
        'repaired_frames':sum(r['timing'].get('near_pavement_recovered_fraction',0)>0 for r in rows),
        'invalid_corridors':sum(r['corridor'] is not None and not Polygon(r['corridor']).is_valid for r in rows)}


def pair_image(a,b,path,title):
    out=Image.new('RGB',(1280,428),'white');draw=ImageDraw.Draw(out)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    draw.text((12,4),title,font=font,fill='black')
    draw.text((12,34),'修复前 v0.9.1',font=font,fill='#555555')
    draw.text((652,34),'修复后 v0.9.2',font=font,fill='#174a3c')
    out.paste(Image.open(a).resize((640,360)),(0,68));out.paste(Image.open(b).resize((640,360)),(640,68))
    out.save(path)
    return out


def video_pair(a_path,b_path,out_path):
    a,b=cv2.VideoCapture(str(a_path)),cv2.VideoCapture(str(b_path))
    fps=a.get(cv2.CAP_PROP_FPS)
    out=cv2.VideoWriter(str(out_path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,580));count=0
    while True:
        oka,ia=a.read();okb,ib=b.read()
        if not oka and not okb:break
        if oka!=okb:raise ValueError('Unmatched comparison clip lengths')
        frame=np.full((580,1920,3),245,np.uint8);frame[40:,:960]=ia;frame[40:,960:]=ib
        cv2.putText(frame,'BEFORE v0.9.1',(18,28),cv2.FONT_HERSHEY_SIMPLEX,.75,(40,40,40),2,cv2.LINE_AA)
        cv2.putText(frame,'AFTER v0.9.2',(978,28),cv2.FONT_HERSHEY_SIMPLEX,.75,(40,90,30),2,cv2.LINE_AA)
        out.write(frame);count+=1
    a.release();b.release();out.release();return count


def main():
    validation=load(RECORD/'release_validation.json')
    assert validation['version']=='0.9.2' and validation['gui']['success']
    assert len(validation['short_seek'])==4 and all(r['near_road_fraction']>.95 for r in validation['short_seek'].values())
    assert 'release_checks_final' in validation['export']['folder']
    tests=(RECORD/'all_tests_release.log').read_text(encoding='utf-8')
    match=re.search(r'(\d+) passed',tests);assert match and 'failed' not in tests
    final=RECORD/'release_verified';all_rows=[];clips=[]
    for path in sorted(final.glob('*.json')):
        if path.name=='pipeline.json':continue
        rows=load(path);all_rows+=rows;clips.append({'clip':path.stem,**metrics(rows)})
    assert len(clips)==23 and len(all_rows)==3200
    total=metrics(all_rows);assert total['invalid_corridors']==0
    for row in all_rows:
        if row['status']=='fail':assert row['reference'] is None and row['corridor'] is None
    before=load(RECORD/'before/frames.json');after=load(final/'target4833.json')
    assert [r['frame'] for r in before]==[r['frame'] for r in after]
    old=next(r for r in before if r['frame']==4833)
    fixed=next(r for r in after if r['frame']==4833)
    scan=load(RECORD/'full_video_scan.json')
    summary={'version':'0.9.2','source_video':str(VIDEO),'target_frame':4833,'target_time_s':old['t'],
        'target_before':metrics(before),'target_after':metrics(after),
        'old_continuous_near_roi_coverage':old['near_road_fraction'],
        'final_default_seek_near_roi_coverage':validation['short_seek']['seek_default']['near_road_fraction'],
        'target_recovered_fraction':fixed['timing'].get('near_pavement_recovered_fraction',0),
        'continuous_regression':total,'window_count':len(clips),'unique_source_frames':len({r['frame'] for r in all_rows}),
        'clips':clips,'full_video_sparse_scan':{k:v for k,v in scan.items() if k!='rows'},
        'release_validation':validation,'tests_passed':int(match.group(1)),
        'scope':'ROI and consistency checks, not expert segmentation accuracy; sparse scan is not full-frame coverage',
        'training_weights_changed':False}
    (RECORD/'verification_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    pair_image(RECORD/'before/04833.jpg',final/'target4833_04833.jpg',RECORD/'第4833帧_修复前后.png',
               '云E29729_2 · 05:02.19 / 第4833帧 · 沥青缺口与假边界修复')
    frames=video_pair(RECORD/'before/annotated.mp4',final/'target4833.mp4',RECORD/'5分钟弯道_修复前后.mp4')
    assert frames==320
    old_root=ROOT/'07_整理记录/弯道专项优化_20261108/release_verified'
    panels=[]
    for clip,index,title in [('screenshot',1828,'114.30秒：前一处急弯'),('bend_078',1252,'约78秒：另一处弯道'),
                             ('bend_460',7364,'约460秒：铺装面弯道'),('bend_780',12484,'约780秒：右弯')]:
        a,b=old_root/f'{clip}_{index:05d}.jpg',final/f'{clip}_{index:05d}.jpg'
        if a.exists() and b.exists():panels.append(pair_image(a,b,RECORD/f'对照_{index:05d}.png',title))
    if panels:
        sheet=Image.new('RGB',(1280,428*len(panels)),'white')
        for i,panel in enumerate(panels):sheet.paste(panel,(0,428*i))
        sheet.save(RECORD/'其他弯道_修复前后.png')
    report=['# 云E29729_2 弯道专项修复 v0.9.2','',
        '已复现用户第4833帧问题，修改代码并验证。关闭旧软件窗口后，重新运行原“启动软件.cmd”载入新源码。','',
        '## 原因与修正','',
        '基础模型将近处沥青误分为人行道，形成连到画面下沿的缺口，继而产生内部假边界和走廊折角。',
        '现有专项模型能看到路面，但原流程用中线几何置信度决定是否采用语义；边界不足时正确路面也会被拒绝。',
        '现将近处语义一致性修补与中线/运动确认分开：基础道路/人行道概率、当前专项道路预测、道路外观、连通性必须共同支持。',
        '修补后重新提取扫描行和低置信路径；若单帧仍无足够边界，保留正确路面并撤销不确定中线，不恢复旧假边界。',
        '仅目标录像启用；原模型、专项训练权重和车辆累计转向角度定义保留，未重新训练权重。','',
        '## 第4833帧与跳转检查','',
        f"旧版292–312秒连续复现中，已核对沥青ROI的路面覆盖为{old['near_road_fraction']:.2%}。",
        'ROI为宽35%–85%、高78%–97%；由原帧视觉核查为沥青，不是专家逐像素真值或完整分割准确率。','',
        '| 新版定位方式 | 第4833帧ROI路面覆盖 | 参考路径 |','|---|---:|---|']
    for name,r in validation['short_seek'].items():
        report.append(f"| {name}，预热{r['warmup_frames']}帧 | {r['near_road_fraction']:.2%} | {'有，低置信' if r['reference_available'] else '边界不足，暂不输出'} |")
    report+=['',f"目标连续窗口320帧，路径可用{metrics(before)['reference_frames']}→{metrics(after)['reference_frames']}帧；证据不足时仍撤销不确定路径。",'',
        '## 其他弯道与软件验证','',
        f"- 整段19200帧源录像按约1秒间隔检查{scan['samples']}张，识别{scan['candidate_samples']}张语义候选，其中{scan['repaired_samples']}张得到修补证据；这是稀疏候选检查，不是逐帧最终管线结果。",
        f"- 连续回放{len(clips)}个窗口、{len(all_rows)}帧次（{summary['unique_source_frames']}个不同源帧），含目标20秒和新补充的57/623/648/774/950秒附近弯道。",
        f"- 最终连续回归中{total['repaired_frames']}帧启用近处修补；走廊非法/自交多边形{total['invalid_corridors']}个。",
        f"- 完整测试{match.group(1)}项通过，见`all_tests_release.log`。",
        '- 默认、快速、CPU的8帧预热定位通过；无预热单帧路面修补通过，几何缺失如实撤销。',
        '- GUI完成第4833帧跳转、播放和后退跳转；标准导出80帧，CSV和视频帧数一致，新增修补比例字段。','',
        '## 对照文件','',
        '- `第4833帧_修复前后.png`：用户指出位置的同帧对照。',
        '- `5分钟弯道_修复前后.mp4`：292–312秒的320帧前后对照。',
        '- `其他弯道_修复前后.png`：与已发布v0.9.1的其他窗口对照。',
        '- `release_verified/`：最终23窗口逐帧JSON和视频；`before/`为本轮修改前目标复现。',
        '- `release_checks_final/`、`release_validation.json`：界面、跳转和标准导出。',
        '- `full_video_scan.json`及候选复查图：整段稀疏检查。',
        '- `修改前/`：修改前原生模块和配置备份；`发布校验.json`：当前文件SHA-256。','',
        '仍可能存在遮挡、极低纹理或边界出画时的低置信/无路径。没有专家中线、CAN或实测转向真值，不能宣称所有弯道均已正确或实车精度。','']
    (RECORD/'修复报告.md').write_text('\n'.join(report),encoding='utf-8')
    paths=[PROJECT/p for p in ['ruralav/__init__.py','ruralav/pipeline.py','ruralav/export.py',
        'ruralav/perception/surface.py','ruralav/perception/turn_geometry.py','configs/default.yaml','README.md',
        'tests/test_near_pavement.py','tools/repair_turn_video.py','tools/validate_turn_mask_release.py',
        'tools/finalize_turn_mask_release.py','tools/turn_scene_experiment.py','docs/turn_mask_v092.md']]
    paths+=[ROOT/'README_项目总览.md']
    manifest=[{'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    prior=load(ROOT/'07_整理记录/弯道专项优化_20261108/发布文件校验.json')
    for item in prior:
        if 'segformer-b0-turn-scenes' in item['path']:
            assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
    (RECORD/'发布校验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['clips','release_validation']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
